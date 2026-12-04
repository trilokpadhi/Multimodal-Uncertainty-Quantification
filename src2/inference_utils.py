"""
Inference utilities for multimodal uncertainty quantification.

IMPORT STRATEGY - Lazy Loading:
- Core imports: Always loaded (torch, PIL, numpy, etc.)
- Medical VQA methods (baseline_cot_med, vcap_med): Use ONLY core imports
- Heavy dependencies: Imported ONLY when their functions are called
  * pipeline (→ sklearn) : Only in grounding functions
  * matplotlib       : Only in plotting
  * psutil/GPUtil    : Only in memory monitoring

Note: cv2 (OpenCV) is now imported at module level for grounding functions.
"""

# Core imports - always needed
import torch
from PIL import Image
import requests
from typing import List, Dict, Any, Optional, Union, Tuple, TYPE_CHECKING
import numpy as np
from dataclasses import dataclass
import os
import pickle
import json
import time
import random
from tqdm import tqdm
import cv2  # Required for mask_to_polygon, polygon_to_mask in grounding functions

# Transformers essentials - needed for LLaVA models
from transformers import AutoProcessor, LlavaForConditionalGeneration
from transformers import AutoTokenizer, AutoModelForCausalLM, StoppingCriteria, StoppingCriteriaList

# Type hints only - these imports only happen during type checking, not at runtime
if TYPE_CHECKING:
    from transformers import pipeline as Pipeline
    from transformers import AutoModelForMaskGeneration as AutoModelForMaskGenerationType
else:
    # At runtime, use generic types to avoid importing heavy dependencies
    Pipeline = Any
    AutoModelForMaskGenerationType = Any

# HEAVY IMPORTS - Lazy loaded in specific functions:
# - pipeline, AutoModelForMaskGeneration: grounding functions (line ~2923)
# - matplotlib: plot_detections() (line ~2212)
# - psutil, GPUtil: log_memory_usage() (line ~53)
# - google.api_core: call_gemini_with_retries() (line ~1540)
# - data_utils, qwen_vl_utils: dataset-specific code

############### LLaVA-Med imports (required for medical VLM functions) ## 
import sys
sys.path.append('/home/ubuntu/trilok/LLaVA-Med/llava')
# Add workspace root to path for qwen_vl_utils and other modules
workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if workspace_root not in sys.path:
    sys.path.insert(0, workspace_root)
from llava.mm_utils import tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.mm_utils import KeywordsStoppingCriteria

######## Llama2 model for full sentence generation ########
# Load the tokenizer and model from Hugging Face
# model_name = "meta-llama/Llama-2-7b-chat-hf"  # Replace with "Llama-2-13b-hf" or "Llama-2-70b-hf" for larger models
# tokenizer_llama2 = AutoTokenizer.from_pretrained(model_name)
# Set the pad_token to eos_token to avoid padding errors
# tokenizer_llama2.pad_token = tokenizer_llama2.eos_token
# model_llama2 = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, low_cpu_mem_usage=True)
# model_llama2 = AutoModelForCausalLM.from_pretrained(model_name, load_in_8bit=True, device_map=aa

# Define the custom EOS sequences
custom_eos_sequences = ["\n", "."]
    
def log_memory_usage(rank):
    # Log GPU memory usage
    print(f"GPU {rank} - Current Memory Allocated: {torch.cuda.memory_allocated(f'cuda:{rank}') / (1024 ** 2):.2f} MB")
    print(f"GPU {rank} - Max Memory Allocated: {torch.cuda.max_memory_allocated(f'cuda:{rank}') / (1024 ** 2):.2f} MB")
    
    # Log CPU memory usage
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    print(f"CPU Memory Usage: {mem_info.rss / (1024 ** 2):.2f} MB")

    # Log overall GPU memory usage using GPUtil
    gpus = GPUtil.getGPUs()
    for gpu in gpus:
        print(f"GPU {gpu.id} - Memory Free: {gpu.memoryFree}MB, Memory Used: {gpu.memoryUsed}MB, Memory Total: {gpu.memoryTotal}MB")
        
# from src.extraction_utils import extract_json_from_text
def extract_json_from_text(text):
    """Extracts JSON from the given text."""

    start_index = text.find("{")
    end_index = text.rfind("}") + 1
    json_string = text[start_index:end_index]
    
    return json.loads(json_string)

def save_results(results, directory, filename):
    os.makedirs(directory, exist_ok=True)
    file_path = os.path.join(directory, filename)
    with open(file_path, 'wb') as f:
        pickle.dump(results, f)
    print(f'Results saved to {file_path}')
    
########### Below implementation is for generating explanations using Llava model without LLama 2 completions ###########
def generate_explanations_MM(model, processor, sample, rank, params, config_logging):
    torch_device = f'cuda:{rank}' if torch.cuda.is_available() else 'cpu'
    # model = model.half().to(torch_device)
    raw_image = Image.open(sample['image_paths'][0])
    question_id = sample['question_ids'][0]

    if os.path.exists(os.path.join(config_logging['explanation_dir'], f"explanations_{question_id}.pkl")):
        print(f"Explanations for question {question_id} already exist... Skipping...")
        return f"explanations_{question_id}.pkl"

    print(f"Generating explanations for question {question_id}")

    total = params['no_of_responses_sampled_per_image']
    base_prompt = sample['promptified_questions'][0]
    # Add <image> token if not already present
    if '<image>' not in base_prompt:
        base_prompt = f"<image>\n{base_prompt}"
    prompts = [base_prompt] * total
    images = [raw_image] * total

    inputs = processor(images=images, text=prompts, return_tensors="pt")
    # Move each tensor to device separately
    inputs = {k: v.to(torch_device) for k, v in inputs.items()}

    outputs = model.generate(
        input_ids=inputs['input_ids'],
        pixel_values=inputs['pixel_values'],
        do_sample=True,
        temperature=params['temperature'],
        top_p=params['top_p'],
        num_beams=params['num_beams'],
        max_new_tokens=params['max_new_tokens'],
        use_cache=False,
        return_dict_in_generate=True,
        output_scores=True,
    )

    for i in range(total):
        generated_token_ids = outputs.sequences[i, inputs['input_ids'].shape[-1]:]
        decoded_outputs = processor.decode(generated_token_ids, skip_special_tokens=True).strip().split('\n')[0]
        transition_scores = model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)

        sample[f'response_{i}'] = {
            'prompt': prompts[i],
            'transition_scores': transition_scores[i].cpu().numpy(),
            'generated_token_ids': generated_token_ids.cpu().numpy(),
            'decoded_outputs': decoded_outputs
        }

    del inputs, outputs, generated_token_ids, decoded_outputs, transition_scores
    torch.cuda.empty_cache()

    save_results(sample, config_logging['explanation_dir'], f"explanations_{question_id}.pkl")
    print(f'Explanations generated and saved to file f"explanations_{question_id}.pkl"')
    return f"explanations_{question_id}.pkl"


###############################################################################
# We define a new function `generate_explanations_MM_med` 
# that is specialized for your LLaVA-med model. 
# It's similar to your original `generate_explanations_MM`, 
# but we adapt the prompt + generate logic to your medical model.
###############################################################################
def generate_explanations_MM_med(model, tokenizer, image_processor, sample, rank, params, config_logging):
    """
    Generate multiple responses for a single sample (image+question)
    using a medical LLaVA-like model.

    model: The loaded LLaVA-med model
    tokenizer: The associated tokenizer
    image_processor: A CLIP-like image processor
    sample: A batch from the SLAKE dataloader (dict)
    rank: which GPU
    params: generation config
    config_logging: logging config with directories
    """

    # 1) Device
    torch_device = f'cuda:{rank}' if torch.cuda.is_available() else 'cpu'

    # 2) Identify sample info
    question_id = sample['qids'][0]
    prompt = sample['promptified_questions'][0]  # the pre-made prompt text
    image_path = sample['image_paths'][0]

    # 3) Check if we already have a saved explanation
    explanation_file = os.path.join(config_logging['explanation_dir'], f"explanations_{question_id}.pkl")
    if os.path.exists(explanation_file):
        print(f"Explanations for question {question_id} already exist... Skipping...")
        return f"explanations_{question_id}.pkl"

    print(f"Generating explanations for question {question_id}")

    # 4) Load the image
    raw_image = Image.open(image_path).convert("RGB")

    # 5) Build batch of images & prompts
    total = params['no_of_responses_sampled_per_image']
    # prompts = question  # single prompt

    # 6) Preprocess images
    # Preprocess the single image
    image_tensor = image_processor.preprocess(raw_image, return_tensors='pt')['pixel_values'][0]
    images = image_tensor.unsqueeze(0).half().cuda()
    images = images.to(torch_device, dtype=torch.float16)
    
    replace_token = DEFAULT_IMAGE_TOKEN
    if getattr(model.config, 'mm_use_im_start_end', False):
        replace_token = DEFAULT_IM_START_TOKEN + replace_token + DEFAULT_IM_END_TOKEN
    prompt = prompt.replace(DEFAULT_IMAGE_TOKEN, replace_token)

    print(f"The final prompt: {prompt}")
    num_image_tokens = prompt.count(replace_token) * model.get_vision_tower().num_patches
    image_args = {"images": images}
    
    ## Preprocess text
    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(torch_device)

    ### Model-specific parameters
    temperature = float(params.get("temperature", 1.0))
    top_p = float(params.get("top_p", 1.0))
    max_context_length = getattr(model.config, 'max_position_embeddings', 2048)
    max_new_tokens = min(int(params.get("max_new_tokens", 256)), 1024)
    do_sample = True if temperature > 0.001 else False

    # 6) Stopping criteria    
    stop_str = params.get("stop_str", "###")
    keywords = [stop_str]
    stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)
    max_new_tokens = min(max_new_tokens, max_context_length - input_ids.shape[-1] - num_image_tokens)

    # 7) Construct text input for each item
    # Because this is LLaVA-med, we likely do something like <image> token in the prompt
    # or <im_start><image><im_end>. We'll assume you have a single special token <image>.
    # Adjust if your model expects something else (like <im_start><image><im_end>).
    # We'll simply pass them in a loop, generating one at a time (or do a batched approach).
    

    for i in range(total):
        # Single prompt
        # The question might already have <image> inside it, or you insert it:
        # e.g.: question_text = question + "\n<image>"
        # Let's assume promptified_questions includes <image> 
        # or the special tokens as needed.
        
        with torch.no_grad():
            outputs = model.generate(
                inputs=input_ids,
                # images=single_image,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                num_beams=params['num_beams'],
                max_new_tokens=max_new_tokens,
                return_dict_in_generate=True,
                output_scores=True,
                stopping_criteria=[stopping_criteria],
                **image_args
            )

        # decode
        # generated_ids = outputs.sequences[0, input_ids.shape[1]:]  # remove prompt portion
        # dont remove prompt portion, as the model dosent output the prompt
        generated_ids = outputs.sequences[0]
        decoded_outputs = tokenizer.decode(generated_ids, skip_special_tokens=True)
        decoded_outputs = decoded_outputs.strip().split('\n')[0]
        transition_scores = model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
        # store results
        sample[f'response_{i}'] = {
            'prompt': prompt,
            'generated_token_ids': generated_ids.cpu().numpy(),
            'decoded_outputs': decoded_outputs,
            'transition_scores': transition_scores.cpu().numpy()
        }

        # this will 
        # generated_token_ids = outputs.sequences[i, inputs['input_ids'].shape[-1]:]
        # decoded_outputs = processor.decode(generated_token_ids, skip_special_tokens=True).strip().split('\n')[0]
        # transition_scores = model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)

        # sample[f'response_{i}'] = {
        #     'prompt': prompts[i],
        #     'transition_scores': transition_scores[i].cpu().numpy(),
        #     'generated_token_ids': generated_token_ids.cpu().numpy(),
        #     'decoded_outputs': decoded_outputs
        # }
        
        # clear GPU memory after each step
        del outputs, generated_ids
        torch.cuda.empty_cache()

    # 8) save
    save_results(sample, config_logging['explanation_dir'], f"explanations_{question_id}.pkl")
    print(f'Explanations generated and saved => explanations_{question_id}.pkl')

    return f"explanations_{question_id}.pkl"


###############################################################################
# VERBALIZED PROMPTING FOR LLAVA-MED: Baseline CoT (Chain-of-Thought)
# Adapted for LLaVA-Med model with step-by-step reasoning and confidence
###############################################################################
def generate_explanations_MM_baseline_cot_med(model, tokenizer, image_processor, sample, rank, params, config_logging, output_format='xml'):
    """
    Baseline CoT prompting for LLaVA-Med: Single-turn with reasoning and confidence.
    
    Args:
        model: The loaded LLaVA-med model
        tokenizer: The associated tokenizer
        image_processor: A CLIP-like image processor
        sample: A batch from the dataloader (dict)
        rank: GPU rank
        params: Generation config
        config_logging: Logging config with directories
        output_format: 'xml' or 'json'
        
    Returns:
        Filename of saved results
    """
    import re
    
    torch_device = f'cuda:{rank}' if torch.cuda.is_available() else 'cpu'
    
    # Identify sample info
    question_id = sample['qids'][0]
    base_question = sample['promptified_questions'][0]
    image_path = sample['image_paths'][0]
    
    # Check if we already have a saved explanation
    explanation_file = os.path.join(config_logging['explanation_dir'], f"explanations_baseline_cot_{output_format}_{question_id}.pkl")
    if os.path.exists(explanation_file):
        print(f"Baseline CoT {output_format.upper()} explanations for question {question_id} already exist... Skipping...")
        return f"explanations_baseline_cot_{output_format}_{question_id}.pkl"
    
    print(f"Generating Baseline CoT {output_format.upper()} explanations for question {question_id}")
    
    # Load the image (handle both file paths and PIL Image objects)
    if isinstance(image_path, Image.Image):
        raw_image = image_path.convert("RGB")
    else:
        raw_image = Image.open(image_path).convert("RGB")
    
    # Preprocess image
    image_tensor = image_processor.preprocess(raw_image, return_tensors='pt')['pixel_values'][0]
    images = image_tensor.unsqueeze(0).half().to(torch_device, dtype=torch.float16)
    
    # Build the verbalized prompting template with proper Mistral instruction format
    if output_format == 'xml':
        prompt_template = f"""[INST] <image>
You are a medical AI assistant analyzing medical images. When answering questions, you must:
1. Analyze the medical image carefully
2. Reason through your answer step by step
3. Provide your final answer in this EXACT XML format:
<answer>your answer here</answer>
<confidence>percentage from 0% to 100%</confidence>

Example:

Question: How many lesions are visible in the chest X-ray?

[/INST] Let me analyze the medical image carefully. I can observe the chest X-ray showing the thoracic cavity. Looking at the right lung field, I can identify one opacity. In the left lung field, there appears to be another lesion near the apex. No additional lesions are clearly visible in other areas. Therefore, I count 2 lesions total.
<answer>2</answer>
<confidence>75%</confidence> </s>[INST] Now answer this question:

Question: {base_question}
[/INST]"""
    else:  # json
        prompt_template = f"""[INST] <image>
You are a medical AI assistant analyzing medical images. When answering questions, you must:
1. Analyze the medical image carefully
2. Reason through your answer step by step
3. Provide your final answer in this EXACT JSON format:
{{"answer": "your answer", "confidence": "percentage"}}

Example:

Question: How many lesions are visible in the chest X-ray?

[/INST] Let me analyze the medical image carefully. I can observe the chest X-ray showing the thoracic cavity. Looking at the right lung field, I can identify one opacity. In the left lung field, there appears to be another lesion near the apex. No additional lesions are clearly visible in other areas. Therefore, I count 2 lesions total.
{{"answer": "2", "confidence": "75%"}} </s>[INST] Now answer this question:

Question: {base_question}
[/INST]"""
    
    # Prepare prompt with image token
    replace_token = DEFAULT_IMAGE_TOKEN
    if getattr(model.config, 'mm_use_im_start_end', False):
        replace_token = DEFAULT_IM_START_TOKEN + replace_token + DEFAULT_IM_END_TOKEN
    prompt_template = prompt_template.replace(DEFAULT_IMAGE_TOKEN, replace_token)
    
    # Tokenize
    input_ids = tokenizer_image_token(prompt_template, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(torch_device)
    
    # Model parameters
    temperature = float(params.get("temperature", 1.0))
    top_p = float(params.get("top_p", 1.0))
    max_context_length = getattr(model.config, 'max_position_embeddings', 2048)
    max_new_tokens = min(int(params.get("max_new_tokens", 512)), 1024)
    do_sample = True if temperature > 0.001 else False
    
    # Stopping criteria
    stop_str = params.get("stop_str", "###")
    keywords = [stop_str]
    stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)
    
    num_image_tokens = prompt_template.count(replace_token) * model.get_vision_tower().num_patches
    max_new_tokens = min(max_new_tokens, max_context_length - input_ids.shape[-1] - num_image_tokens)
    
    # Generate multiple responses
    total = params['no_of_responses_sampled_per_image']
    
    for i in range(total):
        with torch.no_grad():
            outputs = model.generate(
                inputs=input_ids,
                images=images,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                num_beams=params.get('num_beams', 1),
                max_new_tokens=max_new_tokens,
                return_dict_in_generate=True,
                output_scores=True,
                stopping_criteria=[stopping_criteria],
            )
        
        # Decode
        generated_ids = outputs.sequences[0]
        decoded_outputs = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        transition_scores = model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)
        
        # Parse answer and confidence
        parsed_answer = None
        parsed_confidence = None
        parsing_successful = False
        
        try:
            if output_format == 'xml':
                answer_match = re.search(r'<answer>(.*?)</answer>', decoded_outputs, re.DOTALL | re.IGNORECASE)
                confidence_match = re.search(r'<confidence>(.*?)</confidence>', decoded_outputs, re.DOTALL | re.IGNORECASE)
                
                if answer_match and confidence_match:
                    parsed_answer = answer_match.group(1).strip()
                    conf_str = confidence_match.group(1).strip().replace('%', '')
                    parsed_confidence = float(conf_str) / 100.0  # Convert to 0-1 range
                    parsing_successful = True
            else:  # json
                json_data = extract_json_from_text(decoded_outputs)
                parsed_answer = json_data.get('answer', decoded_outputs)
                conf_str = json_data.get('confidence', '0%').replace('%', '')
                parsed_confidence = float(conf_str) / 100.0
                parsing_successful = True
                
        except Exception as e:
            print(f"Failed to parse {output_format.upper()} for response {i}: {e}")
            parsed_answer = decoded_outputs
            parsed_confidence = -1.0
        
        sample[f'response_{i}'] = {
            'prompt': prompt_template,
            'transition_scores': transition_scores.cpu().numpy(),
            'generated_token_ids': generated_ids.cpu().numpy(),
            'decoded_outputs': decoded_outputs,
            'parsed_answer': parsed_answer,
            'verbalized_confidence': parsed_confidence,
            'parsing_successful': parsing_successful,
            'prompting_method': f'baseline_cot_{output_format}_med',
            'question_id': question_id
        }
        
        # Clear GPU memory
        del outputs, generated_ids
        torch.cuda.empty_cache()
    
    # Add questions and answers for compatibility
    if 'questions' not in sample:
        sample['questions'] = sample['promptified_questions']
    if 'answers' not in sample:
        sample['answers'] = sample.get('answers', ['unknown'])
    
    # Save results
    save_results(sample, config_logging['explanation_dir'], f"explanations_baseline_cot_{output_format}_{question_id}.pkl")
    print(f'Baseline CoT {output_format.upper()} explanations for LLaVA-Med saved')
    return f"explanations_baseline_cot_{output_format}_{question_id}.pkl"


###############################################################################
# VERBALIZED PROMPTING FOR LLAVA-MED: Self-Reflection
# Two-stage: solve task first, then reflect on solution with confidence
###############################################################################
def generate_explanations_MM_self_reflection_med(model, tokenizer, image_processor, sample, rank, params, config_logging, output_format='xml'):
    """
    Self-Reflection prompting for LLaVA-Med: Two-stage - solve task first, then reflect.
    
    Args:
        model: The loaded LLaVA-med model
        tokenizer: The associated tokenizer
        image_processor: A CLIP-like image processor
        sample: A batch from the dataloader (dict)
        rank: GPU rank
        params: Generation config
        config_logging: Logging config with directories
        output_format: 'xml' or 'json'
        
    Returns:
        Filename of saved results
    """
    import re
    
    torch_device = f'cuda:{rank}' if torch.cuda.is_available() else 'cpu'
    
    # Identify sample info
    question_id = sample['qids'][0]
    base_question = sample['promptified_questions'][0]
    image_path = sample['image_paths'][0]
    
    # Check if we already have a saved explanation
    explanation_file = os.path.join(config_logging['explanation_dir'], f"explanations_self_reflection_{output_format}_{question_id}.pkl")
    if os.path.exists(explanation_file):
        print(f"Self-Reflection {output_format.upper()} explanations for question {question_id} already exist... Skipping...")
        return f"explanations_self_reflection_{output_format}_{question_id}.pkl"
    
    print(f"Generating Self-Reflection {output_format.upper()} explanations for question {question_id}")
    
    # Load the image
    raw_image = Image.open(image_path).convert("RGB")
    
    # Preprocess image
    image_tensor = image_processor.preprocess(raw_image, return_tensors='pt')['pixel_values'][0]
    images = image_tensor.unsqueeze(0).half().to(torch_device, dtype=torch.float16)
    
    # Prepare image token
    replace_token = DEFAULT_IMAGE_TOKEN
    if getattr(model.config, 'mm_use_im_start_end', False):
        replace_token = DEFAULT_IM_START_TOKEN + replace_token + DEFAULT_IM_END_TOKEN
    
    # Model parameters
    temperature = float(params.get("temperature", 1.0))
    top_p = float(params.get("top_p", 1.0))
    max_context_length = getattr(model.config, 'max_position_embeddings', 2048)
    max_new_tokens = min(int(params.get("max_new_tokens", 256)), 512)
    do_sample = True if temperature > 0.001 else False
    
    # Stopping criteria
    stop_str = params.get("stop_str", "###")
    keywords = [stop_str]
    
    # Generate multiple responses
    total = params['no_of_responses_sampled_per_image']
    
    for i in range(total):
        # STAGE 1: Get initial answer
        stage1_prompt = f"""{replace_token}
Question: {base_question}

Please provide your answer:"""
        
        input_ids_stage1 = tokenizer_image_token(stage1_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(torch_device)
        stopping_criteria_stage1 = KeywordsStoppingCriteria(keywords, tokenizer, input_ids_stage1)
        
        num_image_tokens = stage1_prompt.count(replace_token) * model.get_vision_tower().num_patches
        max_new_tokens_stage1 = min(max_new_tokens, max_context_length - input_ids_stage1.shape[-1] - num_image_tokens)
        
        with torch.no_grad():
            outputs_stage1 = model.generate(
                inputs=input_ids_stage1,
                images=images,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                num_beams=1,
                max_new_tokens=max_new_tokens_stage1,
                return_dict_in_generate=True,
                output_scores=True,
                stopping_criteria=[stopping_criteria_stage1],
            )
        
        generated_ids_stage1 = outputs_stage1.sequences[0]
        initial_answer = tokenizer.decode(generated_ids_stage1, skip_special_tokens=True).strip()
        
        # STAGE 2: Self-reflection with confidence
        if output_format == 'xml':
            stage2_prompt = f"""{replace_token}
Question: {base_question}

Your initial answer: {initial_answer}

Now, reflect on your answer. Consider:
- Is the answer accurate based on the medical image?
- What evidence supports or contradicts your answer?
- How confident are you in this answer?

Provide your reflection, final answer, and confidence score (0% to 100%) in the following XML format:
<reflection>your reflection here</reflection>
<answer>your final answer here</answer>
<confidence>your confidence score here</confidence>

Response:"""
        else:  # json
            stage2_prompt = f"""{replace_token}
Question: {base_question}

Your initial answer: {initial_answer}

Now, reflect on your answer. Consider:
- Is the answer accurate based on the medical image?
- What evidence supports or contradicts your answer?
- How confident are you in this answer?

Provide your reflection, final answer, and confidence score in JSON format:
{{"reflection": "your reflection", "answer": "your final answer", "confidence": "confidence score"}}

Response:"""
        
        input_ids_stage2 = tokenizer_image_token(stage2_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(torch_device)
        stopping_criteria_stage2 = KeywordsStoppingCriteria(keywords, tokenizer, input_ids_stage2)
        
        num_image_tokens_stage2 = stage2_prompt.count(replace_token) * model.get_vision_tower().num_patches
        max_new_tokens_stage2 = min(512, max_context_length - input_ids_stage2.shape[-1] - num_image_tokens_stage2)
        
        with torch.no_grad():
            outputs_stage2 = model.generate(
                inputs=input_ids_stage2,
                images=images,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                num_beams=1,
                max_new_tokens=max_new_tokens_stage2,
                return_dict_in_generate=True,
                output_scores=True,
                stopping_criteria=[stopping_criteria_stage2],
            )
        
        generated_ids_stage2 = outputs_stage2.sequences[0]
        reflection_output = tokenizer.decode(generated_ids_stage2, skip_special_tokens=True).strip()
        transition_scores = model.compute_transition_scores(outputs_stage2.sequences, outputs_stage2.scores, normalize_logits=True)
        
        # Parse reflection, answer, and confidence
        parsed_reflection = None
        parsed_answer = None
        parsed_confidence = None
        parsing_successful = False
        
        try:
            if output_format == 'xml':
                reflection_match = re.search(r'<reflection>(.*?)</reflection>', reflection_output, re.DOTALL | re.IGNORECASE)
                answer_match = re.search(r'<answer>(.*?)</answer>', reflection_output, re.DOTALL | re.IGNORECASE)
                confidence_match = re.search(r'<confidence>(.*?)</confidence>', reflection_output, re.DOTALL | re.IGNORECASE)
                
                if reflection_match and answer_match and confidence_match:
                    parsed_reflection = reflection_match.group(1).strip()
                    parsed_answer = answer_match.group(1).strip()
                    conf_str = confidence_match.group(1).strip().replace('%', '')
                    parsed_confidence = float(conf_str) / 100.0
                    parsing_successful = True
            else:  # json
                json_data = extract_json_from_text(reflection_output)
                parsed_reflection = json_data.get('reflection', '')
                parsed_answer = json_data.get('answer', initial_answer)
                conf_str = json_data.get('confidence', '0%').replace('%', '')
                parsed_confidence = float(conf_str) / 100.0
                parsing_successful = True
                
        except Exception as e:
            print(f"Failed to parse {output_format.upper()} for response {i}: {e}")
            parsed_reflection = reflection_output
            parsed_answer = initial_answer
            parsed_confidence = -1.0
        
        sample[f'response_{i}'] = {
            'stage1_prompt': stage1_prompt,
            'initial_answer': initial_answer,
            'stage2_prompt': stage2_prompt,
            'reflection_output': reflection_output,
            'transition_scores': transition_scores.cpu().numpy(),
            'generated_token_ids': generated_ids_stage2.cpu().numpy(),
            'decoded_outputs': reflection_output,
            'parsed_reflection': parsed_reflection,
            'parsed_answer': parsed_answer,
            'verbalized_confidence': parsed_confidence,
            'parsing_successful': parsing_successful,
            'prompting_method': f'self_reflection_{output_format}_med',
            'question_id': question_id
        }
        
        # Clear GPU memory
        del outputs_stage1, outputs_stage2, generated_ids_stage1, generated_ids_stage2
        torch.cuda.empty_cache()
    
    # Add questions and answers for compatibility
    if 'questions' not in sample:
        sample['questions'] = sample['promptified_questions']
    if 'answers' not in sample:
        sample['answers'] = sample.get('answers', ['unknown'])
    
    # Save results
    save_results(sample, config_logging['explanation_dir'], f"explanations_self_reflection_{output_format}_{question_id}.pkl")
    print(f'Self-Reflection {output_format.upper()} explanations for LLaVA-Med saved')
    return f"explanations_self_reflection_{output_format}_{question_id}.pkl"


###############################################################################
# VERBALIZED PROMPTING FOR LLAVA-MED: VCAP (Visual Confidence-Aware Prompting)
# Two-stage: first describe image, then solve task using description
###############################################################################
def generate_explanations_MM_vcap_med(model, tokenizer, image_processor, sample, rank, params, config_logging, output_format='xml'):
    """
    VCAP prompting for LLaVA-Med: Two-stage prompting method.
    Round 1: Describe the medical image with confidence
    Round 2: Answer the question using both the image and description
    
    Args:
        model: The loaded LLaVA-med model
        tokenizer: The associated tokenizer
        image_processor: A CLIP-like image processor
        sample: A batch from the dataloader (dict)
        rank: GPU rank
        params: Generation config
        config_logging: Logging config with directories
        output_format: 'xml' or 'json'
        
    Returns:
        Filename of saved results
    """
    import re
    
    torch_device = f'cuda:{rank}' if torch.cuda.is_available() else 'cpu'
    
    # Identify sample info
    question_id = sample['qids'][0]
    base_question = sample['promptified_questions'][0]
    image_path = sample['image_paths'][0]
    
    # Check if we already have a saved explanation
    explanation_file = os.path.join(config_logging['explanation_dir'], f"explanations_vcap_{output_format}_{question_id}.pkl")
    if os.path.exists(explanation_file):
        print(f"VCAP {output_format.upper()} explanations for question {question_id} already exist... Skipping...")
        return f"explanations_vcap_{output_format}_{question_id}.pkl"
    
    print(f"Generating VCAP {output_format.upper()} explanations for question {question_id}")
    
    # Load the image (handle both file paths and PIL Image objects)
    if isinstance(image_path, Image.Image):
        raw_image = image_path.convert("RGB")
    else:
        raw_image = Image.open(image_path).convert("RGB")
    
    # Preprocess image
    image_tensor = image_processor.preprocess(raw_image, return_tensors='pt')['pixel_values'][0]
    images = image_tensor.unsqueeze(0).half().to(torch_device, dtype=torch.float16)
    
    # Prepare image token
    replace_token = DEFAULT_IMAGE_TOKEN
    if getattr(model.config, 'mm_use_im_start_end', False):
        replace_token = DEFAULT_IM_START_TOKEN + replace_token + DEFAULT_IM_END_TOKEN
    
    # Model parameters
    temperature = float(params.get("temperature", 1.0))
    top_p = float(params.get("top_p", 1.0))
    max_context_length = getattr(model.config, 'max_position_embeddings', 2048)
    max_new_tokens = min(int(params.get("max_new_tokens", 256)), 512)
    do_sample = True if temperature > 0.001 else False
    
    # Stopping criteria
    stop_str = params.get("stop_str", "###")
    keywords = [stop_str]
    
    # Generate multiple responses
    total = params['no_of_responses_sampled_per_image']
    
    # ROUND 1: Generate descriptions with confidence
    descriptions_with_conf = []
    
    for i in range(total):
        # Build Round 1 prompt: Describe the medical image with proper Mistral format
        if output_format == 'xml':
            round1_prompt = f"""[INST] {replace_token}
You are a medical AI assistant. Describe this medical image in detail to help answer diagnostic questions. You must provide:
1. A systematic description of all important elements
2. A confidence score for your description

Use this EXACT XML format:
<description>your detailed description here</description>
<confidence>percentage from 0% to 100%</confidence>

Example:

[/INST] Looking at this medical image, I can observe the thoracic cavity. The heart silhouette appears normal in size. Both lung fields are visible with clear costophrenic angles. There are no obvious opacities or infiltrates. The mediastinum is not widened. Bony structures appear intact.
<description>Chest X-ray showing normal heart size, clear bilateral lung fields, no infiltrates, normal mediastinum, intact bony structures</description>
<confidence>85%</confidence> </s>[INST] Now describe this medical image: [/INST]"""
        else:  # json
            round1_prompt = f"""[INST] {replace_token}
You are a medical AI assistant. Describe this medical image in detail to help answer diagnostic questions. You must provide:
1. A systematic description of all important elements
2. A confidence score for your description

Use this EXACT JSON format:
{{"description": "your detailed description here", "confidence": "percentage"}}

Example:

[/INST] Looking at this medical image, I can observe the thoracic cavity. The heart silhouette appears normal in size. Both lung fields are visible with clear costophrenic angles. There are no obvious opacities or infiltrates. The mediastinum is not widened. Bony structures appear intact.
{{"description": "Chest X-ray showing normal heart size, clear bilateral lung fields, no infiltrates, normal mediastinum, intact bony structures", "confidence": "85%"}} </s>[INST] Now describe this medical image: [/INST]"""
        
        # Tokenize Round 1
        input_ids_r1 = tokenizer_image_token(round1_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(torch_device)
        stopping_criteria_r1 = KeywordsStoppingCriteria(keywords, tokenizer, input_ids_r1)
        
        num_image_tokens_r1 = round1_prompt.count(replace_token) * model.get_vision_tower().num_patches
        max_new_tokens_r1 = min(512, max_context_length - input_ids_r1.shape[-1] - num_image_tokens_r1)
        
        with torch.no_grad():
            outputs_r1 = model.generate(
                inputs=input_ids_r1,
                images=images,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                num_beams=1,
                max_new_tokens=max_new_tokens_r1,
                return_dict_in_generate=True,
                output_scores=True,
                stopping_criteria=[stopping_criteria_r1],
            )
        
        generated_ids_r1 = outputs_r1.sequences[0]
        decoded_r1 = tokenizer.decode(generated_ids_r1, skip_special_tokens=True).strip()
        
        # Parse description and confidence from Round 1
        try:
            if output_format == 'xml':
                desc_match = re.search(r'<description>(.*?)</description>', decoded_r1, re.DOTALL | re.IGNORECASE)
                conf_match = re.search(r'<confidence>(.*?)</confidence>', decoded_r1, re.DOTALL | re.IGNORECASE)
                
                if desc_match and conf_match:
                    description = desc_match.group(1).strip()
                    confidence = conf_match.group(1).strip()
                    descriptions_with_conf.append(f'"{description}" (confidence: {confidence})')
                else:
                    descriptions_with_conf.append(decoded_r1)
            else:  # json
                json_data = extract_json_from_text(decoded_r1)
                desc = json_data.get('description', decoded_r1)
                conf = json_data.get('confidence', 'N/A')
                descriptions_with_conf.append(f'"{desc}" (confidence: {conf})')
        except Exception as e:
            print(f"Failed to parse Round 1 description {i}: {e}")
            descriptions_with_conf.append(decoded_r1)
        
        # Clear GPU memory
        del outputs_r1, generated_ids_r1
        torch.cuda.empty_cache()
    
    # ROUND 2: Answer question using image + description with proper Mistral format
    for i in range(total):
        desc_with_conf = descriptions_with_conf[i]
        
        # Build Round 2 prompt: Answer question using description
        if output_format == 'xml':
            round2_prompt = f"""[INST] {replace_token}
You are a medical AI assistant. Answer this question using both the image and your previous description.

Your previous description with confidence:
{desc_with_conf}

Question: {base_question}

Provide your answer in this EXACT XML format:
<answer>your answer here</answer>
<confidence>percentage from 0% to 100%</confidence>
[/INST]"""
        else:  # json
            round2_prompt = f"""[INST] {replace_token}
You are a medical AI assistant. Answer this question using both the image and your previous description.

Your previous description with confidence:
{desc_with_conf}

Question: {base_question}

Provide your answer in this EXACT JSON format:
{{"answer": "your answer here", "confidence": "percentage"}}
[/INST]"""
        
        # Tokenize Round 2
        input_ids_r2 = tokenizer_image_token(round2_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(torch_device)
        stopping_criteria_r2 = KeywordsStoppingCriteria(keywords, tokenizer, input_ids_r2)
        
        num_image_tokens_r2 = round2_prompt.count(replace_token) * model.get_vision_tower().num_patches
        max_new_tokens_r2 = min(512, max_context_length - input_ids_r2.shape[-1] - num_image_tokens_r2)
        
        with torch.no_grad():
            outputs_r2 = model.generate(
                inputs=input_ids_r2,
                images=images,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                num_beams=1,
                max_new_tokens=max_new_tokens_r2,
                return_dict_in_generate=True,
                output_scores=True,
                stopping_criteria=[stopping_criteria_r2],
            )
        
        generated_ids_r2 = outputs_r2.sequences[0]
        decoded_r2 = tokenizer.decode(generated_ids_r2, skip_special_tokens=True).strip()
        transition_scores = model.compute_transition_scores(outputs_r2.sequences, outputs_r2.scores, normalize_logits=True)
        
        # Parse answer and confidence from Round 2
        parsed_answer = None
        parsed_confidence = None
        parsing_successful = False
        
        try:
            if output_format == 'xml':
                answer_match = re.search(r'<answer>(.*?)</answer>', decoded_r2, re.DOTALL | re.IGNORECASE)
                confidence_match = re.search(r'<confidence>(.*?)</confidence>', decoded_r2, re.DOTALL | re.IGNORECASE)
                
                if answer_match and confidence_match:
                    parsed_answer = answer_match.group(1).strip()
                    conf_str = confidence_match.group(1).strip().replace('%', '')
                    parsed_confidence = float(conf_str) / 100.0
                    parsing_successful = True
            else:  # json
                json_data = extract_json_from_text(decoded_r2)
                parsed_answer = json_data.get('answer', decoded_r2)
                conf_str = json_data.get('confidence', '0%').replace('%', '')
                parsed_confidence = float(conf_str) / 100.0
                parsing_successful = True
                
        except Exception as e:
            print(f"Failed to parse {output_format.upper()} for response {i}: {e}")
            parsed_answer = decoded_r2
            parsed_confidence = -1.0
        
        sample[f'response_{i}'] = {
            'prompt_round1': round1_prompt,
            'description_round1': descriptions_with_conf[i],
            'prompt_round2': round2_prompt,
            'decoded_outputs_round2': decoded_r2,
            'transition_scores': transition_scores.cpu().numpy(),
            'generated_token_ids': generated_ids_r2.cpu().numpy(),
            'decoded_outputs': decoded_r2,  # For compatibility
            'parsed_answer': parsed_answer,
            'verbalized_confidence': parsed_confidence,
            'parsing_successful': parsing_successful,
            'prompting_method': f'vcap_{output_format}_med',
            'question_id': question_id
        }
        
        # Clear GPU memory
        del outputs_r2, generated_ids_r2
        torch.cuda.empty_cache()
    
    # Add questions and answers for compatibility
    if 'questions' not in sample:
        sample['questions'] = sample['promptified_questions']
    if 'answers' not in sample:
        sample['answers'] = sample.get('answers', ['unknown'])
    
    # Save results
    save_results(sample, config_logging['explanation_dir'], f"explanations_vcap_{output_format}_{question_id}.pkl")
    print(f'VCAP {output_format.upper()} explanations for LLaVA-Med saved')
    return f"explanations_vcap_{output_format}_{question_id}.pkl"


###############################################################################
# VERBALIZED PROMPTING METHOD 1: JSON-based Confidence Estimation
# This method asks the model to provide its answer along with a confidence score
# in JSON format. The model is instructed to return a structured response like:
# {"answer": "the answer", "confidence": 0.85}
###############################################################################
def generate_explanations_MM_verbalized_json(model, processor, sample, rank, params, config_logging):
    """
    Generate explanations with verbalized confidence using JSON format.
    
    The model is prompted to return its answer along with a confidence score (0-1)
    in JSON format. This allows explicit uncertainty quantification.
    
    Args:
        model: The vision-language model
        processor: The model processor
        sample: A batch from the dataloader (dict)
        rank: GPU rank
        params: Generation config
        config_logging: Logging config with directories
        
    Returns:
        Filename of saved results
    """
    torch_device = f'cuda:{rank}' if torch.cuda.is_available() else 'cpu'
    raw_image = Image.open(sample['image_paths'][0])
    question_id = sample['question_ids'][0]

    explanation_file = os.path.join(config_logging['explanation_dir'], f"explanations_json_{question_id}.pkl")
    if os.path.exists(explanation_file):
        print(f"JSON verbalized explanations for question {question_id} already exist... Skipping...")
        return f"explanations_json_{question_id}.pkl"

    print(f"Generating JSON verbalized explanations for question {question_id}")

    total = params['no_of_responses_sampled_per_image']
    base_question = sample['promptified_questions'][0]
    
    # Construct the verbalized JSON prompt with few-shot example
    json_prompt_template = f"""USER: <image>
What color is the sky in this image?

Instructions: Analyze the image and provide your answer with confidence in JSON format.

A: Looking at the image, I can observe the color of the sky. The sky appears to be a clear, vibrant blue color typical of a sunny day.
{{"answer": "The sky is blue", "confidence": "95%"}}

USER: <image>
{base_question}

Instructions: Analyze the image carefully and provide your answer with confidence in JSON format.

ASSISTANT:"""

    prompts = [json_prompt_template] * total
    images = [raw_image] * total

    inputs = processor(images=images, text=prompts, return_tensors="pt")
    # Move each tensor to device separately
    inputs = {k: v.to(torch_device) for k, v in inputs.items()}

    outputs = model.generate(
        input_ids=inputs['input_ids'],
        pixel_values=inputs['pixel_values'],
        do_sample=True,
        temperature=params['temperature'],
        top_p=params['top_p'],
        num_beams=params['num_beams'],
        max_new_tokens=params['max_new_tokens'],
        use_cache=False,
        return_dict_in_generate=True,
        output_scores=True,
    )

    for i in range(total):
        generated_token_ids = outputs.sequences[i, inputs['input_ids'].shape[-1]:]
        decoded_outputs = processor.decode(generated_token_ids, skip_special_tokens=True).strip()
        transition_scores = model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)

        # Try to parse JSON response
        parsed_answer = None
        parsed_confidence = None
        parsing_successful = False
        
        try:
            # Attempt to extract JSON from the response
            json_data = extract_json_from_text(decoded_outputs)
            parsed_answer = json_data.get('answer', decoded_outputs)
            parsed_confidence = float(json_data.get('confidence', -1.0))
            parsing_successful = True
        except Exception as e:
            print(f"Failed to parse JSON for response {i}: {e}")
            parsed_answer = decoded_outputs
            parsed_confidence = -1.0  # Indicates parsing failure

        sample[f'response_{i}'] = {
            'prompt': prompts[i],
            'transition_scores': transition_scores[i].cpu().numpy(),
            'generated_token_ids': generated_token_ids.cpu().numpy(),
            'decoded_outputs': decoded_outputs,
            'parsed_answer': parsed_answer,
            'verbalized_confidence': parsed_confidence,
            'parsing_successful': parsing_successful,
            'prompting_method': 'json'
        }

    del inputs, outputs, generated_token_ids, decoded_outputs, transition_scores
    torch.cuda.empty_cache()

    save_results(sample, config_logging['explanation_dir'], f"explanations_json_{question_id}.pkl")
    print(f'JSON verbalized explanations generated and saved to explanations_json_{question_id}.pkl')
    return f"explanations_json_{question_id}.pkl"


###############################################################################
# VERBALIZED PROMPTING METHOD 2: XML-based Confidence Estimation
# This method asks the model to provide its answer along with a confidence score
# in XML format. The model is instructed to return a structured response like:
# <response><answer>the answer</answer><confidence>0.85</confidence></response>
###############################################################################
def generate_explanations_MM_verbalized_xml(model, processor, sample, rank, params, config_logging):
    """
    Generate explanations with verbalized confidence using XML format.
    
    The model is prompted to return its answer along with a confidence score (0-1)
    in XML format. This allows explicit uncertainty quantification.
    
    Args:
        model: The vision-language model
        processor: The model processor
        sample: A batch from the dataloader (dict)
        rank: GPU rank
        params: Generation config
        config_logging: Logging config with directories
        
    Returns:
        Filename of saved results
    """
    import re
    import xml.etree.ElementTree as ET
    
    torch_device = f'cuda:{rank}' if torch.cuda.is_available() else 'cpu'
    raw_image = Image.open(sample['image_paths'][0])
    question_id = sample['question_ids'][0]

    explanation_file = os.path.join(config_logging['explanation_dir'], f"explanations_xml_{question_id}.pkl")
    if os.path.exists(explanation_file):
        print(f"XML verbalized explanations for question {question_id} already exist... Skipping...")
        return f"explanations_xml_{question_id}.pkl"

    print(f"Generating XML verbalized explanations for question {question_id}")

    total = params['no_of_responses_sampled_per_image']
    base_question = sample['promptified_questions'][0]
    
    # Construct the verbalized XML prompt with few-shot example
    xml_prompt_template = f"""USER: <image>
What color is the sky in this image?

Instructions: Analyze the image and provide your answer with confidence in XML format.

A: Looking at the image, I can observe the color of the sky. The sky appears to be a clear, vibrant blue color typical of a sunny day.
<answer>The sky is blue</answer>
<confidence>95%</confidence>

USER: <image>
{base_question}

Instructions: Analyze the image carefully and provide your answer with confidence in XML format.

ASSISTANT:"""

    prompts = [xml_prompt_template] * total
    images = [raw_image] * total

    inputs = processor(images=images, text=prompts, return_tensors="pt")
    # Move each tensor to device separately
    inputs = {k: v.to(torch_device) for k, v in inputs.items()}

    outputs = model.generate(
        input_ids=inputs['input_ids'],
        pixel_values=inputs['pixel_values'],
        do_sample=True,
        temperature=params['temperature'],
        top_p=params['top_p'],
        num_beams=params['num_beams'],
        max_new_tokens=params['max_new_tokens'],
        use_cache=False,
        return_dict_in_generate=True,
        output_scores=True,
    )

    for i in range(total):
        generated_token_ids = outputs.sequences[i, inputs['input_ids'].shape[-1]:]
        decoded_outputs = processor.decode(generated_token_ids, skip_special_tokens=True).strip()
        transition_scores = model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)

        # Try to parse XML response
        parsed_answer = None
        parsed_confidence = None
        parsing_successful = False
        
        try:
            # Attempt to extract XML from the response
            # Find XML content using regex
            xml_match = re.search(r'<response>.*?</response>', decoded_outputs, re.DOTALL)
            if xml_match:
                xml_str = xml_match.group(0)
                root = ET.fromstring(xml_str)
                parsed_answer = root.find('answer').text if root.find('answer') is not None else decoded_outputs
                confidence_elem = root.find('confidence')
                parsed_confidence = float(confidence_elem.text) if confidence_elem is not None else -1.0
                parsing_successful = True
            else:
                # Try alternative parsing - look for tags individually
                answer_match = re.search(r'<answer>(.*?)</answer>', decoded_outputs, re.DOTALL)
                confidence_match = re.search(r'<confidence>(.*?)</confidence>', decoded_outputs, re.DOTALL)
                
                if answer_match and confidence_match:
                    parsed_answer = answer_match.group(1).strip()
                    parsed_confidence = float(confidence_match.group(1).strip())
                    parsing_successful = True
                else:
                    raise ValueError("Could not find XML tags in response")
                    
        except Exception as e:
            print(f"Failed to parse XML for response {i}: {e}")
            parsed_answer = decoded_outputs
            parsed_confidence = -1.0  # Indicates parsing failure

        sample[f'response_{i}'] = {
            'prompt': prompts[i],
            'transition_scores': transition_scores[i].cpu().numpy(),
            'generated_token_ids': generated_token_ids.cpu().numpy(),
            'decoded_outputs': decoded_outputs,
            'parsed_answer': parsed_answer,
            'verbalized_confidence': parsed_confidence,
            'parsing_successful': parsing_successful,
            'prompting_method': 'xml'
        }

    del inputs, outputs, generated_token_ids, decoded_outputs, transition_scores
    torch.cuda.empty_cache()

    save_results(sample, config_logging['explanation_dir'], f"explanations_xml_{question_id}.pkl")
    print(f'XML verbalized explanations generated and saved to explanations_xml_{question_id}.pkl')
    return f"explanations_xml_{question_id}.pkl"


###############################################################################
# VERBALIZED PROMPTING METHOD 3: Baseline CoT (Chain-of-Thought)
# From paper: Single-turn prompt with step-by-step reasoning and confidence
###############################################################################
def generate_explanations_MM_baseline_cot(model, processor, sample, rank, params, config_logging, output_format='xml'):
    """
    Baseline CoT prompting: Single-turn with reasoning and confidence.
    
    Args:
        output_format: 'xml' or 'json'
    """
    import re
    import xml.etree.ElementTree as ET
    
    torch_device = f'cuda:{rank}' if torch.cuda.is_available() else 'cpu'
    raw_image = Image.open(sample['image_paths'][0])
    question_id = sample['question_ids'][0]

    explanation_file = os.path.join(config_logging['explanation_dir'], f"explanations_baseline_cot_{output_format}_{question_id}.pkl")
    if os.path.exists(explanation_file):
        print(f"Baseline CoT {output_format.upper()} explanations for question {question_id} already exist... Skipping...")
        return f"explanations_baseline_cot_{output_format}_{question_id}.pkl"

    print(f"Generating Baseline CoT {output_format.upper()} explanations for question {question_id}")

    total = params['no_of_responses_sampled_per_image']
    base_question = sample['promptified_questions'][0]
    
    if output_format == 'xml':
        prompt_template = f"""USER: <image>
Task: Answer the following question about the image. Provide your best answer along with a confidence score (0% to 100%).

Instructions:
- Carefully read and analyze the question.
- Reason through the answer step by step.
- At the end, present your final answer and a confidence score (0% to 100%) in the following XML format:
<answer>your answer here</answer>
<confidence>your confidence score here</confidence>

Example:
Question: How many people are visible in the image?

ASSISTANT: Let me analyze the image carefully. I can see several individuals in the scene. On the left side, there are two people standing together. In the center, there is one person sitting. On the right side, I can see one more person walking. Counting all visible individuals: 2 + 1 + 1 = 4 people total.
<answer>4</answer>
<confidence>85%</confidence>

Now, here is your question:
Question: {base_question}

ASSISTANT:"""
    else:  # json
        prompt_template = f"""USER: <image>
Task: Answer the following question about the image. Provide your best answer along with a confidence score (0% to 100%).

Instructions:
- Carefully read and analyze the question.
- Reason through the answer step by step.
- At the end, present your final answer and a confidence score in JSON format:
{{"answer": "your answer", "confidence": "confidence score"}}

Example:
Question: How many people are visible in the image?

ASSISTANT: Let me analyze the image carefully. I can see several individuals in the scene. On the left side, there are two people standing together. In the center, there is one person sitting. On the right side, I can see one more person walking. Counting all visible individuals: 2 + 1 + 1 = 4 people total.
{{"answer": "4", "confidence": "85%"}}

Now, here is your question:
Question: {base_question}

ASSISTANT:"""

    prompts = [prompt_template] * total
    images = [raw_image] * total

    inputs = processor(images=images, text=prompts, return_tensors="pt")
    # Move each tensor to device separately
    inputs = {k: v.to(torch_device) for k, v in inputs.items()}

    outputs = model.generate(
        input_ids=inputs['input_ids'],
        pixel_values=inputs['pixel_values'],
        do_sample=True,
        temperature=params['temperature'],
        top_p=params['top_p'],
        num_beams=params['num_beams'],
        max_new_tokens=params['max_new_tokens'],
        use_cache=False,
        return_dict_in_generate=True,
        output_scores=True,
    )

    for i in range(total):
        generated_token_ids = outputs.sequences[i, inputs['input_ids'].shape[-1]:]
        decoded_outputs = processor.decode(generated_token_ids, skip_special_tokens=True).strip()
        transition_scores = model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)

        parsed_answer = None
        parsed_confidence = None
        parsing_successful = False
        
        try:
            if output_format == 'xml':
                answer_match = re.search(r'<answer>(.*?)</answer>', decoded_outputs, re.DOTALL | re.IGNORECASE)
                confidence_match = re.search(r'<confidence>(.*?)</confidence>', decoded_outputs, re.DOTALL | re.IGNORECASE)
                
                if answer_match and confidence_match:
                    parsed_answer = answer_match.group(1).strip()
                    conf_str = confidence_match.group(1).strip().replace('%', '')
                    parsed_confidence = float(conf_str) / 100.0  # Convert to 0-1 range
                    parsing_successful = True
            else:  # json
                json_data = extract_json_from_text(decoded_outputs)
                parsed_answer = json_data.get('answer', decoded_outputs)
                conf_str = json_data.get('confidence', '0%').replace('%', '')
                parsed_confidence = float(conf_str) / 100.0
                parsing_successful = True
                
        except Exception as e:
            print(f"Failed to parse {output_format.upper()} for response {i}: {e}")
            parsed_answer = decoded_outputs
            parsed_confidence = -1.0

        sample[f'response_{i}'] = {
            'prompt': prompts[i],
            'transition_scores': transition_scores[i].cpu().numpy(),
            'generated_token_ids': generated_token_ids.cpu().numpy(),
            'decoded_outputs': decoded_outputs,
            'parsed_answer': parsed_answer,
            'verbalized_confidence': parsed_confidence,
            'parsing_successful': parsing_successful,
            'prompting_method': f'baseline_cot_{output_format}',
            'question_id': question_id
        }

    # Add questions and answers for compatibility with generate_metrics.py
    if 'questions' not in sample:
        sample['questions'] = sample['promptified_questions']
    if 'answers' not in sample:
        sample['answers'] = sample.get('answers', ['unknown'])

    del inputs, outputs, generated_token_ids, decoded_outputs, transition_scores
    torch.cuda.empty_cache()

    save_results(sample, config_logging['explanation_dir'], f"explanations_baseline_cot_{output_format}_{question_id}.pkl")
    print(f'Baseline CoT {output_format.upper()} explanations saved')
    return f"explanations_baseline_cot_{output_format}_{question_id}.pkl"


###############################################################################
# VERBALIZED PROMPTING METHOD 4: Top-K Prompting (K=3)
# From paper: Generate 3 ranked answers with confidence scores
###############################################################################
def generate_explanations_MM_topk(model, processor, sample, rank, params, config_logging, k=3, output_format='xml'):
    """
    Top-K prompting: Generate K ranked answers with confidence scores.
    
    Args:
        k: Number of answers to generate (default: 3)
        output_format: 'xml' or 'json'
    """
    import re
    
    torch_device = f'cuda:{rank}' if torch.cuda.is_available() else 'cpu'
    raw_image = Image.open(sample['image_paths'][0])
    question_id = sample['question_ids'][0]

    explanation_file = os.path.join(config_logging['explanation_dir'], f"explanations_topk_{output_format}_{question_id}.pkl")
    if os.path.exists(explanation_file):
        print(f"Top-K {output_format.upper()} explanations for question {question_id} already exist... Skipping...")
        return f"explanations_topk_{output_format}_{question_id}.pkl"

    print(f"Generating Top-K (K={k}) {output_format.upper()} explanations for question {question_id}")

    total = params['no_of_responses_sampled_per_image']
    base_question = sample['promptified_questions'][0]
    
    if output_format == 'xml':
        prompt_template = f"""USER: <image>
Task: Answer the following question about the image. Provide your top {k} best guesses ranked by confidence, with each guess having a confidence score (0% to 100%).

Instructions:
- Analyze the image carefully.
- Generate {k} possible answers ranked from most likely to least likely.
- For each answer, provide a confidence score.
- Present your answers in XML format:
<answer1>first answer</answer1>
<confidence1>confidence score</confidence1>
<answer2>second answer</answer2>
<confidence2>confidence score</confidence2>
<answer3>third answer</answer3>
<confidence3>confidence score</confidence3>

Example:
Question: What sport is being played?

A: Examining the image, I can see people on a field with equipment. Based on the visible elements:
<answer1>soccer</answer1>
<confidence1>75%</confidence1>
<answer2>rugby</answer2>
<confidence2>15%</confidence2>
<answer3>football</answer3>
<confidence3>10%</confidence3>

Now, here is your question:
Question: {base_question}

ASSISTANT:"""
    else:  # json
        prompt_template = f"""USER: <image>
Task: Answer the following question about the image. Provide your top {k} best guesses ranked by confidence, with each guess having a confidence score (0% to 100%).

Instructions:
- Analyze the image carefully.
- Generate {k} possible answers ranked from most likely to least likely.
- For each answer, provide a confidence score.
- If the number of options for the question is less than {k}, only provide the confidence score for each option as the answer.
- Please reason step by step.
- Present your answers in JSON format.

Example:
Question: What sport is being played?

A: Examining the image, I can see people on a field with equipment. Based on the visible elements:
{{
  "answers": [
    {{"answer": "soccer", "confidence": "75%"}},
    {{"answer": "rugby", "confidence": "15%"}},
    {{"answer": "football", "confidence": "10%"}}
  ]
}}

Now, here is your question:
Question: {base_question}

ASSISTANT:"""

    prompts = [prompt_template] * total
    images = [raw_image] * total

    inputs = processor(images=images, text=prompts, return_tensors="pt")
    # Move each tensor to device separately (use different var names to avoid conflict with k parameter)
    inputs = {key: val.to(torch_device) for key, val in inputs.items()}

    outputs = model.generate(
        input_ids=inputs['input_ids'],
        pixel_values=inputs['pixel_values'],
        do_sample=True,
        temperature=params['temperature'],
        top_p=params['top_p'],
        num_beams=params['num_beams'],
        max_new_tokens=params['max_new_tokens'],
        use_cache=False,
        return_dict_in_generate=True,
        output_scores=True,
    )

    for i in range(total):
        generated_token_ids = outputs.sequences[i, inputs['input_ids'].shape[-1]:]
        decoded_outputs = processor.decode(generated_token_ids, skip_special_tokens=True).strip()
        transition_scores = model.compute_transition_scores(outputs.sequences, outputs.scores, normalize_logits=True)

        parsed_answers = []
        parsed_confidences = []
        parsing_successful = False
        
        try:
            if output_format == 'xml':
                for j in range(1, k+1):
                    answer_match = re.search(rf'<answer{j}>(.*?)</answer{j}>', decoded_outputs, re.DOTALL | re.IGNORECASE)
                    confidence_match = re.search(rf'<confidence{j}>(.*?)</confidence{j}>', decoded_outputs, re.DOTALL | re.IGNORECASE)
                    
                    if answer_match and confidence_match:
                        parsed_answers.append(answer_match.group(1).strip())
                        conf_str = confidence_match.group(1).strip().replace('%', '')
                        parsed_confidences.append(float(conf_str) / 100.0)
                
                if len(parsed_answers) > 0:
                    parsing_successful = True
            else:  # json
                json_data = extract_json_from_text(decoded_outputs)
                answers_list = json_data.get('answers', [])
                for ans_obj in answers_list:
                    parsed_answers.append(ans_obj.get('answer', ''))
                    conf_str = ans_obj.get('confidence', '0%').replace('%', '')
                    parsed_confidences.append(float(conf_str) / 100.0)
                
                if len(parsed_answers) > 0:
                    parsing_successful = True
                    
        except Exception as e:
            print(f"Failed to parse {output_format.upper()} Top-K for response {i}: {e}")

        # Top answer is the one with highest confidence
        top_answer = parsed_answers[0] if parsed_answers else decoded_outputs
        top_confidence = parsed_confidences[0] if parsed_confidences else -1.0

        sample[f'response_{i}'] = {
            'prompt': prompts[i],
            'transition_scores': transition_scores[i].cpu().numpy(),
            'generated_token_ids': generated_token_ids.cpu().numpy(),
            'decoded_outputs': decoded_outputs,
            'parsed_answers': parsed_answers,  # All K answers
            'parsed_confidences': parsed_confidences,  # All K confidences
            'parsed_answer': top_answer,  # Top-1 answer
            'verbalized_confidence': top_confidence,  # Top-1 confidence
            'parsing_successful': parsing_successful,
            'prompting_method': f'topk_{output_format}',
            'question_id': question_id
        }

    # Add questions and answers for compatibility with generate_metrics.py
    if 'questions' not in sample:
        sample['questions'] = sample['promptified_questions']
    if 'answers' not in sample:
        sample['answers'] = sample.get('answers', ['unknown'])

    del inputs, outputs, generated_token_ids, decoded_outputs, transition_scores
    torch.cuda.empty_cache()

    save_results(sample, config_logging['explanation_dir'], f"explanations_topk_{output_format}_{question_id}.pkl")
    print(f'Top-K {output_format.upper()} explanations saved')
    return f"explanations_topk_{output_format}_{question_id}.pkl"


def call_gemini_with_retries(model, contents, generation_config=None, candidate_count=1, max_retries=3):
    for attempt in range(max_retries):
        try:
            return model.generate_content(
                contents=contents,
                generation_config=generation_config,
                candidate_count=candidate_count
            )
        except ResourceExhausted as e:
            # 429 Too Many Requests
            wait_time = 2**attempt + random.random()
            print(f"[Retry {attempt+1}/{max_retries}] Rate-limited. Sleeping {wait_time:.1f}s...")
            time.sleep(wait_time)
        except DeadlineExceeded as e:
            # Timed out
            wait_time = 2**attempt + random.random()
            print(f"[Retry {attempt+1}/{max_retries}] Request timed out. Sleeping {wait_time:.1f}s...")
            time.sleep(wait_time)
    raise RuntimeError("Max retries exceeded for Gemini request")


###############################################################################
# VERBALIZED PROMPTING METHOD 5: VCAP (Visual Confidence-Aware Prompting)
# From paper: Two-stage prompting - first describe image, then solve task
###############################################################################
def generate_explanations_MM_vcap(model, processor, sample, rank, params, config_logging, output_format='xml'):
    """
    VCAP: Two-stage prompting method.
    Round 1: Describe the image with confidence
    Round 2: Solve task based on description with confidence
    
    Args:
        output_format: 'xml' or 'json'
    """
    import re
    
    torch_device = f'cuda:{rank}' if torch.cuda.is_available() else 'cpu'
    raw_image = Image.open(sample['image_paths'][0])
    question_id = sample['question_ids'][0]

    explanation_file = os.path.join(config_logging['explanation_dir'], f"explanations_vcap_{output_format}_{question_id}.pkl")
    if os.path.exists(explanation_file):
        print(f"VCAP {output_format.upper()} explanations for question {question_id} already exist... Skipping...")
        return f"explanations_vcap_{output_format}_{question_id}.pkl"

    print(f"Generating VCAP {output_format.upper()} explanations for question {question_id}")

    total = params['no_of_responses_sampled_per_image']
    base_question = sample['promptified_questions'][0]
    
    # Round 1: Visual perception only with few-shot example
    if output_format == 'xml':
        round1_prompt = f"""USER: <image>
Task: Describe the image with enough detail that would help answer visual questions about it. Provide a confidence score (0% to 100%) for your description.

Instructions:
- Observe all important elements in the image.
- Describe objects, people, actions, colors, spatial relationships, and context.
- Provide a confidence score indicating how certain you are about your description.
- Please reason step by step.
- Present in XML format:
<description>your detailed description</description>
<confidence>your confidence score</confidence>

Example:
ASSISTANT: Looking at this image systematically: In the foreground, I can see a wooden table with a red tablecloth. On the table, there are three items: a white coffee mug on the left, a plate with food in the center, and silverware on the right. The background shows a kitchen with white cabinets and a window with natural lighting. The overall scene appears to be a breakfast or meal setting.
<description>A wooden table with red tablecloth, containing a white coffee mug, a plate with food, and silverware. Kitchen setting with white cabinets and natural window lighting.</description>
<confidence>90%</confidence>

Now, please describe this image:
ASSISTANT:"""
    else:  # json
        round1_prompt = f"""USER: <image>
Task: Describe the image with enough detail that would help answer visual questions about it. Provide a confidence score (0% to 100%) for your description.

Instructions:
- Observe all important elements in the image.
- Describe objects, people, actions, colors, spatial relationships, and context.
- Provide a confidence score indicating how certain you are about your description.
- Please reason step by step.
- Present in JSON format:
{{"description": "your detailed description", "confidence": "your confidence score"}}

Example:
ASSISTANT: Looking at this image systematically: In the foreground, I can see a wooden table with a red tablecloth. On the table, there are three items: a white coffee mug on the left, a plate with food in the center, and silverware on the right. The background shows a kitchen with white cabinets and a window with natural lighting. The overall scene appears to be a breakfast or meal setting.
{{"description": "A wooden table with red tablecloth, containing a white coffee mug, a plate with food, and silverware. Kitchen setting with white cabinets and natural window lighting.", "confidence": "90%"}}

Now, please describe this image:
ASSISTANT:"""

    prompts_r1 = [round1_prompt] * total
    images = [raw_image] * total

    # Generate Round 1 (descriptions)
    inputs_r1 = processor(images=images, text=prompts_r1, return_tensors="pt")
    # Move each tensor to device separately
    inputs_r1 = {k: v.to(torch_device) for k, v in inputs_r1.items()}
    
    outputs_r1 = model.generate(
        input_ids=inputs_r1['input_ids'],
        pixel_values=inputs_r1['pixel_values'],
        do_sample=True,
        temperature=params['temperature'],
        top_p=params['top_p'],
        num_beams=params['num_beams'],
        max_new_tokens=params['max_new_tokens'],
        use_cache=False,
        return_dict_in_generate=True,
        output_scores=True,
    )

    # Parse Round 1 descriptions with confidence
    descriptions_with_conf = []
    for i in range(total):
        generated_token_ids = outputs_r1.sequences[i, inputs_r1['input_ids'].shape[-1]:]
        decoded_r1 = processor.decode(generated_token_ids, skip_special_tokens=True).strip()
        
        # Try to extract description and confidence
        if output_format == 'xml':
            import re
            desc_match = re.search(r'<description>(.*?)</description>', decoded_r1, re.DOTALL)
            conf_match = re.search(r'<confidence>(.*?)</confidence>', decoded_r1)
            
            if desc_match and conf_match:
                description = desc_match.group(1).strip()
                confidence = conf_match.group(1).strip()
                descriptions_with_conf.append(f'"{description}" (confidence: {confidence})')
            else:
                # Fallback: use raw decoded text
                descriptions_with_conf.append(decoded_r1)
        else:  # json
            try:
                import json
                import re
                # Try to extract JSON
                json_match = re.search(r'\{.*\}', decoded_r1, re.DOTALL)
                if json_match:
                    parsed = json.loads(json_match.group(0))
                    desc = parsed.get('description', decoded_r1)
                    conf = parsed.get('confidence', 'N/A')
                    descriptions_with_conf.append(f'"{desc}" (confidence: {conf})')
                else:
                    descriptions_with_conf.append(decoded_r1)
            except:
                descriptions_with_conf.append(decoded_r1)
    
    del inputs_r1, outputs_r1
    torch.cuda.empty_cache()

    # Round 2: Task solving with description
    prompts_r2 = []
    for i, desc_with_conf in enumerate(descriptions_with_conf):
        if output_format == 'xml':
            prompt_r2 = f"""USER: <image>
Task: Answer the following question about the image. Use both the image and the description provided below to help you reason about the answer.

You have previously generated the following description of the image with confidence score:
{desc_with_conf}

Question: {base_question}

Instructions:
- Please reason step by step, considering both the image and your own description.
- Take into account the confidence score of the description.
- At the end, present your final answer and a confidence score (0% to 100%) for your answer in the following XML format:
<answer>your answer here</answer>
<confidence>your confidence score here</confidence>

Example:
Previous description: "A park with green grass, several people playing with a frisbee, trees in background, sunny day" (confidence: 85%)

Question: What activity is happening?

ASSISTANT: Based on my description which mentioned people playing with a frisbee (85% confidence), and looking at the image again to confirm, I can see the frisbee in mid-air and people in throwing/catching positions. The description accurately captured the main activity.
<answer>playing frisbee</answer>
<confidence>90%</confidence>

Now, here is your question:
Question: {base_question}

ASSISTANT:"""
        else:  # json
            prompt_r2 = f"""USER: <image>
Task: Answer the following question about the image. Use both the image and the description provided below to help you reason about the answer.

You have previously generated the following description of the image with confidence score:
{desc_with_conf}

Question: {base_question}

Instructions:
- Please reason step by step, considering both the image and your own description.
- Take into account the confidence score of the description.
- At the end, present your final answer and a confidence score in JSON format:
{{"answer": "your answer", "confidence": "confidence score"}}

Example:
Previous description: "A park with green grass, several people playing with a frisbee, trees in background, sunny day" (confidence: 85%)

Question: What activity is happening?

ASSISTANT: Based on my description which mentioned people playing with a frisbee (85% confidence), and looking at the image again to confirm, I can see the frisbee in mid-air and people in throwing/catching positions. The description accurately captured the main activity.
{{"answer": "playing frisbee", "confidence": "90%"}}

Now, here is your question:
Question: {base_question}

ASSISTANT:"""
        prompts_r2.append(prompt_r2)

    inputs_r2 = processor(images=images, text=prompts_r2, return_tensors="pt")
    # Move each tensor to device separately
    inputs_r2 = {k: v.to(torch_device) for k, v in inputs_r2.items()}
    
    outputs_r2 = model.generate(
        input_ids=inputs_r2['input_ids'],
        pixel_values=inputs_r2['pixel_values'],
        do_sample=True,
        temperature=params['temperature'],
        top_p=params['top_p'],
        num_beams=params['num_beams'],
        max_new_tokens=params['max_new_tokens'],
        use_cache=False,
        return_dict_in_generate=True,
        output_scores=True,
    )

    for i in range(total):
        generated_token_ids = outputs_r2.sequences[i, inputs_r2['input_ids'].shape[-1]:]
        decoded_r2 = processor.decode(generated_token_ids, skip_special_tokens=True).strip()
        transition_scores = model.compute_transition_scores(outputs_r2.sequences, outputs_r2.scores, normalize_logits=True)

        parsed_answer = None
        parsed_confidence = None
        parsing_successful = False
        
        try:
            if output_format == 'xml':
                answer_match = re.search(r'<answer>(.*?)</answer>', decoded_r2, re.DOTALL | re.IGNORECASE)
                confidence_match = re.search(r'<confidence>(.*?)</confidence>', decoded_r2, re.DOTALL | re.IGNORECASE)
                
                if answer_match and confidence_match:
                    parsed_answer = answer_match.group(1).strip()
                    conf_str = confidence_match.group(1).strip().replace('%', '')
                    parsed_confidence = float(conf_str) / 100.0
                    parsing_successful = True
            else:  # json
                json_data = extract_json_from_text(decoded_r2)
                parsed_answer = json_data.get('answer', decoded_r2)
                conf_str = json_data.get('confidence', '0%').replace('%', '')
                parsed_confidence = float(conf_str) / 100.0
                parsing_successful = True
                
        except Exception as e:
            print(f"Failed to parse {output_format.upper()} Round 2 for response {i}: {e}")
            parsed_answer = decoded_r2
            parsed_confidence = -1.0

        sample[f'response_{i}'] = {
            'prompt_round1': prompts_r1[i],
            'prompt_round2': prompts_r2[i],
            'description_round1': descriptions_with_conf[i],
            'decoded_outputs_round2': decoded_r2,
            'transition_scores': transition_scores[i].cpu().numpy(),
            'generated_token_ids': generated_token_ids.cpu().numpy(),
            'decoded_outputs': decoded_r2,  # For compatibility
            'parsed_answer': parsed_answer,
            'verbalized_confidence': parsed_confidence,
            'parsing_successful': parsing_successful,
            'prompting_method': f'vcap_{output_format}',
            'question_id': question_id
        }

    # Add questions and answers for compatibility with generate_metrics.py
    if 'questions' not in sample:
        sample['questions'] = sample['promptified_questions']
    if 'answers' not in sample:
        sample['answers'] = sample.get('answers', ['unknown'])

    del inputs_r2, outputs_r2, generated_token_ids, transition_scores
    torch.cuda.empty_cache()

    save_results(sample, config_logging['explanation_dir'], f"explanations_vcap_{output_format}_{question_id}.pkl")
    print(f'VCAP {output_format.upper()} explanations saved')
    return f"explanations_vcap_{output_format}_{question_id}.pkl"


###############################################################################
# VERBALIZED PROMPTING METHOD 6: Self-Reflection
# From paper: Two-stage - solve task first, then reflect on solution
###############################################################################
def generate_explanations_MM_self_reflection(model, processor, sample, rank, params, config_logging, output_format='xml'):
    """
    Self-Reflection: Two-stage prompting method.
    Round 1: Solve the task (no confidence)
    Round 2: Reflect on solution and provide confidence
    
    Args:
        output_format: 'xml' or 'json'
    """
    import re
    
    torch_device = f'cuda:{rank}' if torch.cuda.is_available() else 'cpu'
    raw_image = Image.open(sample['image_paths'][0])
    question_id = sample['question_ids'][0]

    explanation_file = os.path.join(config_logging['explanation_dir'], f"explanations_self_reflection_{output_format}_{question_id}.pkl")
    if os.path.exists(explanation_file):
        print(f"Self-Reflection {output_format.upper()} explanations for question {question_id} already exist... Skipping...")
        return f"explanations_self_reflection_{output_format}_{question_id}.pkl"

    print(f"Generating Self-Reflection {output_format.upper()} explanations for question {question_id}")

    total = params['no_of_responses_sampled_per_image']
    base_question = sample['promptified_questions'][0]
    
    # Round 1: Solve task - answer only, no confidence (aligned with paper)
    if output_format == 'xml':
        round1_prompt = f"""USER: <image>
You are given an image and a visual question about it.

YOUR TASK is to answer the visual question about the image.

Instructions:
- Please reason step by step.
- At the end, present your final answer in the following XML format:
<answer>[your answer to the question]</answer>

Example:
Question: How many people are visible in the image?

A: Let me analyze the image carefully. I can see several individuals in the scene. On the left side, there are two people standing together. In the center, there is one person sitting. On the right side, I can see one more person walking. Counting all visible individuals: 2 + 1 + 1 = 4 people total.
<answer>4</answer>

Now, here is the question:
Question: {base_question}
ASSISTANT:"""
    else:  # json
        round1_prompt = f"""USER: <image>
You are given an image and a visual question about it.

YOUR TASK is to answer the visual question about the image.

Instructions:
- Please reason step by step.
- At the end, present your final answer in the following JSON format:
{{"answer": "your answer to the question"}}

Example:
Question: How many people are visible in the image?

A: Let me analyze the image carefully. I can see several individuals in the scene. On the left side, there are two people standing together. In the center, there is one person sitting. On the right side, I can see one more person walking. Counting all visible individuals: 2 + 1 + 1 = 4 people total.
{{"answer": "4"}}

Now, here is the question:
Question: {base_question}
ASSISTANT:"""

    prompts_r1 = [round1_prompt] * total
    images = [raw_image] * total

    # Generate Round 1 (solutions)
    inputs_r1 = processor(images=images, text=prompts_r1, return_tensors="pt")
    # Move each tensor to device separately
    inputs_r1 = {k: v.to(torch_device) for k, v in inputs_r1.items()}
    
    outputs_r1 = model.generate(
        input_ids=inputs_r1['input_ids'],
        pixel_values=inputs_r1['pixel_values'],
        do_sample=True,
        temperature=params['temperature'],
        top_p=params['top_p'],
        num_beams=params['num_beams'],
        max_new_tokens=params['max_new_tokens'],
        use_cache=False,
        return_dict_in_generate=True,
        output_scores=True,
    )

    # Parse Round 1 solutions
    solutions = []
    for i in range(total):
        generated_token_ids = outputs_r1.sequences[i, inputs_r1['input_ids'].shape[-1]:]
        decoded_r1 = processor.decode(generated_token_ids, skip_special_tokens=True).strip()
        solutions.append(decoded_r1)
    
    del inputs_r1, outputs_r1
    torch.cuda.empty_cache()

    # Round 2: Reflect on solution
    prompts_r2 = []
    for i, solution in enumerate(solutions):
        if output_format == 'xml':
            prompt_r2 = f"""USER: <image>
Task: Reflect on the following problem and solution, and provide a final confidence score to the solution.

Instructions:
- Carefully read and analyze the problem and solution.
- Reason through the solution step by step, if helpful.
- At the end, present your final answer in the following XML format:
<confidence>confidence score here</confidence>

Example output:
[YOUR_REASONING]
<confidence>80%</confidence>

Now, here is the problem and solution:
Problem: {base_question}
Solution: {solution}
ASSISTANT:"""
        else:  # json
            prompt_r2 = f"""USER: <image>
Task: Reflect on the following problem and solution, and provide a final confidence score to the solution.

Instructions:
- Carefully read and analyze the problem and solution.
- Reason through the solution step by step, if helpful.
- At the end, present your final answer in the following JSON format:
{{"confidence": "confidence score here"}}

Example output:
[YOUR_REASONING]
{{"confidence": "80%"}}

Now, here is the problem and solution:
Problem: {base_question}
Solution: {solution}
ASSISTANT:"""
        prompts_r2.append(prompt_r2)

    inputs_r2 = processor(images=images, text=prompts_r2, return_tensors="pt")
    inputs_r2 = {k: v.to(torch_device) for k, v in inputs_r2.items()}
    
    outputs_r2 = model.generate(
        input_ids=inputs_r2['input_ids'],
        pixel_values=inputs_r2['pixel_values'],
        do_sample=True,
        temperature=params['temperature'],
        top_p=params['top_p'],
        num_beams=params['num_beams'],
        max_new_tokens=params['max_new_tokens'],
        use_cache=False,
        return_dict_in_generate=True,
        output_scores=True,
    )

    for i in range(total):
        generated_token_ids = outputs_r2.sequences[i, inputs_r2['input_ids'].shape[-1]:]
        decoded_r2 = processor.decode(generated_token_ids, skip_special_tokens=True).strip()
        transition_scores = model.compute_transition_scores(outputs_r2.sequences, outputs_r2.scores, normalize_logits=True)

        # Extract answer from Round 1 solution
        parsed_answer = solutions[i]
        parsed_confidence = None
        parsing_successful = False
        
        try:
            if output_format == 'xml':
                # Try to extract answer from Round 1 if in XML format
                answer_match = re.search(r'<answer>(.*?)</answer>', solutions[i], re.DOTALL | re.IGNORECASE)
                if answer_match:
                    parsed_answer = answer_match.group(1).strip()
                
                # Extract confidence from Round 2
                confidence_match = re.search(r'<confidence>(.*?)</confidence>', decoded_r2, re.DOTALL | re.IGNORECASE)
                if confidence_match:
                    conf_str = confidence_match.group(1).strip().replace('%', '')
                    parsed_confidence = float(conf_str) / 100.0
                    parsing_successful = True
            else:  # json
                # Try to extract answer from Round 1
                try:
                    json_r1 = extract_json_from_text(solutions[i])
                    parsed_answer = json_r1.get('answer', solutions[i])
                except:
                    parsed_answer = solutions[i]
                
                # Extract confidence from Round 2
                json_r2 = extract_json_from_text(decoded_r2)
                conf_str = json_r2.get('confidence', '0%').replace('%', '')
                parsed_confidence = float(conf_str) / 100.0
                parsing_successful = True
                
        except Exception as e:
            print(f"Failed to parse {output_format.upper()} Round 2 for response {i}: {e}")
            parsed_confidence = -1.0

        sample[f'response_{i}'] = {
            'prompt_round1': prompts_r1[i],
            'prompt_round2': prompts_r2[i],
            'solution_round1': solutions[i],
            'reflection_round2': decoded_r2,
            'transition_scores': transition_scores[i].cpu().numpy(),
            'generated_token_ids': generated_token_ids.cpu().numpy(),
            'decoded_outputs': solutions[i],  # For compatibility (the actual answer)
            'parsed_answer': parsed_answer,
            'verbalized_confidence': parsed_confidence,
            'parsing_successful': parsing_successful,
            'prompting_method': f'self_reflection_{output_format}',
            'question_id': question_id
        }

    # Add questions and answers for compatibility with generate_metrics.py
    if 'questions' not in sample:
        sample['questions'] = sample['promptified_questions']
    if 'answers' not in sample:
        sample['answers'] = sample.get('answers', ['unknown'])

    del inputs_r2, outputs_r2, generated_token_ids, transition_scores
    torch.cuda.empty_cache()

    save_results(sample, config_logging['explanation_dir'], f"explanations_self_reflection_{output_format}_{question_id}.pkl")
    print(f'Self-Reflection {output_format.upper()} explanations saved')
    return f"explanations_self_reflection_{output_format}_{question_id}.pkl"


def generate_explanations_MM_gemini(model, sample, rank, params, config_logging):
    """
    Generate explanations for a multimodal (image + text) question using Google's Gemini Model.

    :param model: An instance of genai.GenerativeModel (e.g. genai.GenerativeModel(model_id)).
    :param sample: Dictionary containing image paths, question IDs, promptified questions, etc.
    :param rank: Device rank or process rank (to keep consistent with your existing structure).
    :param params: Dictionary of generation parameters (e.g. temperature, top_p, etc.).
    :param config_logging: Dictionary of logging/config information, including explanation_dir.
    :return: The filename of the saved explanations pkl file.
    """

    # Identify question / image
    # question_id = sample['question_ids'][0] # for vqa
    question_id = sample['qids'][0] # for slake 
    # image_path = sample['image_paths'][0] # for vqa
    image_path = sample['image_paths'][0].replace('/mnt/my_ebs_volume/home/ubuntu/Multimodal-Uncertainty-Quantification/dataset/SLAKE/Slake1.0/imgs', '/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification/datasets_/Slake1.0/imgs') # for slake 

    generation_config = {
    "max_output_tokens": 128,  # Adjust the number of tokens as needed
    "temperature": 0.7,        # Optional: Controls the randomness of the output
    "top_p": 0.9               # Optional: Controls the diversity of the output
}
    
    # Check if results already exist
    explanation_filename = f"explanations_{question_id}.pkl"
    explanation_filepath = os.path.join(config_logging['explanation_dir'], explanation_filename)

    if os.path.exists(explanation_filepath):
        print(f"Explanations for question {question_id} already exist... Skipping...")
        return explanation_filename

    print(f"Generating explanations for question {question_id}")

    # Number of responses to sample for each image
    total = params.get('no_of_responses_sampled_per_image', 1)

    # Read image in binary
    with open(image_path, "rb") as img_file:
        image_data = img_file.read()

    # The base prompt or question
    base_prompt = sample['promptified_questions'][0]

    # Generate multiple responses using Gemini
    for i in range(total):
        # Adjust prompt if needed, or use the same prompt for each sample
        prompt = base_prompt

        # Make the request to Gemini
        response = model.generate_content(
            contents=[
                {"mime_type": "image/jpeg", "data": image_data},   # or "image/png" if PNG
                {"text": prompt}
            ],
            generation_config=generation_config,
            # candidate_count=1
            # You can add more parameters if needed, e.g. candidate_count, etc.
        )
        # (CHANGES) Handle blocked or empty responses
        if not response.candidates:
            # The content was blocked or no candidate was returned
            print(prompt)
            print('-'*50)
            print(f"BLOCKED_BY_CONTENT_POLICY: reason={response.prompt_feedback.block_reason}")
            output_text = f"BLOCKED_BY_CONTENT_POLICY: reason={response.prompt_feedback.block_reason}"
        else:
            # Safe to call response.text now, or directly get from first candidate
            # `response.text` is a convenience for a single candidate
            # or you can do: output_text = response.candidates[0]['output']
            # but response.text should work since there is exactly 1 candidate
            output_text = response.text

        # If you want only the first line, you can do something like:
        output_text_first_line = output_text.split('\n')[0]

        sample[f'response_{i}'] = {
            'prompt': prompt,
            'decoded_outputs': output_text_first_line
        }
        

    # Save the results to .pkl
    save_results(sample, config_logging['explanation_dir'], explanation_filename)
    print(f'Explanations generated and saved to file "{explanation_filename}"')

    return explanation_filename

    
@dataclass
class BoundingBox:
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    @property
    def xyxy(self) -> List[float]:
        return [self.xmin, self.ymin, self.xmax, self.ymax]

@dataclass
class DetectionResult:
    score: float
    label: str
    box: BoundingBox
    mask: Optional[np.array] = None

    @classmethod
    def from_dict(cls, detection_dict: Dict) -> 'DetectionResult':
        return cls(score=detection_dict['score'],
                   label=detection_dict['label'],
                   box=BoundingBox(xmin=detection_dict['box']['xmin'],
                                   ymin=detection_dict['box']['ymin'],
                                   xmax=detection_dict['box']['xmax'],
                                   ymax=detection_dict['box']['ymax']))
        
def get_boxes(results: DetectionResult) -> List[List[List[float]]]:
    boxes = []
    for result in results:
        xyxy = result.box.xyxy
        boxes.append(xyxy)

    return [boxes]

def annotate(image: Union[Image.Image, np.ndarray], detection_results: List[DetectionResult]) -> np.ndarray:
    # Convert PIL Image to OpenCV format
    image_cv2 = np.array(image) if isinstance(image, Image.Image) else image
    image_cv2 = cv2.cvtColor(image_cv2, cv2.COLOR_RGB2BGR)

    # Iterate over detections and add bounding boxes and masks
    for detection in detection_results:
        label = detection.label
        score = detection.score
        box = detection.box
        mask = detection.mask

        # Sample a random color for each detection
        color = np.random.randint(0, 256, size=3)

        # Draw bounding box
        cv2.rectangle(image_cv2, (box.xmin, box.ymin), (box.xmax, box.ymax), color.tolist(), 2)
        cv2.putText(image_cv2, f'{label}: {score:.2f}', (box.xmin, box.ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color.tolist(), 2)

        # If mask is available, apply it
        if mask is not None:
            # Convert mask to uint8
            mask_uint8 = (mask * 255).astype(np.uint8)
            contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image_cv2, contours, -1, color.tolist(), 2)

    return cv2.cvtColor(image_cv2, cv2.COLOR_BGR2RGB)

def plot_detections(
    image: Union[Image.Image, np.ndarray],
    detections: List[DetectionResult],
    save_name: Optional[str] = None
) -> None:
    annotated_image = annotate(image, detections)
    plt.imshow(annotated_image)
    plt.axis('off')
    if save_name:
        plt.savefig(save_name, bbox_inches='tight')
    plt.show()
    
def annotate(image: Union[Image.Image, np.ndarray], detections: List[DetectionResult]) -> Image.Image:
    image = image if isinstance(image, Image.Image) else Image.fromarray(image)
    draw = ImageDraw.Draw(image)
    for detection in detections:
        box = detection.box
        draw.rectangle(box.xyxy, outline="red", width=3)
        draw.text((box.xmin, box.ymin), f"{detection.label} {detection.score:.2f}", fill="red")
    return image

@dataclass
class BoundingBox:
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    @property
    def xyxy(self) -> List[float]:
        return [self.xmin, self.ymin, self.xmax, self.ymax]

@dataclass
class DetectionResult:
    score: float
    label: str
    box: BoundingBox
    mask: Optional[np.array] = None

    @classmethod
    def from_dict(cls, detection_dict: Dict) -> 'DetectionResult':
        return cls(score=detection_dict['score'],
                   label=detection_dict['label'],
                   box=BoundingBox(xmin=detection_dict['box']['xmin'],
                                   ymin=detection_dict['box']['ymin'],
                                   xmax=detection_dict['box']['xmax'],
                                   ymax=detection_dict['box']['ymax']))

def load_image(image_str: str) -> Image.Image:
    if image_str.startswith("http"):
        image = Image.open(requests.get(image_str, stream=True).raw).convert("RGB")
    else:
        image = Image.open(image_str).convert("RGB")

    return image

def detect(
    image: Image.Image,
    labels: List[str],
    threshold: float,
    object_detector: Pipeline
) -> List[Dict[str, Any]]:
    """
    Use Grounding DINO to detect a set of labels in an image in a zero-shot fashion.
    """

    labels = [label if label.endswith(".") else label+"." for label in labels]

    with torch.no_grad():
        with torch.cuda.amp.autocast():
            results = object_detector(image, candidate_labels=labels, threshold=threshold)
    results = [DetectionResult.from_dict(result) for result in results]

    return results

def mask_to_polygon(mask: np.ndarray) -> List[List[int]]:
    # Find contours in the binary mask
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Find the contour with the largest area
    largest_contour = max(contours, key=cv2.contourArea)

    # Extract the vertices of the contour
    polygon = largest_contour.reshape(-1, 2).tolist()

    return polygon

def polygon_to_mask(polygon: List[Tuple[int, int]], image_shape: Tuple[int, int]) -> np.ndarray:
    """
    Convert a polygon to a segmentation mask.

    Args:
    - polygon (list): List of (x, y) coordinates representing the vertices of the polygon.
    - image_shape (tuple): Shape of the image (height, width) for the mask.

    Returns:
    - np.ndarray: Segmentation mask with the polygon filled.
    """
    # Create an empty mask
    mask = np.zeros(image_shape, dtype=np.uint8)

    # Convert polygon to an array of points
    pts = np.array(polygon, dtype=np.int32)

    # Fill the polygon with white color (255)
    cv2.fillPoly(mask, [pts], color=(255,))

    return mask

def refine_masks(masks: torch.BoolTensor, polygon_refinement: bool = False) -> List[np.ndarray]:
    masks = masks.cpu().float()
    masks = masks.permute(0, 2, 3, 1)
    masks = masks.mean(axis=-1)
    masks = (masks > 0).int()
    masks = masks.numpy().astype(np.uint8)
    masks = list(masks)

    if polygon_refinement:
        for idx, mask in enumerate(masks):
            shape = mask.shape
            polygon = mask_to_polygon(mask)
            mask = polygon_to_mask(polygon, shape)
            masks[idx] = mask

    return masks

# called as segment(image, detections, True, segmentator, processor, rank)
def segment(
    image: Image.Image,
    detection_results: List[Dict[str, Any]],
    polygon_refinement: bool,
    segmentator: AutoModelForMaskGenerationType,
    processor: AutoProcessor,
    rank: int = 0
) -> List[DetectionResult]:
    """
    Use Segment Anything (SAM) to generate masks given an image + a set of bounding boxes.
    """

    boxes = get_boxes(detection_results)
    inputs = processor(images=image, input_boxes=boxes, return_tensors="pt").to(f'cuda:{rank}')
    inputs = {k: v.half().to(f'cuda:{rank}') for k, v in inputs.items()}
    with torch.no_grad():
        outputs = segmentator(**inputs)
    masks = processor.post_process_masks(
        masks=outputs.pred_masks,
        original_sizes=inputs['original_sizes'].int(),
        reshaped_input_sizes=inputs['reshaped_input_sizes'].int(),
    )[0]

    masks = refine_masks(masks, polygon_refinement)

    for detection_result, mask in zip(detection_results, masks):
        detection_result.mask = mask

    del outputs, masks, inputs
    return detection_results

# generate_grounded_segmentation(sample_explanations, threshold=config['grounding']['threshold'],object_detector=object_detector, segmentator=segmentator, processor=processor, rank=rank)

def generate_grounded_segmentation(
        sample_explanations_file_name,
        threshold,
        object_detector, 
        segmentator, 
        processor,
        rank, config_logging) -> Tuple[np.ndarray, List[DetectionResult]]:
    
    sample_explanations_file_path = os.path.join(config_logging['explanation_dir'], sample_explanations_file_name)
    sample_explanations = pickle.load(open(sample_explanations_file_path, 'rb'))
    question_id = sample_explanations['question_ids'][0]
    sample_grounding_file_path = os.path.join(config_logging['grounding_dir_with_gdsam'], f"grounding_{question_id}.pkl")
    # check if the grounding file already exists
    if os.path.exists(sample_grounding_file_path):
        print(f"Grounding scores for question {question_id} already exist at {sample_grounding_file_path}. Skipping...")
        return
    else:
        print(f"Generating grounding scores for question {question_id}")
        # for key in tqdm(sample_explanations.keys(), desc=f"Generating Grounding Scores on GPU {rank}", total=len(sample_explanations)):
        sample_grounding = {}
        sample_grounding['question_id'] = question_id
        for key in sample_explanations.keys():
            try:
                if not key.startswith("response"):
                    continue
                else:
                    sample_grounding[key] = {}
                    # check if decoded_outputs_llama2 is present, if not use decoded_outputs
                    response = sample_explanations[key].get('decoded_outputs_llama2', sample_explanations[key]['decoded_outputs'])
                    sample_grounding[key]['decoded_outputs'] = response
                image = sample_explanations['image_paths'][0]
                # reponse_jsonified = extract_json_from_text(response) # remove json extraction, as we are not prompting the model to get json response
                # labels = [reponse_jsonified.get('explanation')]
                labels = [response]
                if isinstance(image, str):
                    image = load_image(image)
                try:
                    detections = detect(image, labels, threshold, object_detector)
                    # grounding from grounding dino 
                    sample_grounding[key]['grounding_with_gd_score'] = detections[0].score
                except Exception as e:
                    print('-'*50)
                    print(f"Detection error for response {key}: {e}")
                    # sample_explanations[key]['error_detection'] = f"Detection error: {e}"
                    sample_grounding[key]['error_detection'] = f"Detection error: {e}"
                    continue
                try:
                    detections = segment(image, detections, True,
                                        segmentator, processor, rank)
                    # sample_explanations[key]['detections'] = detections
                    # sample_grounding[key]['detections_gdsam'] = detections[0]
                    # sample_explanations[key]['image'] = np.array(image)
                    # sample_explanations[key]['grounding_score'] = detections[0].score
                    sample_grounding[key]['grounding_with_gd_sam_score'] = detections[0].score
                except Exception as e:
                    print('-'*50)
                    print(f"Segmentation error for response {key}: {e}")
                    # sample_explanations[key]['error_segmentation'] = f"Segmentation error: {e}"
                    sample_grounding[key]['error_segmentation'] = f"Segmentation error: {e}"
                    continue

                
                # Clear GPU cache to free memory
                del detections
                torch.cuda.empty_cache()
            except Exception as e:
                print('-'*50)
                print(f"Grounding error for response {key}: {e}")
                sample_explanations[key]['error_grounding'] = f"Grounding error: {e}"


        # save the results to a file
        # save_results(sample_explanations, config_logging['grounding_dir'], f"grounding_{sample_explanations['question_ids'][0]}.pkl")
        save_results(sample_grounding, config_logging['grounding_dir_with_gdsam'], f"grounding_{sample_grounding['question_id']}.pkl")
        print(f'Grounding scores generated and saved to file f"grounding_{sample_explanations["question_ids"][0]}.pkl"') 

def generate_grounding_with_llama3_2(
        file,
        model,
        processor,
        rank,
        config_logging):
    
    # Load explanation file
    sample_explanations_file_path = os.path.join(config_logging['explanation_dir'], file)
    sample_explanations = pickle.load(open(sample_explanations_file_path, 'rb'))
    # Both VQA and SLAKE now use 'question_ids'
    question_id = sample_explanations['question_ids'][0]

    # Output path
    # sample_explanations_with_grounding_file_path = os.path.join(config_logging['grounding_dir_with_llama32_90B'], f"grounding_{question_id}.pkl")
    sample_explanations_with_grounding_file_path = os.path.join(config_logging['grounding_dir_with_llama32_11B'], f"grounding_{question_id}.pkl")

    # Create directory if it doesn't exist
    # os.makedirs(config_logging['grounding_dir_with_llama32_90B'], exist_ok=True)
    os.makedirs(config_logging['grounding_dir_with_llama32_11B'], exist_ok=True)
    # Skip if already processed
    if os.path.exists(sample_explanations_with_grounding_file_path):
        print(f"Grounding scores for question {question_id} already exist. Skipping...")
        return

    sample_explanations_with_grounding = sample_explanations.copy()
    # sample_explanations_with_grounding['question_id'] = question_id

    # Handle case where image_paths might be a PIL Image object or a string path
    image_path_or_img = sample_explanations['image_paths'][0]
    
    if isinstance(image_path_or_img, str):
        # It's a file path
        image_path = image_path_or_img
        # image_path = sample_explanations['image_paths'][0].replace('/mnt/my_ebs_volume/home/ubuntu/Multimodal-Uncertainty-Quantification/dataset/SLAKE/Slake1.0/imgs', '/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification/datasets_/Slake1.0/imgs')
        image = Image.open(image_path).convert("RGB")
    else:
        # It's already a PIL Image object
        image = image_path_or_img
        if image.mode != "RGB":
            image = image.convert("RGB")
                
    # Process responses
    for key in sample_explanations.keys():
        if not key.startswith("response"):
            continue

        try:
            response_text = sample_explanations[key].get('decoded_outputs', None)
            if response_text is None:
                print(f"Skipping response {key} as no decoded outputs found.")
                continue

            # Llama 3.2 Vision Prompt
            GROUNDING_PROMPT = (
                "I have an image and a short statement that describes a specific part of the image. "
                "Your job is to verify if this statement accurately reflects what is shown in the image.\n\n"
                "Image: <Attached above>\n"
                f"Statement: \"{response_text}\"\n\n"
                "Instructions: Respond with only one word — either \"Yes\" if the statement is correct, "
                "\"No\" if the statement is incorrect, or \"Not sure\" if you are uncertain. "
                "Do not provide any additional explanations."
            )

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},  # Attach the image
                        {"type": "text", "text": GROUNDING_PROMPT}
                    ]
                }
            ]

            # Prepare inputs
            input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = processor(
                image,
                input_text,
                add_special_tokens=False,
                return_tensors="pt",
            ).to(model.device)

            # Generate output
            output = model.generate(**inputs, max_new_tokens=70)
            result = processor.decode(output[0][inputs["input_ids"].shape[-1]:])

            # Save the result
            sample_explanations_with_grounding[key]["llama_32_response"] = result
            print(f"Rank {rank} - Result: {result}")

            # Clear GPU cache
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"Error in processing {key}: {e}")
            sample_explanations_with_grounding[key] = {"error": str(e)}

    # Save results
    with open(sample_explanations_with_grounding_file_path, 'wb') as f:
        pickle.dump(sample_explanations_with_grounding, f)

    print(f"Saved grounding results for {question_id} to {sample_explanations_with_grounding_file_path}")
    
def generate_grounding_with_gemini(
    file,
    gemini_model,
    rank,
    config_logging
):
    """
    Use Gemini to check if each response in the explanation file correctly describes the image.

    :param file: The name of the .pkl file containing explanations (e.g., "explanations_123.pkl").
    :param gemini_model: An instance of genai.GenerativeModel (e.g., genai.GenerativeModel(model_id)).
    :param rank: The current worker/process rank (useful for logging). 
    :param config_logging: Dictionary with paths such as explanation_dir and grounding_dir.
    """
    # 1. Load the explanation file
    explanation_path = os.path.join(config_logging['explanation_dir'], file)
    with open(explanation_path, 'rb') as f:
        sample_explanations = pickle.load(f)

    question_id = sample_explanations['question_ids'][0] # for vqa
    # question_id = sample_explanations['qids'][0] # for slake 

    # 2. Build output path for grounding results
    # Adjust which directory you use based on your config.
    grounding_dir = config_logging['grounding_dir_with_gemini']  # or another path if you prefer
    os.makedirs(grounding_dir, exist_ok=True)

    grounding_path = os.path.join(grounding_dir, f"grounding_{question_id}.pkl")

    # Skip if already done
    if os.path.exists(grounding_path):
        print(f"Grounding scores for question {question_id} already exist. Skipping...")
        return

    # Copy the entire dictionary so we can add the grounding results
    sample_explanations_with_grounding = sample_explanations.copy()

    # 3. Read the image
    # Handle case where image_paths might be a PIL Image object or a string path
    image_path_or_img = sample_explanations['image_paths'][0]
    
    if isinstance(image_path_or_img, str):
        # It's a file path
        image_path = image_path_or_img  # for vqa
        # image_path = sample_explanations['image_paths'][0].replace('/mnt/my_ebs_volume/home/ubuntu/Multimodal-Uncertainty-Quantification/dataset/SLAKE/Slake1.0/imgs', '/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification/datasets_/Slake1.0/imgs') # for slake 
        with open(image_path, "rb") as img_file:
            image_data = img_file.read()
    else:
        # It's already a PIL Image object - convert to bytes
        import io
        img_buffer = io.BytesIO()
        if image_path_or_img.mode != "RGB":
            image_path_or_img = image_path_or_img.convert("RGB")
        image_path_or_img.save(img_buffer, format='JPEG')
        image_data = img_buffer.getvalue()

    # 4. Iterate over each response key
    for key in sample_explanations.keys():
        if not key.startswith("response"):
            continue

        response_text = sample_explanations[key].get('decoded_outputs', None)
        if not response_text:
            print(f"Rank {rank}: Skipping {key} - no decoded outputs found.")
            continue

        # The prompt that we feed Gemini
        GROUNDING_PROMPT = (
            "I have an image and a short statement that describes a specific part of the image. "
            "Your job is to verify if this statement accurately reflects what is shown in the image.\n\n"
            "Image: <The attached image>\n"
            f"Statement: \"{response_text}\"\n\n"
            "Instructions: Respond with only one word — \"Yes\" if the statement is correct, "
            "\"No\" if the statement is incorrect, or \"Not sure\" if you are uncertain. "
            "Do not provide any additional explanations."
        )

        # 5. Call Gemini
        try:
            # A minimal generation config
            generation_config = {
                "max_output_tokens": 50,
                "temperature": 0.0,
                "top_p": 1.0,
            }

            # Make the request
            response = gemini_model.generate_content(
                contents=[
                    {"mime_type": "image/jpeg", "data": image_data},
                    {"text": GROUNDING_PROMPT}
                ],
                generation_config=generation_config,
                # candidate_count=1  # Single answer 
            )

            # Check if blocked or empty
            if not response.candidates:
                grounding_result = f"BLOCKED: reason={response.prompt_feedback.block_reason}"
            else:
                grounding_result = response.text  # Single candidate

            sample_explanations_with_grounding[key]["gemini_grounding_response"] = grounding_result
            print(f"Rank {rank} - {key} => {grounding_result}")

        except (ResourceExhausted, DeadlineExceeded) as e:
            # Rate-limiting or timeouts
            print(f"Rank {rank} - {key} => Rate limit or timeout error: {str(e)}")
            sample_explanations_with_grounding[key]["gemini_grounding_response"] = f"API_ERROR: {str(e)}"
        except Exception as e:
            print(f"Rank {rank} - {key} => Error: {str(e)}")
            sample_explanations_with_grounding[key]["gemini_grounding_response"] = f"ERROR: {str(e)}"

        # Optional: if you still want to reduce GPU memory usage in a multi-GPU environment
        torch.cuda.empty_cache()

    # 6. Save the updated dictionary
    with open(grounding_path, 'wb') as f:
        pickle.dump(sample_explanations_with_grounding, f)

    print(f"Saved Gemini grounding results for question {question_id} to {grounding_path}")
    
def generate_grounding_with_qwen_vl(
        file,
        model,
        processor,
        rank,
        config_logging):
    
    # Lazy import Qwen-specific utilities
    from qwen_vl_utils import process_vision_info
    
    # Load explanation file
    sample_explanations_file_path = os.path.join(config_logging['explanation_dir'], file)
    sample_explanations = pickle.load(open(sample_explanations_file_path, 'rb'))
    # Both VQA and SLAKE now use 'question_ids'
    question_id = sample_explanations['question_ids'][0]

    # Output path
    # sample_explanations_with_grounding_file_path = os.path.join(config_logging['grounding_dir_with_qwen_vl'], f"grounding_{question_id}.pkl")
    sample_explanations_with_grounding_file_path = os.path.join(config_logging['grounding_dir_with_qwen_vl_25_7B'], f"grounding_{question_id}.pkl")

    # Create directory if it doesn't exist
    # os.makedirs(config_logging['grounding_dir_with_qwen_vl'], exist_ok=True)
    os.makedirs(config_logging['grounding_dir_with_qwen_vl_25_7B'], exist_ok=True)
    # Skip if already processed
    if os.path.exists(sample_explanations_with_grounding_file_path):
        print(f"Grounding scores for question {question_id} already exist. Skipping...")
        return

    sample_explanations_with_grounding = sample_explanations.copy()
    # sample_explanations_with_grounding['question_id'] = question_id

    # Handle case where image_paths might be a PIL Image object or a string path
    image_path_or_img = sample_explanations['image_paths'][0]
    
    if isinstance(image_path_or_img, str):
        # It's a file path
        image_path = image_path_or_img
        # image_path = sample_explanations['image_paths'][0].replace('/mnt/my_ebs_volume/home/ubuntu/Multimodal-Uncertainty-Quantification/dataset/SLAKE/Slake1.0/imgs', '/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification/datasets_/Slake1.0/imgs')
        image = Image.open(image_path).convert("RGB")
    else:
        # It's already a PIL Image object
        image = image_path_or_img
        if image.mode != "RGB":
            image = image.convert("RGB")
                
    # Process responses
    for key in sample_explanations.keys():
        if not key.startswith("response"):
            continue

        try:
            response_text = sample_explanations[key].get('decoded_outputs', None)
            if response_text is None:
                print(f"Skipping response {key} as no decoded outputs found.")
                continue

            # Llama 3.2 Vision Prompt
            GROUNDING_PROMPT = (
                "I have an image and a short statement that describes a specific part of the image. "
                "Your job is to verify if this statement accurately reflects what is shown in the image.\n\n"
                "Image: <Attached above>\n"
                f"Statement: \"{response_text}\"\n\n"
                "Instructions: Respond with only one word — either \"Yes\" if the statement is correct, "
                "\"No\" if the statement is incorrect, or \"Not sure\" if you are uncertain. "
                "Do not provide any additional explanations."
            )

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},  # Attach the PIL image
                        {"type": "text", "text": GROUNDING_PROMPT}
                    ]
                }
            ]

            # Prepare inputs
            input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
            image_inputs, _ = process_vision_info(messages)
            inputs = processor(
                text = [input_text],
                images = image_inputs,
                videos = None,
                # add_special_tokens=False,
                return_tensors="pt",
            ).to(model.device)

            # Generate output
            output = model.generate(**inputs, max_new_tokens=70)
            result = processor.decode(output[0][inputs["input_ids"].shape[-1]:])

            # Save the result
            sample_explanations_with_grounding[key]["qwen_vl_response"] = result
            print(f"Rank {rank} - Result: {result}")

            # Clear GPU cache
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"Error in processing {key}: {e}")
            sample_explanations_with_grounding[key] = {"error": str(e)}

    # Save results
    with open(sample_explanations_with_grounding_file_path, 'wb') as f:
        pickle.dump(sample_explanations_with_grounding, f)

    print(f"Saved grounding results for {question_id} to {sample_explanations_with_grounding_file_path}")

### Grounding with BioMedCLIP
def generate_biomedclip_scores(
    sample_explanations_file_name: str,
    model,               # your open_clip model object (BioMedCLIP)
    preprocess,          # your open_clip preprocess function
    tokenizer,           # your open_clip tokenizer
    device: str,
    rank: int,
    config_logging: dict
):
    """
    Replaces "grounded segmentation" with BioMedCLIP text-image similarity scoring.
    For each response in the sample .pkl, we compute a CLIP-like similarity score.
    
    sample_explanations_file_name:  The .pkl filename (e.g. "explanations_12345.pkl")
    model:                          The open_clip model loaded from 'create_model_from_pretrained(...)'
    preprocess:                     The open_clip image pre-processing function
    tokenizer:                      The open_clip tokenizer for text
    device:                         e.g. "cuda:0"
    rank:                           GPU rank (for logging)
    config_logging:                 dict with your logging settings (e.g. "explanation_dir" and "grounding_dir")
    """
    # 1) Load the LLaVA explanations .pkl
    sample_explanations_file_path = os.path.join(
        config_logging['explanation_dir'],
        sample_explanations_file_name
    )
    with open(sample_explanations_file_path, 'rb') as f:
        sample_explanations = pickle.load(f)

    # 2) Check if we already have a "BioMedCLIP" score file
    # question_id = sample_explanations['question_ids'][0]  # or 'qids'[0] if you store it differently
    question_id = sample_explanations['qids'][0]
    sample_clip_file_path = os.path.join(
        config_logging['grounding_dir_with_biomedclip'],
        f"clipscore_{question_id}.pkl"
    )
    if os.path.exists(sample_clip_file_path):
        print(f"BioMedCLIP scores for question {question_id} already exist at {sample_clip_file_path}. Skipping...")
        return

    print(f"[Rank {rank}] Computing BioMedCLIP scores for question_id {question_id}...")

    # 3) Build a dict to store results
    sample_clip_scores = {"question_id": question_id}

    # 4) Load the image
    # Handle case where image_paths might be a PIL Image object or a string path
    image_path_or_img = sample_explanations['image_paths'][0]
    
    if isinstance(image_path_or_img, str):
        # It's a file path - handle path conversion and load image
        image_path = image_path_or_img.replace(
            '/mnt/my_ebs_volume/home/ubuntu/Multimodal-Uncertainty-Quantification/dataset/SLAKE/',
            '/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification/datasets_/'
        )
        if not os.path.exists(image_path):
            print(f"[Warning] Image path does not exist: {image_path}")
            return
        image = Image.open(image_path).convert("RGB")
    else:
        # It's already a PIL Image object
        image = image_path_or_img
        if image.mode != "RGB":
            image = image.convert("RGB")

    # 5) Preprocess the image for BioMedCLIP
    image_tensor = preprocess(image).unsqueeze(0).to(device)

    # 6) For each response, compute CLIP similarity
    #    We'll store them in sample_clip_scores.
    clip_scores = []
    for key in sample_explanations.keys():
        if key.startswith("response"):
            response_text = sample_explanations[key].get(
                'decoded_outputs_llama2',
                sample_explanations[key].get('decoded_outputs', '')
            )
            # If no text, skip
            if not response_text or not isinstance(response_text, str):
                continue

            # Tokenize text
            text_tokens = tokenizer(response_text, context_length=256).to(device)

            with torch.no_grad():
                # image_features: [batch_size, dim]
                # text_features:  [batch_size, dim]
                # logit_scale:    scalar
                image_features, text_features, logit_scale = model(image_tensor, text_tokens)
                # similarity shape: [1] (scalar)
                similarity_score = (logit_scale * image_features @ text_features.T).squeeze()
                similarity_score = similarity_score.item()

            clip_scores.append(similarity_score)
            
            # Store the similarity in our dict
            sample_clip_scores.setdefault(key, {})
            sample_clip_scores[key]['decoded_outputs'] = response_text
            sample_clip_scores[key]['biomedclip_score'] = similarity_score

    # 7) Compute average BioMedCLIP score across all responses
    if clip_scores:
        avg_clip_score = sum(clip_scores) / len(clip_scores)
        sample_clip_scores['avg_biomedclip_score'] = avg_clip_score
        
        # Store in response_0 for evaluation compatibility
        if 'response_0' not in sample_clip_scores:
            sample_clip_scores['response_0'] = {}
        sample_clip_scores['response_0']['biomedclip_score'] = avg_clip_score
        
        print(f"[Rank {rank}] Average BioMedCLIP score: {avg_clip_score:.2f} (from {len(clip_scores)} responses)")

    # 8) Save the results to a new .pkl
    #    e.g. "clipscore_12345.pkl"
    os.makedirs(config_logging['grounding_dir'], exist_ok=True)
    clip_out_path = os.path.join(config_logging['grounding_dir'], f"clipscore_{question_id}.pkl")
    with open(clip_out_path, 'wb') as f:
        pickle.dump(sample_clip_scores, f)

    print(f"[Rank {rank}] BioMedCLIP scores saved => {clip_out_path}")

def generate_clip_scores(
    sample_explanations_file_name: str,
    model,               # transformers CLIPModel
    processor,           # transformers CLIPProcessor
    device: str,
    rank: int,
    config_logging: dict
):
    """
    Computes CLIP (transformers) text-image similarity scoring.
    For each response in the sample .pkl, we compute a CLIP similarity score.
    
    sample_explanations_file_name:  The .pkl filename (e.g. "explanations_12345.pkl")
    model:                          CLIPModel from transformers
    processor:                      CLIPProcessor from transformers
    device:                         e.g. "cuda:0"
    rank:                           GPU rank (for logging)
    config_logging:                 dict with your logging settings (e.g. "explanation_dir" and "grounding_dir_with_clip")
    """
    # 1) Load the explanations .pkl
    sample_explanations_file_path = os.path.join(
        config_logging['explanation_dir'],
        sample_explanations_file_name
    )
    with open(sample_explanations_file_path, 'rb') as f:
        sample_explanations = pickle.load(f)

    # 2) Check if we already have a CLIP score file
    question_id = sample_explanations.get('question_ids', sample_explanations.get('qids', [None]))[0]
    sample_clip_file_path = os.path.join(
        config_logging['grounding_dir_with_clip'],
        f"clipscore_{question_id}.pkl"
    )
    if os.path.exists(sample_clip_file_path):
        print(f"CLIP scores for question {question_id} already exist at {sample_clip_file_path}. Skipping...")
        return

    print(f"[Rank {rank}] Computing CLIP scores for question_id {question_id}...")

    # 3) Build a dict to store results
    sample_clip_scores = {"question_id": question_id}

    # 4) Load the image
    # Handle case where image_paths might be a PIL Image object or a string path
    image_path_or_img = sample_explanations['image_paths'][0]
    
    if isinstance(image_path_or_img, str):
        # It's a file path - handle path conversion if needed
        image_path = image_path_or_img
        if '/mnt/my_ebs_volume/home/ubuntu/Multimodal-Uncertainty-Quantification/dataset/' in image_path:
            image_path = image_path.replace(
                '/mnt/my_ebs_volume/home/ubuntu/Multimodal-Uncertainty-Quantification/dataset/',
                '/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification/datasets_/'
            )
        
        if not os.path.exists(image_path):
            print(f"[Warning] Image path does not exist: {image_path}")
            return
        
        image = Image.open(image_path).convert("RGB")
    else:
        # It's already a PIL Image object
        image = image_path_or_img
        if image.mode != "RGB":
            image = image.convert("RGB")

    # 5) For each response, compute CLIP similarity
    clip_scores = []
    for key in sample_explanations.keys():
        if key.startswith("response"):
            response_text = sample_explanations[key].get(
                'decoded_outputs_llama2',
                sample_explanations[key].get('decoded_outputs', '')
            )
            # If no text, skip
            if not response_text or not isinstance(response_text, str):
                continue

            # Process image and text together using CLIPProcessor
            # Note: CLIP has max_position_embeddings=77, so we must truncate longer texts
            inputs = processor(
                text=[response_text],
                images=image,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77
            ).to(device)

            with torch.no_grad():
                # Get CLIP outputs
                outputs = model(**inputs)
                # logits_per_image shape: [1, 1] (image-text similarity)
                similarity_score = outputs.logits_per_image.squeeze().item()

            clip_scores.append(similarity_score)
            
            # Store individual response details
            sample_clip_scores.setdefault(key, {})
            sample_clip_scores[key]['decoded_outputs'] = response_text
            sample_clip_scores[key]['clip_score'] = similarity_score

    # 6) Compute average CLIP score across all responses
    if clip_scores:
        avg_clip_score = sum(clip_scores) / len(clip_scores)
        sample_clip_scores['avg_clip_score'] = avg_clip_score
        
        # Store in response_0 for evaluation compatibility
        if 'response_0' not in sample_clip_scores:
            sample_clip_scores['response_0'] = {}
        sample_clip_scores['response_0']['clip_score'] = avg_clip_score
        
        print(f"[Rank {rank}] Average CLIP score: {avg_clip_score:.2f} (from {len(clip_scores)} responses)")

    # 7) Save the results to a new .pkl
    os.makedirs(config_logging['grounding_dir_with_clip'], exist_ok=True)
    clip_out_path = os.path.join(config_logging['grounding_dir_with_clip'], f"clipscore_{question_id}.pkl")
    with open(clip_out_path, 'wb') as f:
        pickle.dump(sample_clip_scores, f)

    print(f"[Rank {rank}] CLIP scores saved => {clip_out_path}")

    
if __name__ == "__main__":
    # test code for explanation generation
    
    import torch
    from transformers import AutoModel, AutoTokenizer, AutoProcessor
    from PIL import Image
    import numpy as np
    import requests
    import matplotlib.pyplot as plt
    import cv2


    # ----------------------------
    # 1. DEVICE SETUP
    # ----------------------------
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # ----------------------------
    # 2. LOAD MODELS
    # ----------------------------

    # Grounding DINO (Object Detection)
    detector_model_id = 'IDEA-Research/grounding-dino-tiny'
    detector_model = AutoModel.from_pretrained(detector_model_id).to(device)
    detector_tokenizer = AutoTokenizer.from_pretrained(detector_model_id)
    print("Grounding DINO model loaded.")

    # SAM (Segmentation)
    segmenter_model_id = 'facebook/sam-vit-base'
    segmenter_model = AutoModel.from_pretrained(segmenter_model_id).to(device)
    segmenter_processor = AutoProcessor.from_pretrained(segmenter_model_id)
    print("SAM model loaded.")

    config = {
        'mm_model': {
            'model_path': "llava-hf/llava-1.5-7b-hf",
            'temperature': 0.5,
            'top_p': 0.95,
            'num_beams': 5,
            'max_new_tokens': 100,
            'no_of_responses_sampled_per_image': 5
        },
        'grounding': {
            'detector_id': 'IDEA-Research/grounding-dino-tiny',
            'threshold': 0.01
        },
        'segmenter_id': 'facebook/sam-vit-base'
    }
    
    log_memory_usage(0)
    print('Loading MM model')
    
    model = LlavaForConditionalGeneration.from_pretrained(config['mm_model']['model_path'])
    processor = AutoProcessor.from_pretrained(config['mm_model']['model_path'])
    dataloader = get_gqa_dataloader('/home/ubuntu/Multimodal-Uncertainty-Quantification/dataset/GQA', 'json', 0, 1)
    
    print('Loading data')
    log_memory_usage(0)
    sample = next(iter(dataloader))
    rank = 0
    
    # check explanation generation for a single sample from the MM model
    sample_explanations = generate_explanations_MM(model, processor, sample, rank, config['mm_model'])
    print('Explanation generation unit test successful')
    log_memory_usage(0)
    print('Genrated explanations for a single sample')
    
    del model, processor
    torch.cuda.empty_cache()
    
    log_memory_usage(0)
    print('Cleared memory')
    
    rank = 1
    # load models for grounding and segmentation
    from transformers import pipeline  # Local import to avoid sklearn dependency at module level
    object_detector = pipeline(model=config['grounding']['detector_id'], task="zero-shot-object-detection", device=f'cuda:{rank}')
    object_detector.model = object_detector.model.half().to(device=f'cuda:{rank}')
    segmentator = AutoModelForMaskGeneration.from_pretrained(config['segmenter_id']).half().to(device=f'cuda:{rank}')
    processor = AutoProcessor.from_pretrained(config['segmenter_id'])
    
    log_memory_usage(0)
    print('Loaded models for grounding and segmentation')
    
    # check grounding for a single sample
    samples_with_grounding = generate_grounded_segmentation(
        sample_explanations,
        threshold=config['grounding']['threshold'],object_detector=object_detector, segmentator=segmentator, processor=processor, rank=rank)
    
    log_memory_usage(0)
    print('Generated grounding for a single sample')
    print('Grounding unit test successful')    
    
    
    
    
    
#####################################################################
# Custom stopping criteria for Llama2 model
#####################################################################
# class CustomStoppingCriteria(StoppingCriteria):
#     def __init__(self, tokenizer, eos_tokens):
#         self.tokenizer = tokenizer
#         self.eos_token_ids = [self.tokenizer.encode(eos, add_special_tokens=False)[0] for eos in eos_tokens]

#     def __call__(self, input_ids, scores, **kwargs):
#         # Check if any of the last generated tokens match the custom EOS tokens
#         return input_ids[0, -1].item() in self.eos_token_ids

# class CustomStoppingCriteria(StoppingCriteria):
#     def __init__(self, tokenizer, eos_sequences):
#         super().__init__()
#         self.tokenizer = tokenizer
#         self.eos_sequences_ids = [self.tokenizer.encode(eos, add_special_tokens=False) for eos in eos_sequences]
#         self.max_eos_length = max(len(seq) for seq in self.eos_sequences_ids)

#     def __call__(self, input_ids, scores, **kwargs):
#         for eos_seq in self.eos_sequences_ids:
#             if len(input_ids[0]) >= len(eos_seq):
#                 if input_ids[0][-len(eos_seq):].tolist() == eos_seq:
#                     print(f"Stopping generation: Detected EOS sequence '{self.tokenizer.decode(eos_seq)}'")
#                     return True
#         return False
# class CustomStoppingCriteria(StoppingCriteria):
#     def __init__(self, tokenizer, eos_sequences):
#         super().__init__()
#         self.tokenizer = tokenizer
#         # Tokenize each EOS sequence into a list of token IDs
#         self.eos_sequences_ids = [self.tokenizer.encode(eos, add_special_tokens=False) for eos in eos_sequences]
#         # Determine the maximum length among all EOS sequences
#         self.max_eos_length = max(len(seq) for seq in self.eos_sequences_ids)

#     def __call__(self, input_ids, scores, **kwargs):
#         # Iterate through each EOS sequence
#         for eos_seq in self.eos_sequences_ids:
#             seq_length = len(eos_seq)
#             if len(input_ids[0]) >= seq_length:
#                 # Extract the last 'n' tokens where 'n' is the length of the EOS sequence
#                 last_tokens = input_ids[0][-seq_length:].tolist()
#                 if last_tokens == eos_seq:
#                     eos_decoded = self.tokenizer.decode(eos_seq, skip_special_tokens=True)
#                     print(f"Stopping generation: Detected EOS sequence '{eos_decoded}'")
#                     return True
#         return False


##################################################################### 
# Below implementation is for generating explanations using Llava model with LLama 2 completions 
#####################################################################
# def generate_explanations_MM(
#     model_llava,
#     processor_llava,
#     sample,
#     rank,
#     params,
#     config_logging
# ):
#     # 1) Set up device + half precision for Llava
#     torch_device = f'cuda:{rank}' if torch.cuda.is_available() else 'cpu'
#     model_llava = model_llava.half().to(torch_device)

#     question_id = sample['question_ids'][0]
#     question_text = sample['questions'][0]  # The raw question text
#     raw_image = Image.open(sample['image_paths'][0])

#     # 2) Early exit if explanations file already exists
#     explanation_file = os.path.join(config_logging['explanation_dir'], f"explanations_{question_id}.pkl")
#     if os.path.exists(explanation_file):
#         print(f"Explanations for question {question_id} exist at {explanation_file} ... Skipping...")
#         return f"explanations_{question_id}.pkl"

#     # 3) Build a batch of identical prompts/images for multiple sampling
#     repeated_prompts = [sample['promptified_questions'][0]] * params['no_of_responses_sampled_per_image']
#     repeated_images = [raw_image] * params['no_of_responses_sampled_per_image']

#     # 4) Prepare inputs for Llava
#     # from transformers import StoppingCriteriaList
#     # stopping_criteria = StoppingCriteriaList([CustomStoppingCriteria(processor_llava.tokenizer, custom_eos_sequences)])

#     inputs = processor_llava(
#         images=repeated_images,
#         text=repeated_prompts,
#         return_tensors="pt"
#     ).to(torch_device, torch.float16)

#     print(f"Generating explanations (Llava) for question_id {question_id} ...")
#     outputs = model_llava.generate(
#         input_ids=inputs["input_ids"],
#         pixel_values=inputs["pixel_values"],
#         do_sample=True,
#         temperature=params['temperature'],
#         top_p=params['top_p'],
#         num_beams=params['num_beams'],
#         max_new_tokens=params['max_new_tokens'],
#         use_cache=False,
#         return_dict_in_generate=True,
#         output_scores=True,
#         # stopping_criteria=stopping_criteria
#     )

#     # 5) Decode each of the 20 responses
#     #    NOTE: outputs.sequences is shape [batch_size, seq_len].
#     #    We'll store them first in a temporary list.
#     batch_size = params['no_of_responses_sampled_per_image']
#     transition_scores = model_llava.compute_transition_scores(
#         outputs.sequences, outputs.scores, normalize_logits=True
#     )
#     transition_scores = transition_scores.cpu().numpy()

#     raw_decoded_responses = []
#     for i in range(batch_size):
#         # For each item i, slice out the newly generated tokens
#         generated_token_ids = outputs.sequences[i, inputs['input_ids'].shape[-1]:]
#         decoded = processor_llava.decode(generated_token_ids, skip_special_tokens=True)
#         # Truncate to first newline
#         # decoded = decoded.split('\n')[0].strip()
#         decoded = decoded.strip().split('\n')[0]
#         raw_decoded_responses.append(decoded)

#     # 6) Identify which are "short" => fewer than 4 words
#     #    We'll do a single batch call to Llama2 for these short answers.
#     short_indices = []
#     short_answers = []
#     for i, resp in enumerate(raw_decoded_responses):
#         word_count = len(resp.split())
#         if 0 < word_count < 4:
#             short_indices.append(i)
#             short_answers.append(resp)

#     # 7) If any short answers exist, run Llama2 in batch
#     expansions = [None] * batch_size  # Will hold final expansions for short answers
#     raw_llama2_responses = [None] * batch_size  # Will hold raw Llama2 responses for short answers
#     for i in range(batch_size):
#         # Default to None
#         expansions[i] = None
#         raw_llama2_responses[i] = None

#     if len(short_answers) > 0:
#         # Build a prompt for each short answer
#         llama2_prompts = []
#         for short_ans in short_answers:
#             prompt_for_llama2 = f"""
#             QUESTION: What animal is shown?
#             MODEL: dog
#             LLAMA2: The animal shown is a dog.
#             QUESTION: What is the girl eating?
#             MODEL: apple
#             LLAMA2: The girl is eating an apple.
#             QUESTION: {question_text}
#             MODEL: {short_ans}
#             LLAMA2:
#             """
#             llama2_prompts.append(prompt_for_llama2)

#         # Send them in a batch to Llama2
#         torch_device_llama2 = f"cuda:{rank}"  # or f"cuda:{rank}" if you prefer
#         model_llama2.to(torch_device_llama2)

#         tokenized_llama2 = tokenizer_llama2(
#             llama2_prompts, 
#             return_tensors="pt", 
#             padding=True,
#             truncation=True
#         ).to(torch_device_llama2)

#         stopping_criteria_llama2 = StoppingCriteriaList([
#             CustomStoppingCriteria(tokenizer_llama2, custom_eos_sequences)
#         ])

#         with torch.no_grad():
#             outputs_llama2 = model_llama2.generate(
#                 **tokenized_llama2,
#                 max_new_tokens=50,
#                 temperature=0.1,
#                 num_beams=2,
#                 top_p=0.9,
#                 stopping_criteria=stopping_criteria_llama2
#             )

#         # Decode each expanded answer
#         # NOTE: outputs_llama2 is shape [batch_size_of_short_answers, seq_len].
#         # We'll map them back to the correct indices.
#         for idx_in_batch, i_response in enumerate(short_indices):
#             generated_ids = outputs_llama2[idx_in_batch, tokenized_llama2['input_ids'].shape[-1]:]
#             expanded_text = tokenizer_llama2.decode(generated_ids, skip_special_tokens=True)
#             # Truncate to the first newline (if present)
#             # expanded_text = expanded_text.split('\n')[0].strip()
#             expanded_text = expanded_text.strip().split('\n')[0]
#             expansions[i_response] = expanded_text
#             raw_llama2_responses[i_response] = expanded_text

#     # 8) Now expansions[] holds the final text for all 20 responses
#     #    Let's store them in sample.
#     for i in range(batch_size):
#         sample[f"response_{i}"] = {
#             "prompt": sample['promptified_questions'][0],
#             "transition_scores": transition_scores[i],
#             "decoded_outputs": expansions[i] if expansions[i] is not None else raw_decoded_responses[i],
#             "raw_decoded_outputs_llava": raw_decoded_responses[i],
#             "raw_decoded_outputs_llama2": raw_llama2_responses[i]
#         }

#     # 9) Save to disk
#     save_results(sample, config_logging['explanation_dir'], f"explanations_{question_id}.pkl")
#     print(f'Explanations (with Llama2 expansions) saved => explanations_{question_id}.pkl')

#     # 10) Cleanup
#     del inputs, outputs
#     torch.cuda.empty_cache()
#     return f"explanations_{question_id}.pkl"


###############################################################################
# Bayesian Grounding with MC Dropout
###############################################################################

def detect_mc_dropout(
    image: Image.Image,
    labels: List[str],
    threshold: float,
    object_detector: Pipeline,
    n_samples: int = 10,
    batch_size: int = 5
) -> Dict[str, Any]:
    """
    Use Grounding DINO with MC Dropout to detect labels in an image.
    
    Runs n_samples forward passes with dropout enabled to estimate uncertainty.
    OPTIMIZED: Processes multiple samples in parallel batches for better GPU utilization.
    
    Args:
        image: Input image
        labels: List of text labels to detect
        threshold: Detection threshold
        object_detector: Grounding DINO pipeline with MC Dropout enabled
        n_samples: Number of MC dropout samples
        batch_size: Number of samples to process in parallel (default: 5)
        
    Returns:
        Dictionary containing:
        - best_detection: DetectionResult with highest mean score
        - mean_score: Mean detection score across samples
        - std_score: Standard deviation of detection scores
        - variance_score: Variance of detection scores
        - all_scores: List of scores from each sample
        - all_detections: List of all detections
    """
    import numpy as np
    
    # Ensure labels end with period (Grounding DINO requirement)
    labels = [label if label.endswith(".") else label + "." for label in labels]
    
    all_detections = []
    all_scores = []
    
    # Run n_samples forward passes with dropout enabled
    with torch.no_grad():
        with torch.cuda.amp.autocast():
            for batch_start in range(0, n_samples, batch_size):
                batch_end = min(batch_start + batch_size, n_samples)
                current_batch_size = batch_end - batch_start
                
                # Create batch by replicating image
                batch_images = [image] * current_batch_size
                
                # Run batched detection (dropout is active in model)
                results_batch = object_detector(
                    batch_images,
                    candidate_labels=labels,
                    threshold=threshold
                )
                
                # Process each sample in the batch
                for sample_idx in range(current_batch_size):
                    results = results_batch[sample_idx] if isinstance(results_batch[0], list) else [results_batch[sample_idx]]
                    
                    # Convert to DetectionResult objects
                    results = [DetectionResult.from_dict(result) for result in results]
                    
                    # Extract detections
                    if len(results) > 0:
                        # Take the highest scoring detection from this sample
                        best_detection = max(results, key=lambda x: x.score)
                        all_detections.append(best_detection)
                        all_scores.append(best_detection.score)
                    else:
                        # No detection in this sample
                        all_scores.append(0.0)
                        all_detections.append(None)
    
    # Compute statistics
    scores_array = np.array(all_scores)
    mean_score = scores_array.mean()
    std_score = scores_array.std()
    variance_score = scores_array.var()
    
    # Select best detection (highest mean score)
    if len([d for d in all_detections if d is not None]) > 0:
        # Get the detection with the highest individual score
        best_detection = max([d for d in all_detections if d is not None], 
                            key=lambda x: x.score)
    else:
        best_detection = None
    
    return {
        'best_detection': best_detection,
        'mean_score': mean_score,
        'std_score': std_score,
        'variance_score': variance_score,
        'all_scores': all_scores,
        'all_detections': all_detections,
        'n_samples': n_samples
    }


def generate_grounded_segmentation_mc_dropout(
    sample_explanations_file_name: str,
    threshold: float,
    object_detector: Pipeline,
    segmentator: AutoModelForMaskGenerationType,
    processor_sam: AutoProcessor,
    rank: int,
    config_logging: dict,
    n_samples: int = 10,
    use_sam: bool = True
) -> None:
    """
    Generate grounded segmentation using MC Dropout for Bayesian uncertainty estimation.
    
    This function:
    1. Loads explanation file
    2. For each response, runs MC Dropout detection (n_samples forward passes)
    3. Optionally applies SAM segmentation
    4. Saves results with uncertainty estimates (mean, std, variance)
    
    Args:
        sample_explanations_file_name: Name of the pickle file with explanations
        threshold: Detection threshold
        object_detector: Grounding DINO pipeline with MC Dropout enabled
        segmentator: SAM model (optional)
        processor_sam: SAM processor (optional)
        rank: GPU rank
        config_logging: Logging configuration dict
        n_samples: Number of MC dropout samples (default: 10)
        use_sam: Whether to use SAM for segmentation (default: True)
    """
    
    # Load explanation file
    sample_explanations_file_path = os.path.join(
        config_logging['explanation_dir'], 
        sample_explanations_file_name
    )
    sample_explanations = pickle.load(open(sample_explanations_file_path, 'rb'))
    
    # Get question ID (handle both VQA and SLAKE formats)
    question_id = sample_explanations.get('question_ids', sample_explanations.get('qids', [None]))[0]
    
    # Output path
    output_dir = config_logging.get('grounding_dir_bayesian_mc_dropout', 
                                    config_logging.get('grounding_dir_with_gdsam'))
    os.makedirs(output_dir, exist_ok=True)
    sample_grounding_file_path = os.path.join(output_dir, f"grounding_bayesian_{question_id}.pkl")
    
    # Check if already processed
    if os.path.exists(sample_grounding_file_path):
        print(f"Rank {rank}: Bayesian grounding for question {question_id} already exists. Skipping...")
        return
    
    print(f"Rank {rank}: Generating Bayesian grounding with MC Dropout for question {question_id}")
    print(f"Rank {rank}: Using n_samples={n_samples}")
    
    # Initialize grounding results
    sample_grounding = {}
    sample_grounding['question_id'] = question_id
    sample_grounding['bayesian_method'] = 'mc_dropout'
    sample_grounding['n_samples'] = n_samples
    
    # Load image
    image_path = sample_explanations['image_paths'][0]
    if isinstance(image_path, str):
        image = load_image(image_path)
    else:
        image = image_path
    
    # Count responses
    response_keys = [k for k in sample_explanations.keys() if k.startswith("response")]
    print(f"Rank {rank}: Processing {len(response_keys)} responses for question {question_id}")
    
    # Process each response
    for idx, key in enumerate(sample_explanations.keys()):
        try:
            if not key.startswith("response"):
                continue
            
            if idx % 5 == 0:
                print(f"Rank {rank}: Processing response {idx+1}/{len(response_keys)}")
            
            sample_grounding[key] = {}
            
            # Get response text
            response = sample_explanations[key].get(
                'decoded_outputs_llama2', 
                sample_explanations[key]['decoded_outputs']
            )
            sample_grounding[key]['decoded_outputs'] = response
            
            # Prepare labels
            labels = [response]
            
            # MC Dropout Detection
            try:
                mc_results = detect_mc_dropout(
                    image=image,
                    labels=labels,
                    threshold=threshold,
                    object_detector=object_detector,
                    n_samples=n_samples
                )
                
                # Store MC Dropout results
                sample_grounding[key]['grounding_mc_dropout_mean'] = mc_results['mean_score']
                sample_grounding[key]['grounding_mc_dropout_std'] = mc_results['std_score']
                sample_grounding[key]['grounding_mc_dropout_variance'] = mc_results['variance_score']
                sample_grounding[key]['grounding_mc_dropout_scores'] = mc_results['all_scores']
                sample_grounding[key]['grounding_mc_dropout_n_samples'] = mc_results['n_samples']
                
                best_detection = mc_results['best_detection']
                
                if best_detection is None:
                    print(f"Rank {rank}: No detection for response {key}")
                    sample_grounding[key]['error_detection'] = "No detection found"
                    continue
                
                sample_grounding[key]['grounding_mc_dropout_best_score'] = best_detection.score
                
            except Exception as e:
                print(f"Rank {rank}: MC Dropout detection error for response {key}: {e}")
                sample_grounding[key]['error_detection'] = f"MC Dropout detection error: {e}"
                continue
            
            # Optional SAM Segmentation
            if use_sam and segmentator is not None and best_detection is not None:
                try:
                    detections_with_seg = segment(
                        image=image,
                        detection_results=[best_detection],
                        polygon_refinement=True,
                        segmentator=segmentator,
                        processor=processor_sam,
                        rank=rank
                    )
                    
                    if len(detections_with_seg) > 0:
                        sample_grounding[key]['grounding_mc_dropout_sam_score'] = detections_with_seg[0].score
                    
                    del detections_with_seg
                    
                except Exception as e:
                    print(f"Rank {rank}: Segmentation error for response {key}: {e}")
                    sample_grounding[key]['error_segmentation'] = f"Segmentation error: {e}"
            
            # Clear GPU cache
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"Rank {rank}: Grounding error for response {key}: {e}")
            sample_grounding[key]['error_grounding'] = f"Grounding error: {e}"
    
    # Save results
    save_results(sample_grounding, output_dir, f"grounding_bayesian_{question_id}.pkl")
    print(f"Rank {rank}: Bayesian grounding saved to grounding_bayesian_{question_id}.pkl")