"""
Bayesian Grounding Inference using BayesAdapt (ScalaBL)

This script performs grounding verification with epistemic uncertainty quantification:
1. Load BayesAdapt ScalaBL checkpoint (trained Qwen3-VL)
2. For each LLaVA response, sample M times from posterior q(s)
3. Compute Bayesian Model Average (g_BMA) and epistemic uncertainty (g_std)

Usage:
    python src2/main_grounding_qwen_bayesian.py --config configs/bayesian_slake.yaml --no_distributed
"""

import os
import sys
import logging
import argparse
import yaml
import torch
import torch.distributed as dist
from tqdm import tqdm
import pickle
import numpy as np
from PIL import Image

# Add BayesAdapt to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'BayesAdapt'))
# Add workspace root to path for qwen_vl_utils
workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if workspace_root not in sys.path:
    sys.path.insert(0, workspace_root)

from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info
from huggingface_hub import login

# Import BayesAdapt components
from bayesadapt.trainers.trainer import Trainer
from omegaconf import OmegaConf
from hydra.utils import instantiate

# Logging setup
logging.basicConfig(filename='bayesian_grounding_log.log', level=logging.INFO)
key = 'YOUR_HF_TOKEN'
login(key)


def load_bayesian_model(checkpoint_path, config_path, device):
    """
    Load BayesAdapt ScalaBL checkpoint with LoRA and wrapper
    
    Args:
        checkpoint_path: Path to state_dict.pt
        config_path: Path to config.yaml
        device: CUDA device
    
    Returns:
        model: Loaded Bayesian model
        processor: Qwen processor
        cfg: Config object
    """
    print(f"Loading BayesAdapt checkpoint from: {checkpoint_path}")
    
    # Load config
    cfg = OmegaConf.load(config_path)
    cfg.gpu_id = int(device.split(':')[1]) if ':' in str(device) else 0
    cfg.load_pretrained_checkpoint = True
    cfg.checkpoint = checkpoint_path
    
    # Override to ensure we use test sampling settings
    cfg.samples.test.backbone = 1  # We'll handle sampling manually
    cfg.samples.test.last_layer = 1
    
    print(f"Model: {cfg.hf_model}")
    print(f"LoRA rank: {cfg.lora.config.r}")
    print(f"Wrapper: {cfg.lora.wrapper._target_ if 'wrapper' in cfg.lora else 'None'}")
    
    # Create trainer (this loads the model)
    trainer = Trainer(cfg)
    model = trainer.model
    processor = trainer.processor
    
    model.eval()
    print("Model loaded successfully!")
    
    return model, processor, cfg


def sample_bayesian_response(model, processor, image, grounding_prompt, device):
    """
    Sample a single response from the Bayesian model
    
    The ScalaBL wrapper will handle sampling from q(s) internally
    during the forward pass.
    
    Args:
        model: BayesAdapt model with ScalaBL wrapper
        processor: Qwen processor
        image: PIL Image
        grounding_prompt: Text prompt
        device: CUDA device
    
    Returns:
        response: "Yes" / "No" / "Not sure"
    """
    # Prepare messages
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": grounding_prompt}
            ]
        }
    ]
    
    # Process inputs
    input_text = processor.apply_chat_template(messages, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)
    
    inputs = processor(
        text=[input_text],
        images=image_inputs,
        videos=None,
        return_tensors="pt",
    ).to(device)
    
    # Generate (ScalaBL wrapper will sample internally)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=10, do_sample=False)
    
    # Decode
    result = processor.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    
    # Clear cache
    torch.cuda.empty_cache()
    
    return result.strip()


def generate_bayesian_grounding(
    file,
    model,
    processor,
    device,
    rank,
    config_logging,
    num_bayesian_samples=10
):
    """
    Generate Bayesian grounding scores for all responses in a sample file
    
    Args:
        file: Explanation pickle filename
        model: BayesAdapt model
        processor: Qwen processor
        device: CUDA device
        rank: GPU rank
        config_logging: Logging config dict
        num_bayesian_samples: Number of Bayesian samples (M)
    """
    # Load explanation file
    explanation_path = os.path.join(config_logging['explanation_dir'], file)
    with open(explanation_path, 'rb') as f:
        sample_explanations = pickle.load(f)
    
    question_id = sample_explanations['qids'][0]
    
    # Output path
    grounding_dir = config_logging['grounding_dir_bayesian']
    os.makedirs(grounding_dir, exist_ok=True)
    grounding_path = os.path.join(grounding_dir, f"grounding_bayesian_{question_id}.pkl")
    
    # Skip if already processed
    if os.path.exists(grounding_path):
        print(f"Rank {rank} - Question {question_id} already processed. Skipping...")
        return
    
    print(f"Rank {rank} - Processing question {question_id}")
    
    # Load image
    image_path = sample_explanations['image_paths'][0]
    image = Image.open(image_path).convert("RGB")
    
    # Store results
    per_response_results = []
    all_p_yes_scores = []
    
    # Process each LLaVA response
    response_keys = [k for k in sample_explanations.keys() if k.startswith('response_')]
    
    for key in tqdm(response_keys, desc=f"Rank {rank} - Q{question_id}", disable=not (rank == 0)):
        response_text = sample_explanations[key].get('decoded_outputs', None)
        
        if response_text is None:
            print(f"Rank {rank} - Skipping {key}: no decoded outputs")
            continue
        
        # Grounding prompt
        GROUNDING_PROMPT = (
            "I have an image and a short statement that describes a specific part of the image. "
            "Your job is to verify if this statement accurately reflects what is shown in the image.\n\n"
            "Image: <Attached above>\n"
            f"Statement: \"{response_text}\"\n\n"
            "Instructions: Respond with only one word — either \"Yes\" if the statement is correct, "
            "\"No\" if the statement is incorrect, or \"Not sure\" if you are uncertain. "
            "Do not provide any additional explanations."
        )
        
        # Sample M times from Bayesian model
        bayesian_samples = []
        for sample_idx in range(num_bayesian_samples):
            try:
                response = sample_bayesian_response(
                    model, processor, image, GROUNDING_PROMPT, device
                )
                bayesian_samples.append(response)
            except Exception as e:
                print(f"Rank {rank} - Error in {key} sample {sample_idx}: {e}")
                bayesian_samples.append("Error")
        
        # Compute p(Yes) = count("Yes") / M
        yes_count = sum(1 for r in bayesian_samples if "yes" in r.lower())
        p_yes = yes_count / num_bayesian_samples
        
        # Store per-response result
        per_response_results.append({
            'response_key': key,
            'llava_response': response_text,
            'bayesian_samples': bayesian_samples,
            'yes_count': yes_count,
            'p_yes': p_yes,
        })
        
        all_p_yes_scores.append(p_yes)
    
    # Compute aggregated Bayesian scores
    g_BMA_mean = np.mean(all_p_yes_scores) if all_p_yes_scores else 0.0
    g_BMA_std = np.std(all_p_yes_scores) if all_p_yes_scores else 0.0
    
    # Epistemic confidence term
    epistemic_confidence = 1.0 - g_BMA_std
    
    # Prepare output
    grounding_result = {
        'qids': sample_explanations['qids'],
        'questions': sample_explanations['questions'],
        'answers': sample_explanations['answers'],
        'img_names': sample_explanations['img_names'],
        'image_paths': sample_explanations['image_paths'],
        
        # Per-response details
        'per_response_grounding': per_response_results,
        
        # Aggregated Bayesian scores
        'grounding_bayesian_qwen_vl_mean': g_BMA_mean,
        'grounding_bayesian_qwen_vl_std': g_BMA_std,
        'epistemic_confidence': epistemic_confidence,
        
        # Metadata
        'metadata': {
            'checkpoint': config_logging.get('bayesadapt_checkpoint'),
            'num_bayesian_samples': num_bayesian_samples,
            'num_llava_responses': len(per_response_results),
        }
    }
    
    # Save
    with open(grounding_path, 'wb') as f:
        pickle.dump(grounding_result, f)
    
    print(f"Rank {rank} - Saved: g_BMA={g_BMA_mean:.3f}, g_std={g_BMA_std:.3f}, epistemic_conf={epistemic_confidence:.3f}")


def bayesian_grounding_pipeline(config, rank, world_size):
    """
    Main pipeline for Bayesian grounding inference
    
    Args:
        config: Config dict
        rank: GPU rank
        world_size: Number of GPUs
    """
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"
    
    # Load BayesAdapt model
    checkpoint_path = config['bayesadapt']['checkpoint_path']
    config_path = config['bayesadapt']['config_path']
    num_bayesian_samples = config['bayesadapt'].get('num_samples', 10)
    
    model, processor, cfg = load_bayesian_model(checkpoint_path, config_path, device)
    
    # Get list of explanation files
    explanation_dir = config['logging']['explanation_dir']
    all_files = sorted([f for f in os.listdir(explanation_dir) if f.endswith('.pkl')])
    
    print(f"Found {len(all_files)} explanation files")
    
    # Distribute files across GPUs
    subset_files = all_files[rank::world_size]
    print(f"Rank {rank} processing {len(subset_files)} files")
    
    # Process each file
    for file in subset_files:
        try:
            generate_bayesian_grounding(
                file=file,
                model=model,
                processor=processor,
                device=device,
                rank=rank,
                config_logging=config['logging'],
                num_bayesian_samples=num_bayesian_samples
            )
        except Exception as e:
            print(f"Rank {rank} - Error processing {file}: {e}")
            logging.error(f"Rank {rank} - Error processing {file}: {e}")
            continue
    
    print(f"Rank {rank} - Completed all files!")


def main():
    parser = argparse.ArgumentParser(description='Bayesian Grounding with BayesAdapt')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--no_distributed', action='store_true', help='Run without distributed mode')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    if args.no_distributed:
        # Single GPU mode
        bayesian_grounding_pipeline(config, rank=0, world_size=1)
    else:
        # Distributed mode
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        
        bayesian_grounding_pipeline(config, rank, world_size)
        
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
