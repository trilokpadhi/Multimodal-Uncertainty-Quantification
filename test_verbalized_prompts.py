#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test Verbalized Prompting Methods (XML & JSON)

This script tests all verbalized prompting methods from the paper:
1. Baseline CoT (Chain-of-Thought)
2. Top-K Prompting (K=3)
3. VCAP (Visual Confidence-Aware Prompting) - 2 stages
4. Self-Reflection - 2 stages

Each method is tested with both **XML** and **JSON** output formats to verify LLaVA model compatibility.
"""

import sys
sys.path.append('./src2')

import torch
import pickle
import os
from PIL import Image
from transformers import AutoTokenizer, CLIPImageProcessor, LlavaForConditionalGeneration
import matplotlib.pyplot as plt
import json
import requests
from io import BytesIO
import numpy as np
import re


# =============================================================================
# 1. Setup: Load Model and Sample Data
# =============================================================================

def setup_model():
    """Load LLaVA model with manual tokenizer and image processor"""
    print("Loading LLaVA 1.5 7B model...")
    
    model_id = "llava-hf/llava-1.5-7b-hf"
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id, 
        torch_dtype=torch.float16, 
        low_cpu_mem_usage=True, 
    ).to(0)
    
    # Manually load tokenizer and image processor to avoid version conflicts
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
    image_processor = CLIPImageProcessor.from_pretrained(model_id)
    
    print("✅ Model loaded successfully!")
    print(f"   Model: {model_id}")
    print(f"   Device: cuda:0")
    print(f"   Dtype: float16")
    
    return model, tokenizer, image_processor


class SimpleProcessor:
    """Processor wrapper that combines tokenizer and image_processor
    
    This avoids version compatibility issues with LlavaProcessor
    """
    def __init__(self, tokenizer, image_processor):
        self.tokenizer = tokenizer
        self.image_processor = image_processor
    
    def __call__(self, images=None, text=None, return_tensors='pt'):
        """Process images and text together"""
        result = {}
        
        if images is not None:
            image_inputs = self.image_processor(images=images, return_tensors=return_tensors)
            result['pixel_values'] = image_inputs['pixel_values']
        
        if text is not None:
            text_inputs = self.tokenizer(text, return_tensors=return_tensors, padding=True)
            result['input_ids'] = text_inputs['input_ids']
            if 'attention_mask' in text_inputs:
                result['attention_mask'] = text_inputs['attention_mask']
        
        return result
    
    def decode(self, token_ids, skip_special_tokens=True):
        """Decode token IDs to text"""
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)
    
    def batch_decode(self, token_ids, skip_special_tokens=True):
        """Batch decode token IDs to text"""
        return self.tokenizer.batch_decode(token_ids, skip_special_tokens=skip_special_tokens)


def download_sample_image():
    """Download a sample medical image for testing"""
    # Create test directory
    os.makedirs('./test_images', exist_ok=True)
    
    # # Download a sample medical image (chest X-ray from a public dataset)
    # image_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4f/Chest_X-ray_PA_3-8-2010.png/800px-Chest_X-ray_PA_3-8-2010.png"
    
    # print("Downloading sample medical image...")
    try:
        # response = requests.get(image_url, timeout=10)
        # img = Image.open(BytesIO(response.content)).convert('RGB')
        
        # # Save the image locally
        # image_path = './test_images/sample_chest_xray.jpg'
        image_path = './test_images/chest_image.jpeg'
        # img.save(image_path)
        # print(f"✅ Image downloaded and saved to {image_path}")
        
        # Display the image
        plt.figure(figsize=(8, 8))
        plt.imshow(img)
        plt.axis('off')
        plt.title('Sample Chest X-ray Image')
        plt.savefig('./test_images/sample_display.png')
        print("✅ Image preview saved to test_images/sample_display.png")
        
    except Exception as e:
        print(f"❌ Failed to download image: {e}")
        print("Creating a simple test image instead...")
        
        # Create a simple colored test image as fallback
        img_array = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        image_path = './test_images/test_image.jpg'
        img.save(image_path)
        
        print(f"✅ Test image created at {image_path}")
    
    # Create a sample data structure
    sample = {
        'image_paths': [image_path],
        'question_ids': ['test_001'],
        'promptified_questions': ['What medical findings or abnormalities are visible in this chest X-ray image?']
    }
    
    print(f"\n📋 Sample data created:")
    print(f"  Image: {sample['image_paths'][0]}")
    print(f"  Question: {sample['promptified_questions'][0]}")
    
    return sample


# =============================================================================
# 2. Test Baseline CoT Prompting (XML Format)
# =============================================================================

def test_cot_xml(model, processor, sample, params, rank=0):
    """Test Baseline CoT with XML output format"""
    print("="*80)
    print("Testing Baseline CoT - XML Format")
    print("="*80)
    
    torch_device = f'cuda:{rank}' if torch.cuda.is_available() else 'cpu'
    raw_image = Image.open(sample['image_paths'][0])
    question_id = 'test_cot_xml_001'
    base_question = sample['promptified_questions'][0]
    
    # Construct the XML prompt with few-shot examples (with required <image> token for LLaVA)
    xml_prompt = f"""USER: <image>
What color is the sky in this image?

Instructions: Analyze the image and provide your answer with confidence in XML format.

ASSISTANT: Looking at the image, I can observe the color of the sky. The sky appears to be a clear, vibrant blue color typical of a sunny day.
<answer>The sky is blue</answer>
<confidence>95%</confidence>

{base_question}

Instructions: Analyze the image carefully and provide your answer with confidence in XML format.

ASSISTANT:"""
    
    # Generate 2 responses
    total = params['no_of_responses_sampled_per_image']
    prompts = [xml_prompt] * total
    images = [raw_image] * total
    
    # Process inputs
    inputs = processor(images=images, text=prompts, return_tensors="pt")
    # Move each tensor to device separately
    inputs = {k: v.to(torch_device) for k, v in inputs.items()}
    
    print(f"Generating {total} responses...")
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
    
    results = []
    print("\n📊 Results:")
    for i in range(total):
        generated_token_ids = outputs.sequences[i, inputs['input_ids'].shape[-1]:]
        decoded_output = processor.decode(generated_token_ids, skip_special_tokens=True).strip()
        
        # Parse XML
        parsed_answer = None
        parsed_confidence = None
        parsing_successful = False
        
        try:
            answer_match = re.search(r'<answer>(.*?)</answer>', decoded_output, re.DOTALL | re.IGNORECASE)
            confidence_match = re.search(r'<confidence>(.*?)</confidence>', decoded_output, re.DOTALL | re.IGNORECASE)
            
            if answer_match and confidence_match:
                parsed_answer = answer_match.group(1).strip()
                conf_str = confidence_match.group(1).strip().replace('%', '')
                parsed_confidence = float(conf_str) / 100.0
                parsing_successful = True
        except Exception as e:
            print(f"  ⚠️ Failed to parse XML for response {i}: {e}")
            parsed_answer = decoded_output
            parsed_confidence = -1.0
        
        print(f"\nResponse {i}:")
        print(f"  Raw output (first 300 chars): {decoded_output[:300]}...")
        print(f"  ✅ Parsed answer: {parsed_answer}")
        print(f"  ✅ Verbalized confidence: {parsed_confidence:.3f}" if (parsed_confidence is not None and parsed_confidence >= 0) else "  ❌ Confidence: N/A")
        print(f"  ✅ Parsing successful: {parsing_successful}")
        
        results.append({
            'raw_output': decoded_output,
            'parsed_answer': parsed_answer,
            'parsed_confidence': parsed_confidence,
            'parsing_successful': parsing_successful
        })
    
    del inputs, outputs
    torch.cuda.empty_cache()
    
    return results


# =============================================================================
# 3. Test Baseline CoT Prompting (JSON Format)
# =============================================================================

def test_cot_json(model, processor, sample, params, rank=0):
    """Test Baseline CoT with JSON output format"""
    print("="*80)
    print("Testing Baseline CoT - JSON Format")
    print("="*80)
    
    torch_device = f'cuda:{rank}' if torch.cuda.is_available() else 'cpu'
    raw_image = Image.open(sample['image_paths'][0])
    question_id = 'test_cot_json_001'
    base_question = sample['promptified_questions'][0]
    
    # Construct the JSON prompt with few-shot examples (with required <image> token for LLaVA)
    json_prompt = f"""USER: <image>
What color is the sky in this image?

Instructions: Analyze the image and provide your answer with confidence in JSON format.

A: Looking at the image, I can observe the color of the sky. The sky appears to be a clear, vibrant blue color typical of a sunny day.
{{"answer": "The sky is blue", "confidence": "95%"}}

{base_question}

Instructions: Analyze the image carefully and provide your answer with confidence in JSON format.

A:"""
    
    # Generate 2 responses
    total = params['no_of_responses_sampled_per_image']
    prompts = [json_prompt] * total
    images = [raw_image] * total
    
    # Process inputs
    inputs = processor(images=images, text=prompts, return_tensors="pt")
    # Move each tensor to device separately
    inputs = {k: v.to(torch_device) for k, v in inputs.items()}
    
    print(f"Generating {total} responses...")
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
    
    results = []
    print("\n📊 Results:")
    for i in range(total):
        generated_token_ids = outputs.sequences[i, inputs['input_ids'].shape[-1]:]
        decoded_output = processor.decode(generated_token_ids, skip_special_tokens=True).strip()
        
        # Parse JSON
        parsed_answer = None
        parsed_confidence = None
        parsing_successful = False
        
        try:
            # Extract JSON from text
            start_index = decoded_output.find("{")
            end_index = decoded_output.rfind("}") + 1
            if start_index != -1 and end_index > start_index:
                json_string = decoded_output[start_index:end_index]
                json_data = json.loads(json_string)
                
                parsed_answer = json_data.get('answer', decoded_output)
                conf_str = json_data.get('confidence', '0%').replace('%', '')
                parsed_confidence = float(conf_str) / 100.0
                parsing_successful = True
        except Exception as e:
            print(f"  ⚠️ Failed to parse JSON for response {i}: {e}")
            parsed_answer = decoded_output
            parsed_confidence = -1.0
        
        print(f"\nResponse {i}:")
        print(f"  Raw output (first 300 chars): {decoded_output[:300]}...")
        print(f"  ✅ Parsed answer: {parsed_answer}")
        print(f"  ✅ Verbalized confidence: {parsed_confidence:.3f}" if (parsed_confidence is not None and parsed_confidence >= 0) else "  ❌ Confidence: N/A")
        print(f"  ✅ Parsing successful: {parsing_successful}")
        
        results.append({
            'raw_output': decoded_output,
            'parsed_answer': parsed_answer,
            'parsed_confidence': parsed_confidence,
            'parsing_successful': parsing_successful
        })
    
    del inputs, outputs
    torch.cuda.empty_cache()
    
    return results


# =============================================================================
# Main execution
# =============================================================================

def main():
    """Main execution function"""
    # Setup
    model, tokenizer, image_processor = setup_model()
    processor = SimpleProcessor(tokenizer, image_processor)
    sample = download_sample_image()
    
    # Generation parameters
    params = {
        'temperature': 0.7,
        'top_p': 0.9,
        'num_beams': 1,
        'max_new_tokens': 512,
        'no_of_responses_sampled_per_image': 2  # Generate 2 samples per method for testing
    }
    
    # Logging configuration
    config_logging = {
        'explanation_dir': './test_outputs_verbalized'
    }
    os.makedirs(config_logging['explanation_dir'], exist_ok=True)
    
    rank = 0  # GPU rank
    
    # Run tests
    print("\n" + "="*80)
    print("Starting Verbalized Prompting Tests")
    print("="*80 + "\n")
    
    no_of_xml_parsing_success = 0
    no_of_json_parsing_success = 0
    
    for i in range(10):
        print(f"\n--- Test Run {i+1} ---")
        xml_results = test_cot_xml(model, processor, sample, params, rank)
        print("\n")
        json_results = test_cot_json(model, processor, sample, params, rank)
        no_of_xml_parsing_success += sum(r['parsing_successful'] for r in xml_results)
        no_of_json_parsing_success += sum(r['parsing_successful'] for r in json_results)
        
    # xml_results = test_cot_xml(model, processor, sample, params, rank)
    # print("\n")
    # json_results = test_cot_json(model, processor, sample, params, rank)
    
    # Summary
    print("\n" + "="*80)
    print("Summary")
    print("="*80)
    print("\n**Key Observations:**")
    print(f"- XML parsing success: {no_of_xml_parsing_success}")
    print(f"- JSON parsing success: {no_of_json_parsing_success}")
    print("\nCompare which format (XML vs JSON) works better with LLaVA for verbalized confidence estimation.")
    print("Once you identify the better format, you can use it in your main pipeline with the other")
    print("verbalized prompting methods (Top-K, VCAP, Self-Reflection).")


if __name__ == "__main__":
    main()
