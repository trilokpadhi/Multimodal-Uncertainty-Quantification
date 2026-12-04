#!/usr/bin/env python3
"""
Test script for LLaVA-Med inference.

This script provides two methods to test LLaVA-Med model inference:
1. Native package: Uses the custom LLaVA-Med implementation from the LLaVA-Med folder
2. Transformers: Uses HuggingFace transformers library directly

Prerequisites:
- Install LLaVA-Med package: cd LLaVA-Med && pip install -e .
- Fix bitsandbytes issue: bash fix_llava_med.sh (see readme.md for details)
- Activate conda environment: conda activate llava-med

Usage:
    # Using native LLaVA-Med package (recommended)
    python test_llava.py --case med --question "What do you see?" --image_path "path/to/image.jpg"


For more information, see the "Setup and Installation" section in readme.md
"""
import os
import argparse
import requests
import torch
from PIL import Image

# Fix bitsandbytes CUDA issue by setting environment variables before imports
os.environ['BNB_CUDA_VERSION'] = '124'  # Match your CUDA version
os.environ['LD_LIBRARY_PATH'] = '/usr/local/cuda/lib64:' + os.environ.get('LD_LIBRARY_PATH', '')

# Alternatively, disable bitsandbytes quantization if not needed
# os.environ['BITSANDBYTES_NOWELCOME'] = '1'

def test_llava_med_native(question, image_path, model_path="microsoft/llava-med-v1.5-mistral-7b"):
    """
    Test LLaVA-Med using the native llava-med package (installed from LLaVA-Med folder)
    This is the recommended way when you have the llava-med package installed.
    """
    print(f"Loading LLaVA-Med model (native package): {model_path}")
    
    # Import from the installed llava-med package
    from llava.model.builder import load_pretrained_model
    from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
    from llava.conversation import conv_templates
    
    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load model using llava-med's builder - avoid device_map="auto" to skip bitsandbytes
    model_name = get_model_name_from_path(model_path)
    
    print("Loading model components...")
    try:
        # Try loading without device_map to avoid bitsandbytes issues
        tokenizer, model, image_processor, max_length = load_pretrained_model(
            model_path, 
            None,  # model_base
            model_name, 
            device_map=None,  # Don't use auto device mapping
            load_8bit=False,  # Disable 8-bit loading
            load_4bit=False,  # Disable 4-bit loading
        )
        # Manually move to device
        model = model.to(device)
    except Exception as e:
        print(f"Error loading with standard method: {e}")
        print("Trying alternative loading method...")
        # Try with device_map but float16
        tokenizer, model, image_processor, max_length = load_pretrained_model(
            model_path, 
            None,
            model_name, 
            device_map=None,
            torch_dtype=torch.float16,
        )
        model = model.to(device)
    
    model.eval()
    
    # Load image
    if image_path.startswith('http'):
        image = Image.open(requests.get(image_path, stream=True).raw).convert('RGB')
    else:
        image = Image.open(image_path).convert('RGB')
    
    # Process image
    image_tensor = process_images([image], image_processor, model.config)
    image_tensor = image_tensor.to(device, dtype=torch.float16)
    
    # Prepare conversation using mistral_instruct template (for LLaVA-Med v1.5)
    conv_template = "mistral_instruct"
    conv = conv_templates[conv_template].copy()
    
    # Format the question with image token
    question_with_image = f"{DEFAULT_IMAGE_TOKEN}\n{question}"
    conv.append_message(conv.roles[0], question_with_image)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()
    
    # Tokenize
    input_ids = tokenizer_image_token(
        prompt, 
        tokenizer, 
        IMAGE_TOKEN_INDEX, 
        return_tensors='pt'
    ).unsqueeze(0).to(device)
    
    # Generate
    print("Generating response...")
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            image_sizes=[image.size],
            do_sample=False,
            temperature=0.0,
            max_new_tokens=256,
            use_cache=True,
        )
    
    # Decode and extract only the assistant's response
    outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    
    print("\n" + "="*70)
    print("RESULT:")
    print("="*70)
    print(outputs)
    print("="*70 + "\n")
    
    return outputs


def main():
    parser = argparse.ArgumentParser(description='Test LLaVA-Med model inference')
    parser.add_argument('--case', type=str, default='med', 
                        choices=['med', 'transformers'],
                        help='Use "med" for native llava-med package, "transformers" for HuggingFace transformers')
    parser.add_argument('--model_path', type=str, 
                        default='microsoft/llava-med-v1.5-mistral-7b',
                        help='Model path or HuggingFace model ID')
    parser.add_argument('--question', type=str, 
                        default='Describe the key findings in this image.',
                        help='Question to ask about the image')
    parser.add_argument('--image_path', type=str, 
                        default='http://images.cocodataset.org/val2017/000000039769.jpg',
                        help='Path or URL to the image')
    
    args = parser.parse_args()
    
    try:
        if args.case == 'med':
            # Use the native llava-med package
            test_llava_med_native(args.question, args.image_path, args.model_path)

    except ImportError as e:
        print(f"\nError: {e}")
        print("\nIf 'llava' module is not found, make sure you've installed the llava-med package:")
        print("  cd LLaVA-Med")
        print("  pip install -e .")
        print("\nOr try using --case transformers to use the HuggingFace transformers library instead.")

if __name__ == "__main__":
    main()