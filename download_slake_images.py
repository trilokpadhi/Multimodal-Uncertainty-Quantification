#!/usr/bin/env python3
"""
Download SLAKE images from HuggingFace dataset and save to imgs/ directory.
This is needed because the filtered dataset only saves metadata, not images.

Usage:
    python download_slake_images.py --output_dir dataset/SLAKE/Slake1.0/imgs
"""

import os
import argparse
from datasets import load_dataset
from tqdm import tqdm
from PIL import Image


def download_slake_images(output_dir='dataset/SLAKE/Slake1.0/imgs', split='train'):
    """Download and save SLAKE images from HuggingFace dataset"""
    
    print(f"Loading SLAKE dataset from HuggingFace (mdwiratathya/SLAKE-vqa-english)...")
    dataset = load_dataset("mdwiratathya/SLAKE-vqa-english")
    
    if split not in dataset:
        raise ValueError(f"Invalid split '{split}'. Available: {list(dataset.keys())}")
    
    split_data = dataset[split]
    print(f"Found {len(split_data)} samples in {split} split")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving images to: {output_dir}")
    
    saved_count = 0
    skipped_count = 0
    
    for sample in tqdm(split_data, desc="Downloading images"):
        # Get image and filename
        image = sample.get('image')
        img_name = sample.get('img_name')
        
        if image is None or img_name is None:
            skipped_count += 1
            continue
        
        # Create subdirectory if needed (e.g., xmlab1/source.jpg → create xmlab1/)
        img_path = os.path.join(output_dir, img_name)
        img_dir = os.path.dirname(img_path)
        
        if img_dir:
            os.makedirs(img_dir, exist_ok=True)
        
        # Skip if already exists
        if os.path.exists(img_path):
            continue
        
        # Save image
        try:
            if isinstance(image, Image.Image):
                image.save(img_path)
            else:
                # If it's not a PIL Image, try to convert
                Image.fromarray(image).save(img_path)
            saved_count += 1
        except Exception as e:
            print(f"Error saving {img_name}: {e}")
            skipped_count += 1
    
    print(f"\n✅ Download complete!")
    print(f"  - Saved: {saved_count} images")
    print(f"  - Skipped: {skipped_count} images")
    print(f"  - Location: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download SLAKE images from HuggingFace")
    parser.add_argument('--output_dir', type=str, default='dataset/SLAKE/Slake1.0/imgs',
                       help="Directory to save images")
    parser.add_argument('--split', type=str, default='train', choices=['train', 'validation', 'test'],
                       help="Dataset split to download")
    
    args = parser.parse_args()
    
    download_slake_images(args.output_dir, args.split)
