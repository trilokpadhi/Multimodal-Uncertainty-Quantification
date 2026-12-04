#!/bin/bash
#
# Fix LLaVA-Med environment by removing problematic bitsandbytes library
#
# Issue: bitsandbytes fails to find CUDA 12.4 libraries (libbitsandbytes_cuda124.so)
# This causes imports to fail even when we're not using quantization.
#
# Solution: Remove bitsandbytes since we load models in float16 precision
# and don't need quantization libraries.
#
# Usage: bash fix_llava_med.sh
#
# For more details, see readme.md "Setup and Installation" section

echo "Fixing LLaVA-Med environment..."
echo "Activating llava-med conda environment..."

# Activate the environment  
source ~/miniconda3/etc/profile.d/conda.sh
conda activate llava-med

echo "Uninstalling bitsandbytes (not needed for float16 inference)..."
pip uninstall -y bitsandbytes

echo "Uninstalling accelerate and reinstalling without bitsandbytes dependency..."
pip uninstall -y accelerate
pip install accelerate --no-deps
pip install psutil pyyaml huggingface-hub safetensors

echo ""
echo "✓ Fix complete!"
echo ""
echo "Test the installation:"
echo "  conda activate llava-med"
echo "  python test_llava.py --case med --question 'What do you see?' --image_path 'train2014/COCO_train2014_000000000260.jpg'"
