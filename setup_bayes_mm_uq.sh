#!/bin/bash
# Setup script for unified Bayesian Multimodal UQ environment

set -e

echo "=========================================="
echo "Bayesian Multimodal UQ Environment Setup"
echo "=========================================="
echo ""

# Check CUDA version
echo "Checking CUDA version..."
if command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version | grep "release" | awk '{print $6}' | cut -c2-)
    echo "Detected CUDA version: $CUDA_VERSION"
else
    echo "Warning: nvcc not found. Assuming CUDA 12.6"
    CUDA_VERSION="12.6"
fi

echo ""
echo "Step 1: Creating conda environment 'bayes_mm_uq'..."
echo "This will install Python 3.12 with all required packages."
echo ""

# Create environment from yml file
conda env create -f environment_bayes_mm_uq.yml

echo ""
echo "Step 2: Activating environment..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate bayes_mm_uq

echo ""
echo "Step 3: Verifying installation..."
echo ""

# Verify key packages
echo "Python version:"
python --version

echo ""
echo "PyTorch version:"
python -c "import torch; print(f'torch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

echo ""
echo "Transformers version:"
python -c "import transformers; print(f'transformers: {transformers.__version__}')"

echo ""
echo "PEFT version:"
python -c "import peft; print(f'peft: {peft.__version__}')"

echo ""
echo "Accelerate version:"
python -c "import accelerate; print(f'accelerate: {accelerate.__version__}')"

echo ""
echo "Step 4: Installing BayesAdapt package..."
cd BayesAdapt
pip install -e .
cd ..

echo ""
echo "Step 5: Testing BayesAdapt import..."
python -c "from bayesadapt.trainers.trainer import Trainer; print('✓ BayesAdapt import successful')"

echo ""
echo "=========================================="
echo "✅ Setup Complete!"
echo "=========================================="
echo ""
echo "To activate the environment, run:"
echo "  conda activate bayes_mm_uq"
echo ""
echo "To test the Bayesian grounding pipeline:"
echo "  cd /staging/users/tpadhi1/Multimodal-Uncertainty-Quantification"
echo "  conda activate bayes_mm_uq"
echo "  python src2/main_grounding_qwen_bayesian.py --config configs/bayesian_slake.yaml --no_distributed"
echo ""
