#!/bin/bash
# Test script for Bayesian Grounding Pipeline
# Run this to test on a small sample before full-scale execution

set -e  # Exit on error

echo "===== Bayesian Grounding Pipeline Test ====="
echo "Testing on 5 samples"
echo ""

# Set paths
BASE_DIR="/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification"
cd $BASE_DIR

# Note: This script uses TWO environments:
# 1. llava_test (conda) - for LLaVA inference
# 2. BayesAdapt/.venv (virtualenv) - for Bayesian grounding

echo "Using dual environment setup:"
echo "  - LLaVA inference: conda llava_test"
echo "  - Bayesian grounding: BayesAdapt/.venv"
echo ""

# Step 1: Generate LLaVA responses (if not already done)
echo ""
echo "===== STEP 1: Generate LLaVA Responses ====="
echo "Activating conda llava_test..."
conda activate llava_test
echo "Checking if explanations exist..."

EXPLANATION_DIR="runs_slake/bayesian_test/explanations"
if [ "$(ls -A $EXPLANATION_DIR 2>/dev/null | wc -l)" -lt 5 ]; then
    echo "Generating LLaVA responses for 5 samples..."
    # Note: You may need to modify main_llava.py to support limiting samples
    # For now, assuming explanations are already generated
    echo "Please run LLaVA inference first to generate explanations"
    echo "Example: python src2/main_llava.py --config configs/bayesian_slake.yaml --no_distributed"
    exit 1
else
    echo "Found existing explanations: $(ls $EXPLANATION_DIR | wc -l) files"
fi

# Step 2: Run Bayesian Grounding with BayesAdapt .venv
echo ""
echo "===== STEP 2: Bayesian Grounding ====="
echo "Switching to BayesAdapt/.venv environment..."
source BayesAdapt/.venv/bin/activate
echo "✓ Activated .venv (Python: $(python --version 2>&1 | head -1))"
echo ""
echo "Running Bayesian grounding with M=10 samples..."

python src2/main_grounding_qwen_bayesian.py \
    --config configs/bayesian_slake.yaml \
    --no_distributed

deactivate
echo "✓ Deactivated .venv"

echo ""
echo "===== Bayesian Grounding Complete! ====="

# Step 3: Verify outputs
echo ""
echo "===== STEP 3: Verify Outputs ====="
GROUNDING_DIR="runs_slake/bayesian_test/grounding_bayesian"

if [ -d "$GROUNDING_DIR" ]; then
    NUM_FILES=$(ls $GROUNDING_DIR/*.pkl 2>/dev/null | wc -l)
    echo "Generated $NUM_FILES grounding files"
    
    if [ $NUM_FILES -gt 0 ]; then
        echo ""
        echo "Sample output structure:"
        python3 << EOF
import pickle
import os
import glob

grounding_files = glob.glob('$GROUNDING_DIR/grounding_bayesian_*.pkl')
if grounding_files:
    with open(grounding_files[0], 'rb') as f:
        data = pickle.load(f)
    
    print(f"Question ID: {data['qids'][0]}")
    print(f"Question: {data['questions'][0]}")
    print(f"g_BMA (mean): {data['grounding_bayesian_qwen_vl_mean']:.3f}")
    print(f"g_std (epistemic unc): {data['grounding_bayesian_qwen_vl_std']:.3f}")
    print(f"Epistemic confidence: {data['epistemic_confidence']:.3f}")
    print(f"Number of responses: {len(data['per_response_grounding'])}")
    
    if data['per_response_grounding']:
        print(f"\nFirst response example:")
        first = data['per_response_grounding'][0]
        print(f"  LLaVA said: {first['llava_response'][:100]}...")
        print(f"  Bayesian samples: {first['bayesian_samples']}")
        print(f"  p(Yes): {first['p_yes']:.2f}")
EOF
    fi
else
    echo "Error: Grounding directory not found!"
    exit 1
fi

echo ""
echo "===== Test Complete! ====="
echo ""
echo "Next steps:"
echo "1. Review the outputs above"
echo "2. If results look good, scale up to 100 samples"
echo "3. Run full metrics pipeline"
echo ""
echo "To scale up, modify configs/bayesian_slake.yaml:"
echo "  data.samples: 100"
