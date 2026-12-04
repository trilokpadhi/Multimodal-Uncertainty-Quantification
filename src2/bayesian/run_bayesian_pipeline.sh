#!/bin/bash
# Complete Bayesian UQ pipeline using dual environments
# Usage: ./run_bayesian_pipeline.sh [num_samples]

set -e

NUM_SAMPLES=${1:-100}
BASE_DIR="/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification"
cd $BASE_DIR

echo "=========================================="
echo "Bayesian Multimodal UQ Pipeline"
echo "=========================================="
echo "Samples: $NUM_SAMPLES"
echo ""
echo "Environment Setup:"
echo "  - LLaVA inference: conda llava_test"
echo "  - Bayesian grounding: BayesAdapt/.venv"
echo ""

# ============================================
# STEP 1: LLaVA Inference (llava_test)
# ============================================
echo "=========================================="
echo "STEP 1: LLaVA Inference"
echo "=========================================="
conda activate llava_test
echo "✓ Activated: llava_test"

if [ -f "my_outputs_slake_random/explanations_${NUM_SAMPLES}.pkl" ]; then
    echo "✓ Found existing LLaVA outputs for $NUM_SAMPLES samples"
else
    echo "Running LLaVA inference on $NUM_SAMPLES samples..."
    python src2/main.py \
        --config configs/llava_slake_random.yaml \
        --num_samples $NUM_SAMPLES
    echo "✓ LLaVA inference complete"
fi

echo ""

# ============================================
# STEP 2: Bayesian Grounding (BayesAdapt .venv)
# ============================================
echo "=========================================="
echo "STEP 2: Bayesian Grounding with ScalaBL"
echo "=========================================="
echo "Switching to BayesAdapt/.venv..."
source BayesAdapt/.venv/bin/activate
echo "✓ Activated: .venv"
echo "  Python: $(python --version 2>&1 | head -1)"
echo "  PyTorch: $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'N/A')"
echo ""

echo "Running Bayesian grounding (M=10 samples per response)..."
python src2/main_grounding_qwen_bayesian.py \
    --config configs/bayesian_slake.yaml \
    --num_samples $NUM_SAMPLES \
    --no_distributed

deactivate
echo "✓ Deactivated .venv"
echo ""

# ============================================
# STEP 3: Metrics Computation (llava_test)
# ============================================
echo "=========================================="
echo "STEP 3: Computing Metrics"
echo "=========================================="
conda activate llava_test
echo "✓ Activated: llava_test"

echo "Generating three-factor uncertainty metrics..."
echo "  c_final = c_UQ × g_BMA × (1 - g_std)"
echo ""

# TODO: Create generate_metrics_bayesian.py
if [ -f "src2/generate_metrics_bayesian.py" ]; then
    python src2/generate_metrics_bayesian.py \
        --config configs/bayesian_slake.yaml \
        --num_samples $NUM_SAMPLES
    echo "✓ Metrics generated"
else
    echo "⚠ generate_metrics_bayesian.py not yet implemented"
    echo "  Manual steps:"
    echo "  1. Load: my_outputs_slake_random/baseline_metrics.csv"
    echo "  2. Load: my_outputs_slake_random/bayesian_grounding/*.pkl"
    echo "  3. Compute: c_final = c_UQ × g_BMA × (1 - g_std)"
    echo "  4. Generate: reliability diagrams"
fi

echo ""
echo "=========================================="
echo "✅ Pipeline Complete!"
echo "=========================================="
echo ""
echo "Output files:"
echo "  - LLaVA responses: my_outputs_slake_random/explanations/"
echo "  - Bayesian grounding: my_outputs_slake_random/bayesian_grounding/"
echo "  - Metrics: my_outputs_slake_random/bayesian_metrics.csv"
echo ""
