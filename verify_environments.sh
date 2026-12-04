#!/bin/bash
# Verify both environments are properly configured

set -e

echo "=========================================="
echo "Environment Verification"
echo "=========================================="
echo ""

# Test llava_test (conda)
echo "Testing llava_test (conda)..."
conda activate llava_test 2>/dev/null || source activate llava_test

echo "✓ Activated llava_test"
echo "  Python: $(python --version 2>&1 | head -1)"
echo "  PyTorch: $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'NOT FOUND')"
echo "  Transformers: $(python -c 'import transformers; print(transformers.__version__)' 2>/dev/null || echo 'NOT FOUND')"
echo "  LLaVA: $(python -c 'import llava; print("OK")' 2>/dev/null || echo 'NOT FOUND')"
echo ""

# Test BayesAdapt .venv
echo "Testing BayesAdapt/.venv (virtualenv)..."
source BayesAdapt/.venv/bin/activate

echo "✓ Activated .venv"
echo "  Python: $(python --version 2>&1 | head -1)"
echo "  PyTorch: $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'NOT FOUND')"
echo "  Transformers: $(python -c 'import transformers; print(transformers.__version__)' 2>/dev/null || echo 'NOT FOUND')"
echo "  BayesAdapt: $(python -c 'from bayesadapt.trainers import Trainer; print("OK")' 2>/dev/null || echo 'NOT FOUND')"
echo "  PEFT: $(python -c 'import peft; print(peft.__version__)' 2>/dev/null || echo 'NOT FOUND')"

deactivate
echo ""

# Check checkpoint
echo "Checking ScalaBL checkpoint..."
CHECKPOINT="BayesAdapt/logs2/Qwen/Qwen3-VL-8B-Instruct/16bit/scalabl/rank8/vlm/seed0/slake/state_dict.pt"
if [ -f "$CHECKPOINT" ]; then
    SIZE=$(du -h "$CHECKPOINT" | cut -f1)
    echo "✓ Found checkpoint: $SIZE"
else
    echo "✗ Checkpoint not found at:"
    echo "  $CHECKPOINT"
fi

echo ""
echo "=========================================="
echo "✅ Verification Complete"
echo "=========================================="
echo ""
echo "Ready to run:"
echo "  ./test_bayesian_grounding.sh       # Test on 5 samples"
echo "  ./run_bayesian_pipeline.sh 100     # Full pipeline"
echo ""
