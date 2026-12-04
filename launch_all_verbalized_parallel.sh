#!/bin/bash
# Launch all 4 verbalized baselines in parallel
# Each method runs on a dedicated GPU with all 1000 samples

echo "=================================================="
echo "Launching All 4 Verbalized Baselines in Parallel"
echo "=================================================="
echo "GPU 0: Baseline CoT"
echo "GPU 1: Top-K"
echo "GPU 2: VCAP"
echo "GPU 3: Self-Reflection"
echo "=================================================="
echo ""

# Launch each method on a specific GPU in background
CUDA_VISIBLE_DEVICES=0 python run_all_verbalized_methods_distributed.py \
    --config configs/verbalized_vqa_baseline_cot.yaml &
PID_COT=$!

CUDA_VISIBLE_DEVICES=1 python run_all_verbalized_methods_distributed.py \
    --config configs/verbalized_vqa_topk.yaml &
PID_TOPK=$!

CUDA_VISIBLE_DEVICES=2 python run_all_verbalized_methods_distributed.py \
    --config configs/verbalized_vqa_vcap.yaml &
PID_VCAP=$!

CUDA_VISIBLE_DEVICES=3 python run_all_verbalized_methods_distributed.py \
    --config configs/verbalized_vqa_self_reflection.yaml &
PID_REFL=$!

echo "Jobs launched:"
echo "  Baseline CoT: PID $PID_COT (GPU 0)"
echo "  Top-K: PID $PID_TOPK (GPU 1)"
echo "  VCAP: PID $PID_VCAP (GPU 2)"
echo "  Self-Reflection: PID $PID_REFL (GPU 3)"
echo ""
echo "Waiting for all methods to complete..."

# Wait for all jobs to complete
wait $PID_COT
echo "✅ Baseline CoT completed"

wait $PID_TOPK
echo "✅ Top-K completed"

wait $PID_VCAP
echo "✅ VCAP completed"

wait $PID_REFL
echo "✅ Self-Reflection completed"

echo ""
echo "=================================================="
echo "All Methods Completed!"
echo "=================================================="
echo "Results saved in:"
echo "  - verbalized_outputs_baseline_cot/"
echo "  - verbalized_outputs_topk/"
echo "  - verbalized_outputs_vcap/"
echo "  - verbalized_outputs_self_reflection/"
