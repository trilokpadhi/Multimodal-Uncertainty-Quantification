#!/bin/bash
#
# Evaluate VCAP Verbalized Confidence with Grounding Models
#
# This evaluates VCAP outputs with 3 grounding models:
# - GDSAM (GroundingDINO + SAM)
# - Llama 3.2V 11B
# - Qwen VL 2.5 7B
#
# Usage: bash run_vcap_grounding_eval.sh

set -e

echo "================================================================================"
echo "VCAP + GROUNDING EVALUATION"
echo "================================================================================"
echo ""
echo "This will evaluate:"
echo "  1. VCAP baseline (no grounding)"
echo "  2. VCAP + Temperature Scaling"
echo "  3. VCAP + GDSAM"
echo "  4. VCAP + Llama32 11B"
echo "  5. VCAP + Qwen VL 2.5 7B"
echo "  6. VCAP + CLIP"
echo ""
echo "Total: 6 ECE scores"
echo "================================================================================"
echo ""

# Configuration
VERBALIZED_DIRS="outputs_feb_25/vcap/all_results"
GROUNDING_DIRS="outputs_feb_25/vcap_grounded/gdsam outputs_feb_25/vcap_grounded/llama32_11b outputs_feb_25/vcap_grounded/qwen_vl_25_7b outputs_feb_25/vcap_grounded/clip"
OUTPUT_DIR="vcap_evaluation_results_$(date +%Y%m%d_%H%M%S)"

# Build command - need to pass all rank directories for verbalized
CMD="python src2/evaluate_verbalized_with_grounding.py"
CMD="$CMD --verbalized_dirs $VERBALIZED_DIRS"
CMD="$CMD --grounding_dirs $GROUNDING_DIRS"
CMD="$CMD --output_dir $OUTPUT_DIR"
CMD="$CMD --dataset vqa_vcap"

echo "Running: $CMD"
echo ""

eval $CMD

echo ""
echo "================================================================================"
echo "✓ EVALUATION COMPLETE!"
echo "================================================================================"
echo ""
echo "Results saved to: $OUTPUT_DIR/"
echo ""
echo "View summary:"
echo "  cat $OUTPUT_DIR/evaluation_summary.csv"
echo ""
echo "View reliability diagrams:"
echo "  ls $OUTPUT_DIR/reliability_*.png"
echo ""
