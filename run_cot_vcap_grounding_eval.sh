#!/bin/bash
#
# Evaluate BOTH CoT and VCAP with Grounding Models
#
# This evaluates:
# - CoT baseline + 3 grounding models (if available)
# - VCAP baseline + 3 grounding models
#
# Usage: bash run_cot_vcap_grounding_eval.sh

set -e

echo "================================================================================"
echo "COT + VCAP + GROUNDING EVALUATION"
echo "================================================================================"
echo ""
echo "This will evaluate:"
echo "  CoT Methods:"
echo "    1. CoT baseline (no grounding)"
echo "    2. CoT + grounding models (if available)"
echo ""
echo "  VCAP Methods:"
echo "    3. VCAP baseline (no grounding)"
echo "    4. VCAP + GDSAM"
echo "    5. VCAP + Llama32 11B"
echo "    6. VCAP + Qwen VL 2.5 7B"
echo ""
echo "Total: Up to 8 ECE scores (depending on available data)"
echo "================================================================================"
echo ""

# Check if CoT grounding exists
if [ -d "outputs_feb_25/baseline_cot_grounded" ]; then
    echo "✓ Found CoT grounding data"
    COT_GROUNDING="outputs_feb_25/baseline_cot_grounded/gdsam outputs_feb_25/baseline_cot_grounded/llama32_11b outputs_feb_25/baseline_cot_grounded/qwen_vl_25_7b"
else
    echo "⚠️  No CoT grounding found - will only evaluate CoT baseline"
    COT_GROUNDING=""
fi

# Configuration
VERBALIZED_DIRS="outputs_feb_25/baseline_cot/all_results outputs_feb_25/vcap/all_results"
GROUNDING_DIRS="$COT_GROUNDING outputs_feb_25/vcap_grounded/gdsam outputs_feb_25/vcap_grounded/llama32_11b outputs_feb_25/vcap_grounded/qwen_vl_25_7b"
OUTPUT_DIR="cot_vcap_evaluation_results_$(date +%Y%m%d_%H%M%S)"

# Build command
CMD="python src2/evaluate_verbalized_with_grounding.py"
CMD="$CMD --verbalized_dirs $VERBALIZED_DIRS"
CMD="$CMD --grounding_dirs $GROUNDING_DIRS"
CMD="$CMD --output_dir $OUTPUT_DIR"
CMD="$CMD --dataset vqa_cot_vcap"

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
echo "Quick view of results:"
cat $OUTPUT_DIR/evaluation_summary.csv
echo ""
echo "View reliability diagrams:"
echo "  ls $OUTPUT_DIR/reliability_*.png"
echo ""
