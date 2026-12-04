#!/bin/bash
#
# Evaluate CoT Verbalized Confidence with Grounding Models
#
# This evaluates CoT outputs with 3 grounding models:
# - GDSAM (GroundingDINO + SAM)
# - Llama 3.2V 11B
# - Qwen VL 2.5 7B
#
# Usage: bash run_cot_grounding_eval.sh

set -e

echo "================================================================================"
echo "COT + GROUNDING EVALUATION"
echo "================================================================================"
echo ""
echo "This will evaluate:"
echo "  1. CoT baseline (no grounding)"
echo "  2. CoT + Temperature Scaling"
echo "  3. CoT + GDSAM"
echo "  4. CoT + Llama32 11B"
echo "  5. CoT + Qwen VL 2.5 7B"
echo "  6. CoT + CLIP"
echo ""
echo "Total: 6 ECE scores"
echo "================================================================================"
echo ""

# Check if grounding has been run
if [ ! -d "outputs_feb_25/baseline_cot_grounded" ]; then
    echo "⚠️  WARNING: Grounding directory not found!"
    echo "   Please run grounding first: bash run_cot_grounding.sh"
    echo ""
    read -p "Continue without grounding (will only evaluate baseline)? [y/N] " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
    GROUNDING_DIRS=""
else
    GROUNDING_DIRS="outputs_feb_25/baseline_cot_grounded/gdsam outputs_feb_25/baseline_cot_grounded/llama32_11b outputs_feb_25/baseline_cot_grounded/qwen_vl_25_7b outputs_feb_25/baseline_cot_grounded/clip"
fi

# Configuration
VERBALIZED_DIRS="outputs_feb_25/baseline_cot/all_results"
OUTPUT_DIR="cot_evaluation_results_$(date +%Y%m%d_%H%M%S)"

# Build command - need to pass all rank directories for verbalized
CMD="python src2/evaluate_verbalized_with_grounding.py"
CMD="$CMD --verbalized_dirs $VERBALIZED_DIRS"
if [ -n "$GROUNDING_DIRS" ]; then
    CMD="$CMD --grounding_dirs $GROUNDING_DIRS"
fi
CMD="$CMD --output_dir $OUTPUT_DIR"
CMD="$CMD --dataset vqa_cot"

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
