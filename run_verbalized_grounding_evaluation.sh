#!/bin/bash
# 
# Unified Pipeline for Evaluating Verbalized Confidence with Grounding-Based Calibration
#
# This script evaluates verbalized prompting methods (CoT, VCAP, Top-K, Self-Reflection)
# combined with grounding models (SAM, Llama32, Qwen) using the exponent calibration method.
#
# Usage: bash run_verbalized_grounding_evaluation.sh

set -e

# ============================================================================
# Configuration
# ============================================================================

# Verbalized prompting result directories (all_results folders)
VERBALIZED_DIRS=(
    "verbalized_outputs_baseline_cot/all_results"
    "verbalized_outputs_vcap/all_results"
    # "verbalized_outputs_topk/all_results"  # Uncomment if you have these
    # "verbalized_outputs_self_reflection/all_results"
)

# Grounding model result directories
GROUNDING_DIRS=(
    "runs_vqa6/llava_vqa_yes_gsam_grounding_random_1000_temp_05/grounding"
    "runs_vqa6/llava_vqa_yes_gsam_grounding_random_1000_temp_05/grounding_with_llama32_11B"
    "runs_vqa6/llava_vqa_yes_gsam_grounding_random_1000_temp_05/grounding_with_qwen_vl"
)

# Output directory for results
OUTPUT_DIR="verbalized_evaluation_results_$(date +%Y%m%d_%H%M%S)"

# Dataset name (for documentation)
DATASET="vqa_random_1000"

# ============================================================================
# Run Pipeline
# ============================================================================

echo "================================================================================"
echo "VERBALIZED + GROUNDING EVALUATION PIPELINE"
echo "================================================================================"
echo ""
echo "Verbalized Methods:"
for dir in "${VERBALIZED_DIRS[@]}"; do
    echo "  • $dir"
done
echo ""
echo "Grounding Models:"
for dir in "${GROUNDING_DIRS[@]}"; do
    echo "  • $dir"
done
echo ""
echo "Output Directory: $OUTPUT_DIR"
echo "================================================================================"
echo ""

# Build command
CMD="python src2/evaluate_verbalized_with_grounding.py"
CMD="$CMD --verbalized_dirs ${VERBALIZED_DIRS[@]}"
CMD="$CMD --grounding_dirs ${GROUNDING_DIRS[@]}"
CMD="$CMD --output_dir $OUTPUT_DIR"
CMD="$CMD --dataset $DATASET"

# Execute
echo "Running command:"
echo "$CMD"
echo ""

eval $CMD

# ============================================================================
# Post-processing
# ============================================================================

echo ""
echo "================================================================================"
echo "EVALUATION COMPLETE!"
echo "================================================================================"
echo ""
echo "Results saved to: $OUTPUT_DIR/"
echo ""
echo "Files generated:"
echo "  • evaluation_summary.csv       - ECE scores for all combinations"
echo "  • reliability_*.png            - Reliability diagrams for each combination"
echo ""
echo "To view results:"
echo "  cat $OUTPUT_DIR/evaluation_summary.csv"
echo ""
echo "To view reliability diagrams:"
echo "  ls $OUTPUT_DIR/reliability_*.png"
echo ""
