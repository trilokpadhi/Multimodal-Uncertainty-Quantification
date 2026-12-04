#!/bin/bash
#
# Evaluate LLaVA-Med Baseline CoT on SLAKE with Medical Grounding Models
#
# This evaluates LLaVA-Med CoT outputs with 3 medical grounding models:
# - BioMedCLIP (medical CLIP)
# - Llama 3.2V 11B
# - Med Qwen VL 2B
#
# Usage: bash run_med_slake_eval.sh

set -e

echo "================================================================================"
echo "LLAVA-MED SLAKE + GROUNDING EVALUATION"
echo "================================================================================"
echo ""
echo "This will evaluate:"
echo "  1. LLaVA-Med baseline (no grounding)"
echo "  2. LLaVA-Med + Temperature Scaling"
echo "  3. LLaVA-Med + BioMedCLIP"
echo "  4. LLaVA-Med + Llama32 11B"
echo "  5. LLaVA-Med + Med Qwen VL"
echo ""
echo "Total: 5 ECE scores"
echo "================================================================================"
echo ""

# Check if grounding has been run
if [ ! -d "outputs_feb_25/llava_med_baseline_cot_slake_grounded" ]; then
    echo "⚠️  WARNING: Grounding directory not found!"
    echo "   Please run grounding first:"
    echo "   - bash launch_med_grounding.sh biomedclip configs/grounding_med_cot_biomedclip_slake.yaml 4"
    echo "   - bash launch_med_grounding.sh llama32 configs/grounding_med_cot_llama32_slake.yaml 4"
    echo "   - bash launch_med_grounding.sh qwen configs/grounding_med_cot_qwen_slake.yaml 4"
    echo ""
    read -p "Continue without grounding (will only evaluate baseline)? [y/N] " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
    GROUNDING_DIRS=""
else
    GROUNDING_DIRS="outputs_feb_25/llava_med_baseline_cot_slake_grounded/biomedclip outputs_feb_25/llava_med_baseline_cot_slake_grounded/llama32_11b outputs_feb_25/llava_med_baseline_cot_slake_grounded/med_qwen"
fi

# Configuration
VERBALIZED_DIRS="outputs_feb_25/llava_med_baseline_cot_slake/all_results"
OUTPUT_DIR="med_slake_evaluation_results_$(date +%Y%m%d_%H%M%S)"

# Build command
CMD="python src2/evaluate_verbalized_with_grounding.py"
CMD="$CMD --verbalized_dirs $VERBALIZED_DIRS"
if [ -n "$GROUNDING_DIRS" ]; then
    CMD="$CMD --grounding_dirs $GROUNDING_DIRS"
fi
CMD="$CMD --output_dir $OUTPUT_DIR"
CMD="$CMD --dataset slake_med_cot"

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
