#!/bin/bash
#
# Calibration Evaluation for Verbalized + Grounding Methods
#
# This script evaluates calibration performance using the exponent calibration method:
#   calibrated_confidence = (verbalized_confidence × grounding_score^(1/T)) + C
#
# It computes ECE (Expected Calibration Error), optimizes T and C parameters,
# and generates reliability diagrams for all combinations.
#
# Usage: bash run_verbalized_calibration_eval.sh

set -e

# Output directory with timestamp
OUTPUT_DIR="verbalized_grounding_evaluation_$(date +%Y%m%d_%H%M%S)"

# Color output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo "================================================================================"
echo "  VERBALIZED + GROUNDING CALIBRATION EVALUATION"
echo "================================================================================"
echo ""
echo "Output Directory: $OUTPUT_DIR"
echo "Time: $(date)"
echo ""
echo "================================================================================"
echo ""

# ============================================================================
# Configuration
# ============================================================================

# Verbalized methods and their output directories
declare -A VERBALIZED_METHODS=(
    ["topk"]="outputs_feb_25/verbalized_outputs_topk/all_results"
    ["self_reflection"]="outputs_feb_25/verbalized_outputs_self_reflection/all_results"
)

# Grounding models
GROUNDING_MODELS=("gdsam" "llama32_11b" "qwen_vl_25_7b" "clip")

# ============================================================================
# Validate Inputs
# ============================================================================

echo "Checking verbalized output directories..."
VALID_METHODS=()
for method in "${!VERBALIZED_METHODS[@]}"; do
    dir="${VERBALIZED_METHODS[$method]}"
    if [ -d "$dir" ]; then
        count=$(ls "$dir"/*.pkl 2>/dev/null | wc -l)
        if [ "$count" -gt 0 ]; then
            echo -e "  ${GREEN}✓${NC} $method: $count files"
            VALID_METHODS+=("$method")
        else
            echo -e "  ${YELLOW}⚠${NC} $method: empty directory (skipping)"
        fi
    else
        echo -e "  ${RED}✗${NC} $method: directory not found (skipping)"
    fi
done
echo ""

if [ ${#VALID_METHODS[@]} -eq 0 ]; then
    echo -e "${RED}ERROR: No valid verbalized outputs found!${NC}"
    exit 1
fi

echo "Checking grounding directories..."
for method in "${VALID_METHODS[@]}"; do
    echo "  Method: $method"
    for grounding in "${GROUNDING_MODELS[@]}"; do
        grounding_dir="outputs_feb_25/verbalized_outputs_${method}_grounded/${grounding}"
        if [ -d "$grounding_dir" ]; then
            count=$(ls "$grounding_dir"/*.pkl 2>/dev/null | wc -l)
            echo -e "    ${GREEN}✓${NC} $grounding: $count files"
        else
            echo -e "    ${RED}✗${NC} $grounding: not found (will skip this combination)"
        fi
    done
done
echo ""

# ============================================================================
# Run Evaluation for Each Combination
# ============================================================================

echo "================================================================================"
echo "  RUNNING CALIBRATION EVALUATION"
echo "================================================================================"
echo ""

mkdir -p "$OUTPUT_DIR"

for method in "${VALID_METHODS[@]}"; do
    verbalized_dir="${VERBALIZED_METHODS[$method]}"
    
    for grounding in "${GROUNDING_MODELS[@]}"; do
        grounding_dir="outputs_feb_25/verbalized_outputs_${method}_grounded/${grounding}"
        
        # Skip if grounding directory doesn't exist
        if [ ! -d "$grounding_dir" ]; then
            echo -e "${YELLOW}⚠ Skipping: ${method} + ${grounding} (grounding directory not found)${NC}"
            continue
        fi
        
        output_subdir="${OUTPUT_DIR}/${method}_${grounding}"
        mkdir -p "$output_subdir"
        
        echo ""
        echo -e "${BLUE}───────────────────────────────────────────────────────────────────────${NC}"
        echo -e "${BLUE}  Evaluating: ${method^^} + ${grounding^^}${NC}"
        echo -e "${BLUE}  Output: ${output_subdir}${NC}"
        echo -e "${BLUE}───────────────────────────────────────────────────────────────────────${NC}"
        echo ""
        
        # Run evaluation
        python src2/evaluate_verbalized_with_grounding.py \
            --verbalized_dirs "$verbalized_dir" \
            --grounding_dirs "$grounding_dir" \
            --output_dir "$output_subdir" \
            --dataset "vqa_random_1000"
        
        echo -e "${GREEN}✓ Completed: ${method} + ${grounding}${NC}"
        echo ""
    done
done

# ============================================================================
# Generate Summary Report
# ============================================================================

echo ""
echo "================================================================================"
echo "  GENERATING SUMMARY REPORT"
echo "================================================================================"
echo ""

# Combine all evaluation_summary.csv files
summary_file="${OUTPUT_DIR}/combined_calibration_summary.csv"
first_file=true

for method in "${VALID_METHODS[@]}"; do
    for grounding in "${GROUNDING_MODELS[@]}"; do
        csv_file="${OUTPUT_DIR}/${method}_${grounding}/evaluation_summary.csv"
        
        if [ -f "$csv_file" ]; then
            if $first_file; then
                cat "$csv_file" > "$summary_file"
                first_file=false
            else
                # Skip header for subsequent files
                tail -n +2 "$csv_file" >> "$summary_file"
            fi
        fi
    done
done

if [ -f "$summary_file" ]; then
    echo "Combined summary saved to: $summary_file"
    echo ""
    echo "Top 10 Best Calibrations (by ECE):"
    echo "───────────────────────────────────────────────────────────────────────"
    head -1 "$summary_file"  # Header
    tail -n +2 "$summary_file" | sort -t',' -k4 -n | head -10
    echo ""
fi

# ============================================================================
# Final Summary
# ============================================================================

echo ""
echo "================================================================================"
echo "  EVALUATION COMPLETE!"
echo "================================================================================"
echo ""
echo "Results saved to: $OUTPUT_DIR/"
echo ""
echo "Generated files:"
echo "  • combined_calibration_summary.csv  - ECE scores for all combinations"
echo "  • {method}_{grounding}/            - Individual results for each combination"
echo "    ├── evaluation_summary.csv       - Detailed metrics"
echo "    └── reliability_*.png            - Reliability diagrams"
echo ""
echo "To view best calibrations:"
echo "  cat $OUTPUT_DIR/combined_calibration_summary.csv | column -t -s, | less -S"
echo ""
echo "To view reliability diagrams:"
echo "  ls $OUTPUT_DIR/*/reliability_*.png"
echo ""
