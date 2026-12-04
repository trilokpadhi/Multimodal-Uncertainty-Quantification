#!/bin/bash
#
# Run Grounding for CoT (Baseline Chain-of-Thought) outputs
# This runs all 3 grounding models: GDSAM, Llama 3.2 11B, Qwen VL 2.5 7B
#
# Usage: bash run_cot_grounding.sh

set -e

echo "================================================================================"
echo "GROUNDING FOR COT (BASELINE CHAIN-OF-THOUGHT)"
echo "================================================================================"
echo ""
echo "This will run grounding for CoT outputs with 3 models:"
echo "  1. GDSAM (GroundingDINO + SAM)"
echo "  2. Llama 3.2 Vision 11B"
echo "  3. Qwen VL 2.5 7B"
echo ""
echo "Input:  outputs_feb_25/baseline_cot/"
echo "Output: outputs_feb_25/baseline_cot_grounded/"
echo ""
echo "================================================================================"
echo ""

CONFIG="configs/grounding_cot_vqa.yaml"
NUM_GPUS=4

# Check if config exists
if [ ! -f "$CONFIG" ]; then
    echo "✗ ERROR: Config file not found: $CONFIG"
    exit 1
fi

# Check if input directory exists
if [ ! -d "outputs_feb_25/baseline_cot" ]; then
    echo "✗ ERROR: Input directory not found: outputs_feb_25/baseline_cot"
    echo "   Please run CoT experiments first!"
    exit 1
fi

echo "Step 1/3: Running GDSAM grounding..."
echo "────────────────────────────────────────────────────────────────────────────────"
bash launch_grounding.sh gdsam $CONFIG $NUM_GPUS

echo ""
echo "Step 2/3: Running Llama 3.2 11B grounding..."
echo "────────────────────────────────────────────────────────────────────────────────"
bash launch_grounding.sh llama32 $CONFIG $NUM_GPUS

echo ""
echo "Step 3/3: Running Qwen VL 2.5 7B grounding..."
echo "────────────────────────────────────────────────────────────────────────────────"
bash launch_grounding.sh qwen $CONFIG $NUM_GPUS

echo ""
echo "================================================================================"
echo "✓ ALL GROUNDING COMPLETE FOR COT!"
echo "================================================================================"
echo ""
echo "Results saved to:"
echo "  • outputs_feb_25/baseline_cot_grounded/gdsam/"
echo "  • outputs_feb_25/baseline_cot_grounded/llama32_11b/"
echo "  • outputs_feb_25/baseline_cot_grounded/qwen_vl_25_7b/"
echo ""
echo "Next step: Run evaluation to get ECE scores"
echo "  bash run_cot_grounding_eval.sh"
echo ""
