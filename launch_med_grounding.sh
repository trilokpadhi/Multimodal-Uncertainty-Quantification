#!/bin/bash

# Usage: bash launch_med_grounding.sh <method> <config_file> <num_gpus>
# Example: bash launch_med_grounding.sh biomedclip configs/grounding_med_cot_biomedclip_slake.yaml 4
# Methods: biomedclip, llama32, qwen

METHOD=$1
CONFIG_FILE=${2:-"configs/grounding_med_cot_biomedclip_slake.yaml"}
NUM_GPUS=${3:-4}

if [ -z "$METHOD" ]; then
    echo "Error: Please specify grounding method (biomedclip, llama32, or qwen)"
    echo "Usage: bash launch_med_grounding.sh <method> <config_file> <num_gpus>"
    echo "Example: bash launch_med_grounding.sh biomedclip configs/grounding_med_cot_biomedclip_slake.yaml 4"
    exit 1
fi

# Set port and script based on method to avoid conflicts
case $METHOD in
    biomedclip)
        PORT=29514
        SCRIPT="src2.med.main_grounding_biomedclip_med"
        ;;
    llama32)
        PORT=29515
        SCRIPT="src2.main_grounding_llama32"  # Reuse existing Llama32 script
        ;;
    qwen)
        PORT=29516
        SCRIPT="src2.med.main_grounding_qwen_VL_med"
        ;;
    *)
        echo "Error: Unknown method '$METHOD'. Valid options: biomedclip, llama32, qwen"
        exit 1
        ;;
esac

echo "========================================"
echo "Launching Med Grounding: $METHOD"
echo "Config: $CONFIG_FILE"
echo "GPUs: $NUM_GPUS"
echo "Port: $PORT"
echo "Time: $(date)"
echo "========================================"

# Activate llava-med conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate llava-med

# Run with torchrun for distributed processing
torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=$PORT \
    -m $SCRIPT \
    --config $CONFIG_FILE

echo ""
echo "========================================"
echo "✓ Med Grounding Complete: $METHOD"
echo "========================================"
