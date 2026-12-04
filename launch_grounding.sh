#!/bin/bash

# Usage: bash launch_grounding.sh <method> <config_file> <num_gpus>
# Example: bash launch_grounding.sh gdsam configs/grounding_vcap_vqa.yaml 4
# Methods: gdsam, qwen, llama32, clip

METHOD=$1
CONFIG_FILE=${2:-"configs/grounding_vcap_vqa.yaml"}
NUM_GPUS=${3:-4}

if [ -z "$METHOD" ]; then
    echo "Error: Please specify grounding method (gdsam, qwen, llama32, or clip)"
    echo "Usage: bash launch_grounding.sh <method> <config_file> <num_gpus>"
    echo "Example: bash launch_grounding.sh gdsam configs/grounding_vcap_vqa.yaml 4"
    exit 1
fi

# Set port and script based on method to avoid conflicts
case $METHOD in
    gdsam)
        PORT=29510
        SCRIPT="src2.main_grounding_gdsam"
        ;;
    qwen)
        PORT=29511
        SCRIPT="src2.main_grounding_qwen_VL"
        ;;
    llama32)
        PORT=29512
        SCRIPT="src2.main_grounding_llama32"
        ;;
    clip)
        PORT=29513
        SCRIPT="src2.main_grounding_clip"
        ;;
    *)
        echo "Error: Unknown method '$METHOD'. Valid options: gdsam, qwen, llama32, clip"
        exit 1
        ;;
esac

echo "========================================"
echo "Launching Grounding: $METHOD"
echo "Config: $CONFIG_FILE"
echo "GPUs: $NUM_GPUS"
echo "Port: $PORT"
echo "Time: $(date)"
echo "========================================"

torchrun --nproc_per_node=$NUM_GPUS --master_port=$PORT \
    -m $SCRIPT \
    --config $CONFIG_FILE

if [ $? -eq 0 ]; then
    echo "========================================"
    echo "✓ $METHOD grounding completed successfully"
    echo "Time: $(date)"
    echo "========================================"
else
    echo "========================================"
    echo "✗ $METHOD grounding failed!"
    echo "Time: $(date)"
    echo "========================================"
    exit 1
fi
