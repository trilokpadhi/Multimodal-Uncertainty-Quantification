#!/bin/bash
# Launch script for GroundingDINO + SAM grounding only

# Usage: bash launch_grounding_gdsam.sh [config_file] [num_gpus]
# Example: bash launch_grounding_gdsam.sh configs/grounding_vcap_vqa.yaml 4

CONFIG_FILE=${1:-"configs/grounding_vcap_vqa.yaml"}
NUM_GPUS=${2:-4}

echo "=================================================="
echo "     GroundingDINO + SAM (GDSAM) Grounding"
echo "=================================================="
echo "Config file: $CONFIG_FILE"
echo "Number of GPUs: $NUM_GPUS"
echo "Start time: $(date)"
echo "=================================================="

# CUDA visible devices
export CUDA_VISIBLE_DEVICES=0,1,2,3

# Launch with torchrun
torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=29510 \
    src2/main_grounding_gdsam.py \
    --config $CONFIG_FILE

if [ $? -eq 0 ]; then
    echo "=================================================="
    echo "✅ GDSAM grounding completed successfully!"
    echo "End time: $(date)"
    echo "=================================================="
else
    echo "=================================================="
    echo "❌ GDSAM grounding failed!"
    echo "End time: $(date)"
    echo "=================================================="
    exit 1
fi
