#!/bin/bash
# Launch script for Bayesian Grounding with MC Dropout (distributed)

# Usage: ./launch_bayesian_grounding_distributed.sh [config_file] [num_gpus]
# Example: ./launch_bayesian_grounding_distributed.sh configs/bayesian_grounding_vqa.yaml 4

CONFIG_FILE=${1:-"configs/bayesian_grounding_vqa.yaml"}
NUM_GPUS=${2:-4}

echo "=================================================="
echo "Bayesian Grounding with MC Dropout"
echo "=================================================="
echo "Config file: $CONFIG_FILE"
echo "Number of GPUs: $NUM_GPUS"
echo "Method: Monte Carlo Dropout"
echo "=================================================="

# CUDA visible devices (0,1,2,3 for 4 GPUs)
export CUDA_VISIBLE_DEVICES=0,1,2,3

# Launch with torchrun for distributed processing
torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=29501 \
    src2/main_grounding_bayesian_mc_dropout.py \
    --config $CONFIG_FILE

echo "=================================================="
echo "Bayesian grounding completed!"
echo "=================================================="
