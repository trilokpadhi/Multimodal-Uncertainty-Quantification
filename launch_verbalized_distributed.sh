#!/bin/bash
# Launch script for distributed verbalized prompting experiments
# Runs on multiple GPUs with data parallelism using config file

# Configuration
CONFIG_FILE="${1:-configs/verbalized_vqa_distributed.yaml}"
NUM_GPUS=4
MASTER_PORT=29500

if [ ! -f "$CONFIG_FILE" ]; then
    echo "❌ Error: Config file not found: $CONFIG_FILE"
    echo "Usage: $0 [config_file.yaml]"
    echo "Example: $0 configs/verbalized_vqa_distributed.yaml"
    exit 1
fi

echo "=================================================="
echo "Distributed Verbalized Prompting Experiment"
echo "=================================================="
echo "Config: $CONFIG_FILE"
echo "GPUs: $NUM_GPUS"
echo "=================================================="
echo ""

# Launch with torchrun
torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=$MASTER_PORT \
    run_all_verbalized_methods_distributed.py \
    --config $CONFIG_FILE

echo ""
echo "=================================================="
echo "✅ Experiment completed!"
echo "=================================================="
echo ""
echo "Results automatically merged by rank 0:"
echo "  - Merged results: <output_dir>/all_results/"
echo "  - Individual ranks: <output_dir>/rank_*/"
echo ""
echo "Check output directory specified in: $CONFIG_FILE"
