#!/bin/bash
# Merge distributed results from all ranks into one directory

if [ -z "$1" ]; then
    echo "Usage: ./merge_distributed_results.sh <output_dir>"
    echo "Example: ./merge_distributed_results.sh ./verbalized_outputs_distributed"
    exit 1
fi

OUTPUT_DIR=$1
MERGED_DIR="${OUTPUT_DIR}/all_results"

echo "=================================================="
echo "Merging Distributed Results"
echo "=================================================="
echo "Source: $OUTPUT_DIR/rank_*/"
echo "Target: $MERGED_DIR"
echo ""

# Create merged directory
mkdir -p $MERGED_DIR

# Count ranks
NUM_RANKS=$(find $OUTPUT_DIR -maxdepth 1 -type d -name "rank_*" | wc -l)

if [ $NUM_RANKS -eq 0 ]; then
    echo "❌ Error: No rank directories found in $OUTPUT_DIR"
    exit 1
fi

echo "Found $NUM_RANKS rank directories"
echo ""

# Copy files from each rank
TOTAL_FILES=0
for rank_dir in $OUTPUT_DIR/rank_*/; do
    rank_name=$(basename $rank_dir)
    num_files=$(find $rank_dir -name "*.pkl" | wc -l)
    
    if [ $num_files -gt 0 ]; then
        echo "  $rank_name: $num_files files"
        cp $rank_dir/*.pkl $MERGED_DIR/ 2>/dev/null
        TOTAL_FILES=$((TOTAL_FILES + num_files))
    fi
done

echo ""
echo "=================================================="
echo "✅ Merge completed!"
echo "=================================================="
echo "Total files merged: $TOTAL_FILES"
echo "Merged directory: $MERGED_DIR"
echo ""
echo "To verify:"
echo "  ls -l $MERGED_DIR | wc -l"
echo ""
echo "To analyze results:"
echo "  python evaluate_verbalized_calibration.py --results_dir $MERGED_DIR"
