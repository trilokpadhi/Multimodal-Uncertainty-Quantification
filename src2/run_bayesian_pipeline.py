#!/usr/bin/env python3
"""
Complete pipeline for Bayesian MC Dropout analysis.

This script runs the complete workflow:
1. Generate baseline metrics (predictive entropy, lexical similarity, semantic entropy)
2. Compute accuracy
3. Load all grounding scores (including Bayesian MC Dropout)
4. Merge all results
5. Compute calibrated confidence
6. Apply min-max scaling
7. Save processed results ready for reliability diagram plotting
"""

import sys
import os

# Add src2 directory to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

print("=" * 80)
print("BAYESIAN MC DROPOUT - COMPLETE PIPELINE")
print("=" * 80)

# Step 1: Generate and merge metrics
print("\n" + "=" * 80)
print("STEP 1: Generate Metrics")
print("=" * 80)

from generate_metrics_vqa_bayesian import main as generate_metrics_main
generate_metrics_main()

# Step 2: Process and compute calibrated confidence
print("\n" + "=" * 80)
print("STEP 2: Compute Calibrated Confidence")
print("=" * 80)

from process_bayesian_mc_dropout import main as process_bayesian_main
process_bayesian_main()

print("\n" + "=" * 80)
print("✓ COMPLETE PIPELINE FINISHED!")
print("=" * 80)
print("\nNext steps:")
print("  1. Review: my_outputs_vqa_bayesian_mc_dropout/merged_scaled.csv")
print("  2. Plot reliability diagrams using main_reliability_diagram_final_metric_march12.py")
print("  3. Analyze calibration with temperature scaling")
print("=" * 80)
