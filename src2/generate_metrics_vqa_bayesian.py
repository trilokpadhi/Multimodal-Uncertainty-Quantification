#!/usr/bin/env python3
"""
Generate metrics for VQA with Bayesian MC Dropout grounding.
This script computes baseline confidence, accuracy, and Bayesian MC Dropout grounding scores.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import all functions from generate_metrics
from generate_metrics import (
    make_dir_if_not_exists,
    get_baseline_results,
    get_accuracy,
    get_grounding,
    merge_baseline_accuracy_grounding
)

def main():
    """
    Generate metrics for VQA dataset with Bayesian MC Dropout grounding.
    
    Steps:
      1) Get Baseline results (predictive_entropy, lexical_similarity, semantic_entropy) [multi-GPU]
      2) Get Accuracy [multi-GPU]
      3) Get Grounding (including Bayesian MC Dropout) [CPU]
      4) Merge all results
    """
    
    # Paths for VQA with Bayesian MC Dropout
    explanation_dir = "/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification/runs_vqa6/llava_vqa_random_1000_temp_05/explanations_2000"
    out_dir = "my_outputs_vqa_bayesian_mc_dropout"
    
    make_dir_if_not_exists(out_dir)
    print(f"\n{'='*80}")
    print(f"VQA Dataset with Bayesian MC Dropout Grounding")
    print(f"{'='*80}")
    print(f"Explanation directory: {explanation_dir}")
    print(f"Output directory: {out_dir}")
    print(f"{'='*80}\n")

    # Step 1: Baseline metrics
    print("\n[STEP 1] Computing baseline metrics...")
    baseline_csv = os.path.join(out_dir, "baseline.csv")
    get_baseline_results(
        explanation_dir,
        baseline_csv,
        max_files=None
    )

    # Step 2: Accuracy
    print("\n[STEP 2] Computing accuracy...")
    accuracy_csv = os.path.join(out_dir, "accuracy.csv")
    get_accuracy(
        explanation_dir,
        accuracy_csv,
        max_files=None,
        add_question_for_accuracy_calculation=False  # VQA doesn't need question in accuracy calculation
    )

    # Step 3: Grounding (including Bayesian MC Dropout)
    print("\n[STEP 3] Loading grounding scores...")
    grounding_info = {
        'bayesian_mc_dropout': {
            'folder': '/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification/runs_vqa6/llava_vqa_random_1000_temp_05/grounding_bayesian_mc_dropout',
            'method': 'bayesian_mc_dropout',
            'score_key': 'grounding_mc_dropout_mean'  # This won't be used but included for clarity
        },
        'grounding_sam': {
            'folder': '/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification/runs_vqa6/llava_vqa_random_1000_temp_05/grounding_with_gdsam',
            'score_key': 'sam_score',
            'score_type': 'continuous'
        },
        'llama32_11b': {
            'folder': '/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification/runs_vqa6/llava_vqa_random_1000_temp_05/grounding_with_llama32_11B',
            'score_key': 'llama_32_response',
            'score_type': 'binary'
        },
        'qwen_vl_25_7B': {
            'folder': '/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification/runs_vqa6/llava_vqa_random_1000_temp_05/grounding_with_qwen_vl_25_7B',
            'score_key': 'qwen_vl_response',
            'score_type': 'binary'
        },
        'clip': {
            'folder': '/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification/runs_vqa6/llava_vqa_random_1000_temp_05/grounding_with_clip',
            'score_key': 'clip_score',
            'score_type': 'continuous'
        }
    }
    
    grounding_csv = os.path.join(out_dir, "grounding.csv")
    get_grounding(grounding_csv, grounding_info)

    # Step 4: Merge all results
    print("\n[STEP 4] Merging all results...")
    merged_csv = os.path.join(out_dir, "merged.csv")
    df_merged = merge_baseline_accuracy_grounding(baseline_csv, accuracy_csv, grounding_csv, merged_csv)
    
    print(f"\n{'='*80}")
    print(f"✓ All steps complete!")
    print(f"{'='*80}")
    print(f"Merged results saved to: {merged_csv}")
    print(f"Total questions processed: {len(df_merged)}")
    print(f"\nColumns in merged data:")
    for col in df_merged.columns:
        print(f"  - {col}")
    print(f"{'='*80}\n")
    
    return df_merged


if __name__ == "__main__":
    main()
