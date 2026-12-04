#!/usr/bin/env python3
"""
Process Bayesian MC Dropout results and compute calibrated confidence.

This script:
1. Loads merged grounding data
2. Processes list columns
3. Computes mean scores per question
4. Computes calibrated confidence: Baseline × MC_Dropout_Mean
5. Applies min-max scaling
6. Saves processed data
"""

import pandas as pd
import numpy as np
import ast
import os
import sys


def safe_eval_list(x):
    """Safely evaluate string representation of list."""
    if pd.isna(x):
        return []
    if isinstance(x, list):
        return x
    try:
        return ast.literal_eval(x)
    except:
        return []


def min_max_scale(series):
    """Min-max scale a series to [0, 1]."""
    min_val = series.min()
    max_val = series.max()
    if max_val - min_val < 1e-9:
        return pd.Series([1.0] * len(series), index=series.index)
    return (series - min_val) / (max_val - min_val)


def safe_mean(x):
    """Safely compute mean, handling both lists and single values."""
    # Check if it's None or a scalar NaN
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    
    # Handle lists and arrays
    if isinstance(x, (list, np.ndarray)):
        if len(x) == 0:
            return np.nan
        return np.mean(x)
    
    # Already a single value
    try:
        return float(x)
    except:
        return np.nan


def convert_binary_to_numeric(val_list):
    """Convert yes/no or text responses to numeric 1/0."""
    if not isinstance(val_list, (list, np.ndarray)):
        # Already a single value
        if isinstance(val_list, (int, float)):
            return float(val_list)
        elif isinstance(val_list, str):
            return 1.0 if 'yes' in val_list.lower() else 0.0
        return 0.0
    
    numeric_list = []
    for val in val_list:
        if isinstance(val, (int, float)):
            numeric_list.append(float(val))
        elif isinstance(val, str):
            # Convert text to binary
            if 'yes' in val.lower():
                numeric_list.append(1.0)
            else:
                numeric_list.append(0.0)
        else:
            numeric_list.append(0.0)
    return numeric_list


def compute_mean_scores(df):
    """Compute mean scores across all responses for each question."""
    
    # Grounding models (may have text or numeric values)
    grounding_cols = [
        'grounding_bayesian_mc_dropout_processed',
        'grounding_grounding_sam_processed',
        'grounding_llama32_11b_processed',
        'grounding_qwen_vl_25_7B_processed',
        'grounding_clip_processed'
    ]
    
    # Baseline confidence metrics (always numeric)
    baseline_cols = [
        'lexical_similarity',
        'num_clusters'
    ]
    
    # Compute means for grounding models (convert text to numeric first)
    for col in grounding_cols:
        if col in df.columns:
            df[f'{col}_mean'] = df[col].apply(
                lambda x: safe_mean(convert_binary_to_numeric(x))
            )
            print(f"  ✓ Computed mean for {col}")
    
    # Compute means for baseline metrics (already numeric)
    for col in baseline_cols + ['accuracy']:
        if col in df.columns:
            df[f'{col}_mean'] = df[col].apply(safe_mean)
            print(f"  ✓ Computed mean for {col}")
    
    return df


def main():
    # Paths
    merged_path = 'my_outputs_vqa_bayesian_mc_dropout/merged.csv'
    output_path = 'my_outputs_vqa_bayesian_mc_dropout/merged_scaled.csv'
    
    print("=" * 80)
    print("Processing Bayesian MC Dropout Results")
    print("=" * 80)
    
    # 1. Load merged data
    print(f"\n[1/6] Loading merged data from {merged_path}...")
    if not os.path.exists(merged_path):
        print(f"ERROR: File not found: {merged_path}")
        print("Please run generate_metrics_vqa_bayesian.py first.")
        sys.exit(1)
    
    df = pd.read_csv(merged_path)
    print(f"  ✓ Loaded {len(df)} questions")
    
    # 2. Process list columns
    print("\n[2/6] Processing list columns...")
    list_columns = [col for col in df.columns if 'grounding_' in col and not col.endswith(('_mean', '_std', '_variance'))]
    list_columns += ['accuracy']
    
    for col in list_columns:
        if col in df.columns:
            df[col] = df[col].apply(safe_eval_list)
    print(f"  ✓ Processed {len(list_columns)} list columns")
    
    # 3. Compute mean scores
    print("\n[3/6] Computing mean scores per question...")
    df = compute_mean_scores(df)
    
    # 4. Compute calibrated confidence
    print("\n[4/6] Computing calibrated confidence...")
    baseline_conf_cols = [
        'lexical_similarity_mean',
        'num_clusters_mean'
    ]
    
    bayesian_col = 'grounding_bayesian_mc_dropout_processed_mean'
    
    if bayesian_col not in df.columns:
        print(f"ERROR: Bayesian MC Dropout column not found: {bayesian_col}")
        sys.exit(1)
    
    for baseline_col in baseline_conf_cols:
        if baseline_col in df.columns:
            calibrated_col = f'calibrated_{baseline_col}_with_bayesian'
            df[calibrated_col] = df[baseline_col] * df[bayesian_col]
            print(f"  ✓ Created {calibrated_col}")
    
    # 5. Min-max scaling
    print("\n[5/6] Applying min-max scaling...")
    cols_to_scale = [
        'lexical_similarity_mean',
        'num_clusters_mean',
        'grounding_bayesian_mc_dropout_processed_mean',
        'grounding_grounding_sam_processed_mean',
        'grounding_llama32_11b_processed_mean',
        'grounding_qwen_vl_25_7B_processed_mean',
        'grounding_clip_processed_mean'
    ]
    
    # Add calibrated columns
    calibrated_cols = [col for col in df.columns if col.startswith('calibrated_')]
    cols_to_scale.extend(calibrated_cols)
    
    # Apply scaling
    scaled_count = 0
    for col in cols_to_scale:
        if col in df.columns:
            scaled_col = f'{col}_min_max_scaled'
            df[scaled_col] = min_max_scale(df[col])
            scaled_count += 1
    print(f"  ✓ Scaled {scaled_count} columns")
    
    # 6. Save processed data
    print(f"\n[6/6] Saving processed data to {output_path}...")
    df.to_csv(output_path, index=False)
    print(f"  ✓ Saved {len(df)} rows")
    
    # Summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    
    print("\n1. Baseline Confidence (before calibration):")
    baseline_scaled = ['lexical_similarity_mean_min_max_scaled', 'num_clusters_mean_min_max_scaled']
    existing_baseline = [col for col in baseline_scaled if col in df.columns]
    if existing_baseline:
        print(df[existing_baseline].describe().to_string())
    
    print("\n2. Bayesian MC Dropout Mean Score:")
    if 'grounding_bayesian_mc_dropout_processed_mean_min_max_scaled' in df.columns:
        stats = df['grounding_bayesian_mc_dropout_processed_mean_min_max_scaled'].describe()
        print(stats.to_string())
    
    print("\n3. Calibrated Confidence (Baseline × Bayesian):")
    calibrated_scaled = [col for col in df.columns if col.startswith('calibrated_') and col.endswith('_min_max_scaled')]
    if calibrated_scaled:
        print(df[calibrated_scaled].describe().to_string())
    
    print("\n4. Accuracy:")
    if 'accuracy_mean' in df.columns:
        print(f"  Mean accuracy: {df['accuracy_mean'].mean():.4f}")
        print(f"  Std accuracy:  {df['accuracy_mean'].std():.4f}")
    
    print("\n" + "=" * 80)
    print("✓ Processing complete!")
    print("=" * 80)
    print(f"\nDataset shape: {df.shape}")
    print(f"\nKey columns for reliability diagrams:")
    print(f"  - Baseline:   lexical_similarity_mean_min_max_scaled")
    print(f"  - Calibrated: calibrated_lexical_similarity_mean_with_bayesian_min_max_scaled")
    print(f"  - Accuracy:   accuracy_mean")
    print("=" * 80)


if __name__ == "__main__":
    main()
