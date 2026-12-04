#!/usr/bin/env python3
"""
Compute calibrated confidence scores for ALL grounding baselines.

Methodology:
1. Baseline confidence: lexical_similarity, num_clusters, 1-predictive_entropy, 1-semantic_entropy
2. Grounding confidence: Bayesian MC Dropout (avg of 10 samples), SAM, LLaMA, Qwen, CLIP
3. Final confidence: Baseline × Grounding (element-wise multiplication)
4. Temperature scaling: Applied separately in main_reliability_diagram script

This follows the same approach as generate_metrics.py and main_reliability_diagram_final_metric_march12.py
"""

import pandas as pd
import numpy as np
import os


def min_max_scale(series):
    """Min-max scale a series to [0, 1]."""
    min_val = series.min()
    max_val = series.max()
    if max_val - min_val < 1e-9:
        return pd.Series([1.0] * len(series), index=series.index)
    return (series - min_val) / (max_val - min_val)


def main():
    # Load processed data
    input_path = 'my_outputs_vqa_bayesian_mc_dropout/merged_scaled.csv'
    output_path = 'my_outputs_vqa_bayesian_mc_dropout/merged_scaled_all_baselines.csv'
    
    print("=" * 80)
    print("Computing Calibrated Confidence for ALL Baselines × Grounding Models")
    print("=" * 80)
    
    print(f"\n[1/5] Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    print(f"  ✓ Loaded {len(df)} questions")
    
    # [2/5] Convert uncertainty to confidence
    print("\n[2/5] Converting uncertainty metrics to confidence...")
    
    uncertainty_cols = ['predictive_entropy', 'semantic_entropy']
    for col in uncertainty_cols:
        if col in df.columns:
            # Convert uncertainty to confidence: confidence = 1 - uncertainty
            confidence_col = f'confidence_from_{col}'
            df[confidence_col] = 1 - df[col]
            
            # Min-max scale
            scaled_col = f'{confidence_col}_min_max_scaled'
            df[scaled_col] = min_max_scale(df[confidence_col])
            
            print(f"  ✓ Created {scaled_col}")
        else:
            print(f"  ⚠️  {col} not found in data")
    
    # [3/5] Prepare baseline and grounding columns
    print("\n[3/5] Identifying baseline confidence and grounding models...")
    
    # Baseline confidence columns (these are what we multiply with grounding)
    baseline_conf_cols = {
        'lexical_similarity_mean': 'Lexical Similarity',
        'num_clusters_mean': 'Num Clusters',
    }
    
    # Add entropy-based confidences if they exist
    if 'confidence_from_predictive_entropy_min_max_scaled' in df.columns:
        baseline_conf_cols['confidence_from_predictive_entropy_min_max_scaled'] = 'Confidence from Predictive Entropy'
    if 'confidence_from_semantic_entropy_min_max_scaled' in df.columns:
        baseline_conf_cols['confidence_from_semantic_entropy_min_max_scaled'] = 'Confidence from Semantic Entropy'
    
    print(f"  Baseline confidence metrics: {len(baseline_conf_cols)}")
    for col, name in baseline_conf_cols.items():
        print(f"    • {name}")
    
    # Grounding model columns (these are grounding confidences from different models)
    grounding_cols = {
        'grounding_bayesian_mc_dropout_processed_mean': 'Bayesian MC Dropout',
        'grounding_grounding_sam_processed_mean': 'Grounding SAM',
        'grounding_llama32_11b_processed_mean': 'LLaMA 3.2V 11B',
        'grounding_qwen_vl_25_7B_processed_mean': 'Qwen VL 2.5 7B',
        'grounding_clip_processed_mean': 'CLIP'
    }
    
    print(f"\n  Grounding models: {len(grounding_cols)}")
    for col, name in grounding_cols.items():
        if col in df.columns:
            print(f"    • {name}")
        else:
            print(f"    ⚠️  {name} - not found")
    
    # [4/5] Compute calibrated confidence for each baseline × grounding combination
    print("\n[4/5] Computing calibrated confidence (Baseline × Grounding)...")
    
    total_computed = 0
    missing_count = 0
    
    for baseline_col, baseline_name in baseline_conf_cols.items():
        if baseline_col not in df.columns:
            print(f"  ⚠️  Skipping {baseline_name} - column not found")
            missing_count += 1
            continue
            
        for grounding_col, grounding_name in grounding_cols.items():
            if grounding_col not in df.columns:
                print(f"  ⚠️  Skipping {grounding_name} - column not found")
                missing_count += 1
                continue
            
            # Create short name for calibrated column
            baseline_short = baseline_col.replace('_mean', '').replace('confidence_from_', 'conf_')
            grounding_short = grounding_col.replace('grounding_', '').replace('_processed_mean', '')
            
            # Compute calibrated confidence = baseline × grounding
            calibrated_col_name = f'calibrated_{baseline_short}_with_{grounding_short}'
            df[calibrated_col_name] = df[baseline_col] * df[grounding_col]
            
            # Min-max scale
            scaled_col_name = f'{calibrated_col_name}_min_max_scaled'
            df[scaled_col_name] = min_max_scale(df[calibrated_col_name])
            
            print(f"  ✓ {baseline_name} × {grounding_name}")
            total_computed += 1
    
    print(f"\n  Total: {total_computed} calibrated confidence scores computed")
    if missing_count > 0:
        print(f"  Warning: {missing_count} combinations skipped due to missing columns")
    
    # [5/5] Save results
    print(f"\n[5/5] Saving results to {output_path}...")
    df.to_csv(output_path, index=False)
    print(f"  ✓ Saved {len(df)} rows with {len(df.columns)} columns")
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY: What You Have Now")
    print("=" * 80)
    
    print("\n📊 BASELINE CONFIDENCE (before grounding):")
    for baseline_col, baseline_name in baseline_conf_cols.items():
        scaled_col = f'{baseline_col}_min_max_scaled' if not baseline_col.endswith('_min_max_scaled') else baseline_col
        if scaled_col in df.columns:
            mean_val = df[scaled_col].mean()
            std_val = df[scaled_col].std()
            print(f"  • {baseline_name:35s} | Mean: {mean_val:.4f} | Std: {std_val:.4f}")
    
    print("\n🎯 GROUNDING CONFIDENCE (standalone):")
    for grounding_col, grounding_name in grounding_cols.items():
        scaled_col = f'{grounding_col}_min_max_scaled'
        if scaled_col in df.columns:
            mean_val = df[scaled_col].mean()
            std_val = df[scaled_col].std()
            print(f"  • {grounding_name:35s} | Mean: {mean_val:.4f} | Std: {std_val:.4f}")
    
    print("\n⭐ CALIBRATED CONFIDENCE (Baseline × Grounding):")
    calibrated_cols = sorted([col for col in df.columns if col.startswith('calibrated_') and col.endswith('_min_max_scaled')])
    print(f"  Total: {len(calibrated_cols)} calibrated confidence scores")
    print(f"\n  Key columns for reliability diagrams:")
    
    # Show Bayesian MC Dropout combinations (your main results)
    bayesian_calibrated = [col for col in calibrated_cols if 'bayesian' in col]
    if bayesian_calibrated:
        print(f"\n  With Bayesian MC Dropout (your method):")
        for col in bayesian_calibrated:
            mean_val = df[col].mean()
            print(f"    - {col:70s} | Mean: {mean_val:.4f}")
    
    print("\n" + "=" * 80)
    print("✓ All confidence scores computed!")
    print("=" * 80)
    
    print("\n📝 NEXT STEPS:")
    print("  1. Use these columns in main_reliability_diagram_final_metric_march12.py")
    print("  2. Apply temperature scaling calibration (done in that script)")
    print("  3. Compare ECE across different methods")
    print("  4. Show Bayesian MC Dropout improves calibration!")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
