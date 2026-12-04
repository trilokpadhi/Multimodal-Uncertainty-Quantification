#!/usr/bin/env python3
"""
Unified Pipeline for Evaluating Verbalized Confidence with Grounding-Based Calibration

This script:
1. Loads verbalized confidence scores (CoT, VCAP, Top-K, Self-Reflection)
2. Loads grounding scores (SAM, Llama32, Qwen)
3. Computes baseline ECE for each verbalized method
4. Applies exponent calibration: calibrated = baseline × grounding^(1/T) + C
5. Optimizes T and C to minimize ECE on calibration set
6. Evaluates on test set and generates reliability diagrams

Usage:
    python src2/evaluate_verbalized_with_grounding.py \
        --verbalized_dirs verbalized_outputs_baseline_cot/all_results verbalized_outputs_vcap/all_results \
        --grounding_dirs runs_vqa6/llava_vqa_grounding/grounding_with_llama32_11B runs_vqa6/llava_vqa_grounding/grounding_with_qwen_vl runs_vqa6/llava_vqa_grounding/grounding_with_sam \
        --output_dir verbalized_evaluation_results \
        --dataset vqa_random_1000
"""

import os
import sys
import pickle
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
import re
import json

###########################
# 1. Utility Functions
###########################

def compute_ece(confidences, accuracies, n_bins=10):
    """Compute Expected Calibration Error (ECE)."""
    confidences = np.array(confidences)
    accuracies = np.array(accuracies)
    bins = np.linspace(0, 1, n_bins + 1)

    ece = 0.0
    for i in range(n_bins):
        in_bin = (confidences >= bins[i]) & (confidences < bins[i + 1])
        bin_size = np.sum(in_bin)
        if bin_size > 0:
            bin_acc = np.mean(accuracies[in_bin])
            bin_conf = np.mean(confidences[in_bin])
            ece += (bin_size / len(confidences)) * abs(bin_acc - bin_conf)
    return ece


def min_max_scale(arr):
    """Min-max scale array to [0, 1]."""
    arr = np.array(arr, dtype=float)
    mn, mx = arr.min(), arr.max()
    rng = mx - mn
    if rng < 1e-9:
        return np.ones_like(arr)
    return (arr - mn) / rng


def exponent_calibration_with_c(conf, gr_score, T, C):
    """
    Apply exponent calibration: new_conf = (conf * (gr_score^(1/T))) + C
    """
    new_conf = conf * (gr_score ** (1.0 / T)) + C
    return np.clip(new_conf, 0.0, 1.0)


def find_best_exponent_TC(calib_conf, calib_gr, calib_acc, T_candidates, C_candidates):
    """
    Find best (T, C) by minimizing ECE on calibration set.
    """
    best_T = None
    best_C = None
    lowest_ece = float('inf')

    for T in T_candidates:
        for C in C_candidates:
            temp_conf = exponent_calibration_with_c(calib_conf, calib_gr, T, C)
            ece_val = compute_ece(temp_conf, calib_acc)
            if ece_val < lowest_ece:
                lowest_ece = ece_val
                best_T = T
                best_C = C
    
    return best_T, best_C, lowest_ece


def temperature_scaling(conf, T):
    """
    Apply temperature scaling to confidence scores.
    
    Temperature scaling transforms confidences using:
        logit = log(p / (1-p))
        new_logit = logit / T
        new_conf = sigmoid(new_logit) = 1 / (1 + exp(-new_logit))
    
    For numerical stability, we clip confidences away from 0 and 1.
    """
    # Clip to avoid log(0) or division by zero
    conf_clipped = np.clip(conf, 1e-7, 1 - 1e-7)
    
    # Convert to logits
    logits = np.log(conf_clipped / (1 - conf_clipped))
    
    # Scale by temperature
    scaled_logits = logits / T
    
    # Convert back to probabilities using sigmoid
    calibrated_conf = 1.0 / (1.0 + np.exp(-scaled_logits))
    
    return np.clip(calibrated_conf, 0.0, 1.0)


def find_best_temperature(calib_conf, calib_acc, T_candidates):
    """
    Find best temperature T by minimizing ECE on calibration set.
    
    Returns: (best_T, lowest_ece)
    """
    best_T = None
    lowest_ece = float('inf')
    
    for T in T_candidates:
        temp_conf = temperature_scaling(calib_conf, T)
        ece_val = compute_ece(temp_conf, calib_acc)
        if ece_val < lowest_ece:
            lowest_ece = ece_val
            best_T = T
    
    return best_T, lowest_ece


def plot_reliability_diagram(df, confidence_cols, correctness_col, 
                              nbins=10, plot_title='Reliability Diagram', 
                              save_path=None):
    """
    Plot multiple calibration curves on the same plot.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = sns.color_palette('husl', len(confidence_cols))

    for i, confidence_col in enumerate(confidence_cols):
        confidences = df[confidence_col].values
        correctness = df[correctness_col].values

        # Binning
        bins = np.linspace(0, 1, nbins + 1)
        bin_indices = np.digitize(confidences, bins) - 1

        bin_conf_sums = np.zeros(nbins, dtype=float)
        bin_acc_sums = np.zeros(nbins, dtype=float)
        bin_counts = np.zeros(nbins, dtype=int)

        for j in range(len(confidences)):
            b = bin_indices[j]
            if 0 <= b < nbins:
                bin_conf_sums[b] += confidences[j]
                bin_acc_sums[b] += correctness[j]
                bin_counts[b] += 1

        # Compute bin-wise means and ECE
        bin_conf_means = []
        bin_acc_means = []
        for b in range(nbins):
            if bin_counts[b] > 0:
                mean_conf = bin_conf_sums[b] / bin_counts[b]
                mean_acc = bin_acc_sums[b] / bin_counts[b]
                bin_conf_means.append(mean_conf)
                bin_acc_means.append(mean_acc)

        total = float(len(confidences))
        ece = 0.0
        for b in range(nbins):
            if bin_counts[b] > 0:
                mean_conf_b = bin_conf_sums[b] / bin_counts[b]
                mean_acc_b = bin_acc_sums[b] / bin_counts[b]
                fraction_b = bin_counts[b] / total
                ece += fraction_b * abs(mean_acc_b - mean_conf_b)

        # Clean label
        display_label = confidence_col.replace('_', ' ').title()
        if 'calibrated' in display_label.lower():
            display_label = display_label.replace('Calibrated ', '')
        
        ax.plot(
            bin_conf_means, bin_acc_means,
            marker='o', linestyle='-', color=colors[i],
            label=f'{display_label} (ECE={ece:.3f})',
            linewidth=2, markersize=6
        )
        
        ax.fill_between(bin_conf_means, bin_acc_means, bin_conf_means, 
                        color=colors[i], alpha=0.1, zorder=1)

    # Perfect calibration line
    ax.plot([0, 1], [0, 1], '--', color='black', linewidth=2, label='Perfect Calibration')

    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_xlabel('Confidence', fontsize=16, fontweight='bold')
    ax.set_ylabel('Accuracy', fontsize=16, fontweight='bold')
    ax.set_title(plot_title, fontsize=18, fontweight='bold')
    ax.legend(loc='best', fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved: {save_path}")
        plt.close(fig)
    else:
        plt.show()


###########################
# 2. Data Loading
###########################

def load_verbalized_results(results_dir, method_name):
    """
    Load verbalized prompting results from pickle files.
    
    Returns: DataFrame with columns [question_id, verbalized_confidence, parsed_answer, ground_truth]
    """
    print(f"\n[Loading] {method_name} from {results_dir}")
    
    if not os.path.exists(results_dir):
        print(f"  ✗ Directory not found: {results_dir}")
        return None
    
    pkl_files = sorted([f for f in os.listdir(results_dir) if f.endswith('.pkl')])
    
    if len(pkl_files) == 0:
        print(f"  ✗ No pickle files found in {results_dir}")
        return None
    
    data = []
    parsing_success_count = 0
    
    # Track skipped files for debugging
    skip_reasons = {
        'pickle_error': 0,
        'no_qid': 0,
        'no_answer': 0,
        'no_response_0': 0,
        'invalid_confidence': 0
    }
    
    for pkl_file in tqdm(pkl_files, desc=f"  Loading {method_name}"):
        pkl_path = os.path.join(results_dir, pkl_file)
        
        try:
            # Load with a custom unpickler that handles PIL image errors
            import io
            class IgnorePILUnpickler(pickle.Unpickler):
                def find_class(self, module, name):
                    # If it's a PIL Image class causing issues, return a dummy
                    if module == 'PIL.Image' and name == 'Image':
                        # Return the actual PIL Image class
                        from PIL import Image
                        return Image.Image
                    return super().find_class(module, name)
            
            with open(pkl_path, 'rb') as f:
                try:
                    sample = IgnorePILUnpickler(f).load()
                except Exception as pil_error:
                    # If custom unpickler fails, try regular pickle
                    f.seek(0)
                    sample = pickle.load(f)
            
            # Extract question ID (handle both VQA 'question_ids' and SLAKE 'qids')
            question_id = sample.get('qids', sample.get('question_ids', [None]))[0]
            if question_id is None:
                skip_reasons['no_qid'] += 1
                continue
            
            # Extract ground truth answer
            ground_truth = sample.get('answers', [None])[0]
            if ground_truth is None:
                skip_reasons['no_answer'] += 1
                continue
            
            # Extract verbalized confidence and answer from response_0
            if 'response_0' not in sample:
                skip_reasons['no_response_0'] += 1
                continue
            
            response = sample['response_0']
            verbalized_confidence = response.get('verbalized_confidence', -1.0)
            parsed_answer = response.get('parsed_answer', '')
            parsing_successful = response.get('parsing_successful', False)
            
            # Skip if confidence is None or invalid
            if verbalized_confidence is None or (isinstance(verbalized_confidence, (int, float)) and verbalized_confidence < 0):
                skip_reasons['invalid_confidence'] += 1
                continue
            
            if parsing_successful:
                parsing_success_count += 1
            
            data.append({
                'question_id': str(question_id),
                'verbalized_confidence': verbalized_confidence,
                'parsed_answer': str(parsed_answer).lower().strip(),
                'ground_truth': str(ground_truth).lower().strip(),
                'parsing_successful': parsing_successful
            })
            
        except Exception as e:
            skip_reasons['pickle_error'] += 1
            # print(f"  ⚠️  Error loading {pkl_file}: {e}")
            continue
    
    # Print skip statistics
    if sum(skip_reasons.values()) > 0:
        print(f"  ⚠️  Skipped {sum(skip_reasons.values())} files:")
        for reason, count in skip_reasons.items():
            if count > 0:
                print(f"     - {reason}: {count}")
    
    if len(data) == 0:
        print(f"  ✗ No valid data extracted")
        return None
    
    df = pd.DataFrame(data)
    
    # Compute accuracy
    df['accuracy'] = df.apply(lambda row: 1 if row['parsed_answer'] == row['ground_truth'] else 0, axis=1)
    
    print(f"  ✓ Loaded {len(df)} questions")
    print(f"  ✓ Parsing success rate: {parsing_success_count}/{len(df)} ({100*parsing_success_count/len(df):.1f}%)")
    print(f"  ✓ Mean confidence: {df['verbalized_confidence'].mean():.3f}")
    print(f"  ✓ Accuracy: {df['accuracy'].mean():.3f}")
    
    return df


def load_grounding_results(grounding_dir, grounding_name):
    """
    Load grounding scores from pickle files.
    
    Returns: DataFrame with columns [question_id, grounding_score]
    """
    print(f"\n[Loading] {grounding_name} from {grounding_dir}")
    
    if not os.path.exists(grounding_dir):
        print(f"  ✗ Directory not found: {grounding_dir}")
        return None
    
    pkl_files = sorted([f for f in os.listdir(grounding_dir) if f.endswith('.pkl')])
    
    if len(pkl_files) == 0:
        print(f"  ✗ No pickle files found in {grounding_dir}")
        return None
    
    data = []
    
    for pkl_file in tqdm(pkl_files, desc=f"  Loading {grounding_name}"):
        pkl_path = os.path.join(grounding_dir, pkl_file)
        
        try:
            with open(pkl_path, 'rb') as f:
                sample = pickle.load(f)
            
            # Extract question ID
            question_id = sample.get('question_id', None)
            if question_id is None:
                # Try to extract from filename
                # For SLAKE: clipscore_slake_test_0_0.pkl → slake_test_0_0
                # For VQA: clipscore_262148000642.pkl → 262148000642
                match = re.search(r'(slake_test_\d+_\d+)\.pkl$', pkl_file)
                if match:
                    question_id = match.group(1)
                else:
                    # Fallback to extracting just the number at the end
                    match = re.search(r'_(\d+)\.pkl$', pkl_file)
                    if match:
                        question_id = match.group(1)
                    else:
                        continue
            
            # Extract grounding score from response_0
            if 'response_0' not in sample:
                continue
            
            response = sample['response_0']
            
            # Try different grounding score keys
            grounding_score = None
            for key in ['grounding_sam_score', 'grounding_llama32_score', 'grounding_qwen_score',
                       'biomedclip_score', 'clip_score', 'llama_32_response', 'qwen_vl_response',
                       'grounding_score', 'score',
                       'grounding_with_gd_sam_score', 'grounding_with_gd_score']:  # Added for GDSAM format
                if key in response:
                    grounding_score = response[key]
                    break
            
            if grounding_score is None:
                continue
            
            # Convert binary responses to scores
            if isinstance(grounding_score, str):
                grounding_score_clean = grounding_score.lower().strip()
                # Remove trailing tokens from model responses
                grounding_score_clean = grounding_score_clean.replace('<|eot_id|>', '').replace('<|im_end|>', '').strip()
                
                # Simple substring matching (order matters - check "not sure" before "no")
                if 'not sure' in grounding_score_clean or 'not possible' in grounding_score_clean or 'uncertain' in grounding_score_clean:
                    grounding_score = 0.0
                elif 'yes' in grounding_score_clean or 'true' in grounding_score_clean:
                    grounding_score = 1.0
                elif 'no' in grounding_score_clean or 'false' in grounding_score_clean:
                    grounding_score = 0.0
                else:
                    continue
            
            grounding_score = float(grounding_score)
            
            data.append({
                'question_id': str(question_id),
                'grounding_score': grounding_score
            })
            
        except Exception as e:
            print(f"  ⚠️  Error loading {pkl_file}: {e}")
            continue
    
    if len(data) == 0:
        print(f"  ✗ No valid data extracted")
        return None
    
    df = pd.DataFrame(data)
    
    print(f"  ✓ Loaded {len(df)} questions")
    print(f"  ✓ Mean grounding score: {df['grounding_score'].mean():.3f}")
    print(f"  ✓ Min/Max: {df['grounding_score'].min():.3f} / {df['grounding_score'].max():.3f}")
    
    return df


###########################
# 3. Main Evaluation Pipeline
###########################

def evaluate_verbalized_with_grounding(args):
    """
    Main evaluation pipeline.
    """
    print("=" * 80)
    print("VERBALIZED CONFIDENCE + GROUNDING CALIBRATION PIPELINE")
    print("=" * 80)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # ==============================
    # Step 1: Load Verbalized Results
    # ==============================
    print("\n" + "=" * 80)
    print("STEP 1: LOAD VERBALIZED CONFIDENCE SCORES")
    print("=" * 80)
    
    verbalized_methods = {}
    for vdir in args.verbalized_dirs:
        # Infer method name from directory
        method_name = Path(vdir).parent.name.replace('verbalized_outputs_', '').replace('_', ' ').title()
        if 'all_results' in vdir:
            method_name = Path(vdir).parent.name.replace('verbalized_outputs_', '').replace('_', ' ').title()
        
        df = load_verbalized_results(vdir, method_name)
        if df is not None:
            verbalized_methods[method_name] = df
    
    if len(verbalized_methods) == 0:
        print("\n✗ ERROR: No verbalized methods loaded successfully!")
        return
    
    print(f"\n✓ Loaded {len(verbalized_methods)} verbalized methods:")
    for name in verbalized_methods.keys():
        print(f"  • {name}")
    
    # ==============================
    # Step 2: Load Grounding Results
    # ==============================
    print("\n" + "=" * 80)
    print("STEP 2: LOAD GROUNDING SCORES")
    print("=" * 80)
    
    grounding_models = {}
    for gdir in args.grounding_dirs:
        # Infer grounding name from directory
        if 'biomedclip' in gdir.lower():
            gname = 'BioMedCLIP'
        elif 'llama32' in gdir.lower():
            gname = 'Llama32 11B'
        elif 'med_qwen' in gdir.lower():
            gname = 'Med Qwen VL'
        elif 'qwen' in gdir.lower():
            gname = 'Qwen VL'
        elif 'sam' in gdir.lower() or 'gdsam' in gdir.lower():
            gname = 'SAM'
        elif 'clip' in gdir.lower():
            gname = 'CLIP'
        elif 'gemini' in gdir.lower():
            gname = 'Gemini'
        else:
            gname = Path(gdir).name
        
        df = load_grounding_results(gdir, gname)
        if df is not None:
            grounding_models[gname] = df
    
    if len(grounding_models) == 0:
        print("\n✗ ERROR: No grounding models loaded successfully!")
        return
    
    print(f"\n✓ Loaded {len(grounding_models)} grounding models:")
    for name in grounding_models.keys():
        print(f"  • {name}")
    
    # ==============================
    # Step 3: Merge Data
    # ==============================
    print("\n" + "=" * 80)
    print("STEP 3: MERGE VERBALIZED + GROUNDING DATA")
    print("=" * 80)
    
    merged_data = {}
    
    for vname, vdf in verbalized_methods.items():
        for gname, gdf in grounding_models.items():
            # Merge on question_id
            merged = pd.merge(vdf, gdf, on='question_id', how='inner')
            
            if len(merged) == 0:
                print(f"  ⚠️  No common questions between {vname} and {gname}")
                continue
            
            # Min-max scale scores
            merged['verbalized_confidence_scaled'] = min_max_scale(merged['verbalized_confidence'].values)
            merged['grounding_score_scaled'] = min_max_scale(merged['grounding_score'].values)
            
            key = f"{vname} + {gname}"
            merged_data[key] = merged
            
            print(f"  ✓ {key}: {len(merged)} questions")
    
    if len(merged_data) == 0:
        print("\n✗ ERROR: No successful merges!")
        return
    
    # ==============================
    # Step 4: Calibration & Evaluation
    # ==============================
    print("\n" + "=" * 80)
    print("STEP 4: CALIBRATION & EVALUATION")
    print("=" * 80)
    
    # Parameter candidates
    T_candidates = np.linspace(0.1, 10, 500)
    C_candidates = np.linspace(0, 0.5, 51)
    
    results_summary = []
    
    # For each verbalized method
    for vname in verbalized_methods.keys():
        print(f"\n{'=' * 80}")
        print(f"EVALUATING: {vname}")
        print(f"{'=' * 80}")
        
        # Baseline ECE (no grounding)
        vdf = verbalized_methods[vname]
        baseline_ece = compute_ece(vdf['verbalized_confidence'].values, vdf['accuracy'].values)
        
        print(f"\n  Baseline ECE (no grounding): {baseline_ece:.4f}")
        
        results_summary.append({
            'Verbalized_Method': vname,
            'Grounding_Model': 'None (Baseline)',
            'ECE': baseline_ece,
            'Best_T': None,
            'Best_C': None,
            'N_Questions': len(vdf)
        })
        
        # Temperature Scaling Baseline
        print(f"\n  Temperature Scaling (no grounding):")
        print(f"  {'─' * 60}")
        
        # Split into calibration (20%) and evaluation (80%)
        vdf_calib = vdf.sample(frac=0.2, random_state=42)
        vdf_eval = vdf.drop(vdf_calib.index).copy()
        
        # Find best temperature
        best_T_temp, calib_ece_temp = find_best_temperature(
            vdf_calib['verbalized_confidence'].values,
            vdf_calib['accuracy'].values,
            T_candidates
        )
        
        print(f"    Best T={best_T_temp:.3f} (calib ECE={calib_ece_temp:.4f})")
        
        # Apply temperature scaling to evaluation set
        vdf_eval['temp_scaled_confidence'] = temperature_scaling(
            vdf_eval['verbalized_confidence'].values,
            best_T_temp
        )
        
        # Evaluate
        eval_ece_temp = compute_ece(vdf_eval['temp_scaled_confidence'].values, vdf_eval['accuracy'].values)
        print(f"    Eval ECE: {eval_ece_temp:.4f}")
        if baseline_ece > 0:
            print(f"    Improvement: {baseline_ece - eval_ece_temp:.4f} ({100*(baseline_ece - eval_ece_temp)/baseline_ece:.1f}%)")
        else:
            print(f"    Improvement: {baseline_ece - eval_ece_temp:.4f} (N/A - baseline ECE is 0)")
        
        results_summary.append({
            'Verbalized_Method': vname,
            'Grounding_Model': 'Temperature Scaling',
            'ECE': eval_ece_temp,
            'Best_T': best_T_temp,
            'Best_C': None,
            'N_Questions': len(vdf_eval)
        })
        
        # Plot reliability diagram for temperature scaling
        plot_cols_temp = ['verbalized_confidence', 'temp_scaled_confidence']
        plot_title_temp = f"{vname} Temperature Scaling"
        save_path_temp = os.path.join(args.output_dir, f"reliability_{vname.replace(' ', '_')}_TempScaling.png")
        
        plot_reliability_diagram(
            vdf_eval,
            confidence_cols=plot_cols_temp,
            correctness_col='accuracy',
            nbins=10,
            plot_title=plot_title_temp,
            save_path=save_path_temp
        )
        
        # For each grounding model
        for gname in grounding_models.keys():
            key = f"{vname} + {gname}"
            
            if key not in merged_data:
                continue
            
            df = merged_data[key]
            
            print(f"\n  With Grounding: {gname}")
            print(f"  {'─' * 60}")
            
            # Split into calibration (20%) and evaluation (80%)
            df_calib = df.sample(frac=0.2, random_state=42)
            df_eval = df.drop(df_calib.index).copy()
            
            # Find best T and C
            best_T, best_C, calib_ece = find_best_exponent_TC(
                df_calib['verbalized_confidence_scaled'].values,
                df_calib['grounding_score_scaled'].values,
                df_calib['accuracy'].values,
                T_candidates,
                C_candidates
            )
            
            print(f"    Best T={best_T:.3f}, C={best_C:.3f} (calib ECE={calib_ece:.4f})")
            
            # Apply calibration to evaluation set
            df_eval['calibrated_confidence'] = exponent_calibration_with_c(
                df_eval['verbalized_confidence_scaled'].values,
                df_eval['grounding_score_scaled'].values,
                best_T,
                best_C
            )
            
            # Evaluate
            eval_ece = compute_ece(df_eval['calibrated_confidence'].values, df_eval['accuracy'].values)
            print(f"    Eval ECE: {eval_ece:.4f}")
            if baseline_ece > 0:
                print(f"    Improvement: {baseline_ece - eval_ece:.4f} ({100*(baseline_ece - eval_ece)/baseline_ece:.1f}%)")
            else:
                print(f"    Improvement: {baseline_ece - eval_ece:.4f} (N/A - baseline ECE is 0)")
            
            results_summary.append({
                'Verbalized_Method': vname,
                'Grounding_Model': gname,
                'ECE': eval_ece,
                'Best_T': best_T,
                'Best_C': best_C,
                'N_Questions': len(df_eval)
            })
            
            # Plot reliability diagram
            plot_cols = ['verbalized_confidence_scaled', 'calibrated_confidence']
            plot_title = f"{vname} + {gname}"
            save_path = os.path.join(args.output_dir, f"reliability_{vname.replace(' ', '_')}_{gname.replace(' ', '_')}.png")
            
            plot_reliability_diagram(
                df_eval,
                confidence_cols=plot_cols,
                correctness_col='accuracy',
                nbins=10,
                plot_title=plot_title,
                save_path=save_path
            )
    
    # ==============================
    # Step 5: Save Summary
    # ==============================
    print("\n" + "=" * 80)
    print("STEP 5: SAVE RESULTS SUMMARY")
    print("=" * 80)
    
    results_df = pd.DataFrame(results_summary)
    csv_path = os.path.join(args.output_dir, 'evaluation_summary.csv')
    results_df.to_csv(csv_path, index=False)
    
    print(f"\n✓ Saved summary: {csv_path}")
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    print(results_df.to_string(index=False))
    
    # Print formatted results
    print("\n" + "=" * 80)
    print("FORMATTED RESULTS")
    print("=" * 80)
    
    for vname in verbalized_methods.keys():
        subset = results_df[results_df['Verbalized_Method'] == vname]
        print(f"\n{vname}:")
        for _, row in subset.iterrows():
            if row['Grounding_Model'] == 'None (Baseline)':
                print(f"  • Baseline (no grounding): ECE = {row['ECE']:.4f}")
            elif row['Grounding_Model'] == 'Temperature Scaling':
                print(f"  • Temperature Scaling: ECE = {row['ECE']:.4f} (T={row['Best_T']:.2f})")
            else:
                print(f"  • With {row['Grounding_Model']}: ECE = {row['ECE']:.4f} (T={row['Best_T']:.2f}, C={row['Best_C']:.2f})")
    
    print("\n" + "=" * 80)
    print("✓ PIPELINE COMPLETE!")
    print("=" * 80)
    print(f"\nResults saved to: {args.output_dir}/")
    print(f"  • evaluation_summary.csv")
    print(f"  • reliability_*.png (reliability diagrams)")


###########################
# 4. Main Entry Point
###########################

def main():
    parser = argparse.ArgumentParser(description='Evaluate Verbalized Confidence with Grounding Calibration')
    
    parser.add_argument('--verbalized_dirs', nargs='+', required=True,
                       help='Directories containing verbalized prompting results (pickle files)')
    
    parser.add_argument('--grounding_dirs', nargs='+', required=True,
                       help='Directories containing grounding results (pickle files)')
    
    parser.add_argument('--output_dir', type=str, default='verbalized_evaluation_results',
                       help='Output directory for results and plots')
    
    parser.add_argument('--dataset', type=str, default='vqa_random_1000',
                       help='Dataset name (for documentation)')
    
    args = parser.parse_args()
    
    evaluate_verbalized_with_grounding(args)


if __name__ == '__main__':
    main()
