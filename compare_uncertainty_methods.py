#!/usr/bin/env python3
"""
Compare verbalized confidence with token-level uncertainty metrics
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from pathlib import Path
import argparse


def load_baseline_uncertainties(baseline_file):
    """Load baseline uncertainties (token-level probabilities, entropy, etc.)"""
    with open(baseline_file, 'rb') as f:
        data = pickle.load(f)
    
    uncertainties = {}
    for key in data.keys():
        if key.startswith('response_'):
            qid = data[key].get('question_id', '')
            # Extract token-level metrics
            transition_scores = data[key].get('transition_scores', None)
            if transition_scores is not None:
                # Compute average token probability
                avg_prob = np.exp(transition_scores.mean())
                uncertainties[qid] = {
                    'token_prob': avg_prob,
                    'entropy': -transition_scores.mean()  # Simplified entropy
                }
    
    return uncertainties


def load_verbalized_confidences(verbalized_file):
    """Load verbalized confidence scores"""
    with open(verbalized_file, 'rb') as f:
        data = pickle.load(f)
    
    confidences = {}
    for key in data.keys():
        if key.startswith('response_'):
            qid = data[key].get('question_id', '')
            conf = data[key].get('verbalized_confidence', -1)
            if conf >= 0:
                confidences[qid] = conf
    
    return confidences


def compare_methods(baseline_uncertainties, verbalized_confidences, output_dir):
    """Compare two uncertainty estimation methods"""
    
    # Find common question IDs
    common_qids = set(baseline_uncertainties.keys()) & set(verbalized_confidences.keys())
    print(f"Found {len(common_qids)} common samples")
    
    if len(common_qids) == 0:
        print("No common samples found!")
        return
    
    # Extract paired values
    token_probs = []
    entropies = []
    verb_confs = []
    
    for qid in common_qids:
        token_probs.append(baseline_uncertainties[qid]['token_prob'])
        entropies.append(baseline_uncertainties[qid]['entropy'])
        verb_confs.append(verbalized_confidences[qid])
    
    token_probs = np.array(token_probs)
    entropies = np.array(entropies)
    verb_confs = np.array(verb_confs)
    
    # Compute correlations
    corr_token_pearson, p_token_pearson = pearsonr(token_probs, verb_confs)
    corr_token_spearman, p_token_spearman = spearmanr(token_probs, verb_confs)
    
    corr_entropy_pearson, p_entropy_pearson = pearsonr(entropies, verb_confs)
    corr_entropy_spearman, p_entropy_spearman = spearmanr(entropies, verb_confs)
    
    print("\nCorrelation Analysis:")
    print(f"  Verbalized Confidence vs Token Probability:")
    print(f"    Pearson: {corr_token_pearson:.3f} (p={p_token_pearson:.4f})")
    print(f"    Spearman: {corr_token_spearman:.3f} (p={p_token_spearman:.4f})")
    print(f"  Verbalized Confidence vs Entropy:")
    print(f"    Pearson: {corr_entropy_pearson:.3f} (p={p_entropy_pearson:.4f})")
    print(f"    Spearman: {corr_entropy_spearman:.3f} (p={p_entropy_spearman:.4f})")
    
    # Plot scatter plots
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Token probability vs verbalized confidence
    axes[0].scatter(token_probs, verb_confs, alpha=0.5)
    axes[0].set_xlabel('Token Probability', fontsize=12)
    axes[0].set_ylabel('Verbalized Confidence', fontsize=12)
    axes[0].set_title(f'Token Prob vs Verbalized Conf\nPearson r={corr_token_pearson:.3f}', fontsize=12)
    axes[0].grid(True, alpha=0.3)
    
    # Entropy vs verbalized confidence (inverted - higher entropy = lower confidence)
    axes[1].scatter(entropies, verb_confs, alpha=0.5, color='orange')
    axes[1].set_xlabel('Entropy (Token-level)', fontsize=12)
    axes[1].set_ylabel('Verbalized Confidence', fontsize=12)
    axes[1].set_title(f'Entropy vs Verbalized Conf\nPearson r={corr_entropy_pearson:.3f}', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'comparison_scatter.png')
    plt.savefig(save_path, dpi=150)
    print(f"\n✅ Comparison plot saved: {save_path}")
    
    # Distribution comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].hist(token_probs, bins=30, alpha=0.7, edgecolor='black')
    axes[0].set_xlabel('Token Probability', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Distribution: Token Probability', fontsize=12)
    
    axes[1].hist(entropies, bins=30, alpha=0.7, color='orange', edgecolor='black')
    axes[1].set_xlabel('Entropy', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Distribution: Entropy', fontsize=12)
    
    axes[2].hist(verb_confs, bins=30, alpha=0.7, color='green', edgecolor='black')
    axes[2].set_xlabel('Verbalized Confidence', fontsize=12)
    axes[2].set_ylabel('Frequency', fontsize=12)
    axes[2].set_title('Distribution: Verbalized Confidence', fontsize=12)
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'comparison_distributions.png')
    plt.savefig(save_path, dpi=150)
    print(f"✅ Distribution plot saved: {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline_file', type=str, required=True, help='Baseline results with token probabilities')
    parser.add_argument('--verbalized_file', type=str, required=True, help='Verbalized prompting results')
    parser.add_argument('--output_dir', type=str, default='./comparison_results', help='Output directory')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("Loading baseline uncertainties...")
    baseline_uncertainties = load_baseline_uncertainties(args.baseline_file)
    
    print("Loading verbalized confidences...")
    verbalized_confidences = load_verbalized_confidences(args.verbalized_file)
    
    print("\nComparing methods...")
    compare_methods(baseline_uncertainties, verbalized_confidences, args.output_dir)


if __name__ == "__main__":
    main()
