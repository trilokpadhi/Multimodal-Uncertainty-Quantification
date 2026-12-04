"""
Comparison script for verbalized confidence vs token-level uncertainty.

This script compares the verbalized confidence (from JSON/XML prompting) with
traditional uncertainty metrics computed from token probabilities.

Usage:
    python compare_uncertainties.py --json_results path/to/json_results.pkl --baseline_results path/to/baseline_results.pkl
"""

import argparse
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
import os


def load_results(filepath):
    """Load results from pickle file."""
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def extract_verbalized_confidence(results):
    """Extract verbalized confidence scores from results."""
    confidences = []
    for key in sorted(results.keys()):
        if key.startswith('response_'):
            response = results[key]
            if response.get('parsing_successful', False):
                conf = response.get('verbalized_confidence', -1)
                if conf >= 0:  # Valid confidence
                    confidences.append(conf)
    return np.array(confidences)


def compute_token_probability_uncertainty(results):
    """
    Compute uncertainty from token-level transition scores.
    Returns: mean probability and entropy
    """
    mean_probs = []
    entropies = []
    
    for key in sorted(results.keys()):
        if key.startswith('response_'):
            response = results[key]
            transition_scores = response.get('transition_scores', None)
            
            if transition_scores is not None and len(transition_scores) > 0:
                # Convert log probabilities to probabilities
                probs = np.exp(transition_scores)
                
                # Mean probability (higher = more confident)
                mean_prob = np.mean(probs)
                mean_probs.append(mean_prob)
                
                # Entropy (lower = more confident)
                # For each token, we only have the probability of the selected token
                # We approximate entropy as -log(p) where p is the token probability
                entropy = -np.mean(transition_scores)  # Log probs are already negative
                entropies.append(entropy)
    
    return np.array(mean_probs), np.array(entropies)


def plot_comparison(verbalized_conf, token_prob, metric_name, save_path=None):
    """Plot scatter plot comparing verbalized confidence with token-based metric."""
    plt.figure(figsize=(10, 6))
    plt.scatter(verbalized_conf, token_prob, alpha=0.6)
    plt.xlabel('Verbalized Confidence', fontsize=12)
    plt.ylabel(f'Token-based {metric_name}', fontsize=12)
    plt.title(f'Verbalized Confidence vs {metric_name}', fontsize=14)
    
    # Compute correlation
    if len(verbalized_conf) > 1:
        pearson_r, pearson_p = pearsonr(verbalized_conf, token_prob)
        spearman_r, spearman_p = spearmanr(verbalized_conf, token_prob)
        
        plt.text(0.05, 0.95, f'Pearson r: {pearson_r:.3f} (p={pearson_p:.3e})\n'
                              f'Spearman ρ: {spearman_r:.3f} (p={spearman_p:.3e})',
                 transform=plt.gca().transAxes, fontsize=10, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Plot saved to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_distributions(verbalized_conf, save_path=None):
    """Plot distribution of verbalized confidence scores."""
    plt.figure(figsize=(10, 6))
    plt.hist(verbalized_conf, bins=20, edgecolor='black', alpha=0.7)
    plt.xlabel('Verbalized Confidence', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Verbalized Confidence Scores', fontsize=14)
    plt.axvline(np.mean(verbalized_conf), color='red', linestyle='--', 
                label=f'Mean: {np.mean(verbalized_conf):.3f}')
    plt.axvline(np.median(verbalized_conf), color='green', linestyle='--',
                label=f'Median: {np.median(verbalized_conf):.3f}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Plot saved to {save_path}")
    else:
        plt.show()
    plt.close()


def compute_statistics(verbalized_conf, token_probs, entropies):
    """Compute and print statistics."""
    stats = {
        'verbalized_confidence': {
            'mean': np.mean(verbalized_conf),
            'std': np.std(verbalized_conf),
            'min': np.min(verbalized_conf),
            'max': np.max(verbalized_conf),
            'median': np.median(verbalized_conf),
            'q25': np.percentile(verbalized_conf, 25),
            'q75': np.percentile(verbalized_conf, 75)
        }
    }
    
    if len(token_probs) > 0:
        stats['token_probability'] = {
            'mean': np.mean(token_probs),
            'std': np.std(token_probs),
            'min': np.min(token_probs),
            'max': np.max(token_probs),
            'median': np.median(token_probs)
        }
        
        # Correlation
        if len(verbalized_conf) == len(token_probs) and len(verbalized_conf) > 1:
            pearson_r, pearson_p = pearsonr(verbalized_conf, token_probs)
            spearman_r, spearman_p = spearmanr(verbalized_conf, token_probs)
            
            stats['correlation_with_token_prob'] = {
                'pearson_r': pearson_r,
                'pearson_p': pearson_p,
                'spearman_r': spearman_r,
                'spearman_p': spearman_p
            }
    
    if len(entropies) > 0:
        stats['token_entropy'] = {
            'mean': np.mean(entropies),
            'std': np.std(entropies),
            'min': np.min(entropies),
            'max': np.max(entropies),
            'median': np.median(entropies)
        }
        
        # Correlation (negative because high entropy = low confidence)
        if len(verbalized_conf) == len(entropies) and len(verbalized_conf) > 1:
            pearson_r, pearson_p = pearsonr(verbalized_conf, -entropies)  # Negative for inverse
            spearman_r, spearman_p = spearmanr(verbalized_conf, -entropies)
            
            stats['correlation_with_entropy'] = {
                'pearson_r': pearson_r,
                'pearson_p': pearson_p,
                'spearman_r': spearman_r,
                'spearman_p': spearman_p
            }
    
    return stats


def print_statistics(stats):
    """Pretty print statistics."""
    print("\n" + "="*80)
    print("STATISTICS")
    print("="*80)
    
    for metric, values in stats.items():
        print(f"\n{metric.replace('_', ' ').title()}:")
        for key, val in values.items():
            if 'p' in key:  # p-value
                print(f"  {key}: {val:.3e}")
            else:
                print(f"  {key}: {val:.4f}")


def main():
    parser = argparse.ArgumentParser(description='Compare verbalized confidence with token-level uncertainty')
    parser.add_argument('--verbalized_results', type=str, required=True,
                       help='Path to pickle file with verbalized prompting results')
    parser.add_argument('--baseline_results', type=str, default=None,
                       help='Path to pickle file with baseline results (optional)')
    parser.add_argument('--output_dir', type=str, default='./comparison_plots',
                       help='Directory to save comparison plots')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load results
    print(f"Loading verbalized results from {args.verbalized_results}")
    verbalized_results = load_results(args.verbalized_results)
    
    # Extract verbalized confidence
    verbalized_conf = extract_verbalized_confidence(verbalized_results)
    print(f"Found {len(verbalized_conf)} valid verbalized confidence scores")
    
    if len(verbalized_conf) == 0:
        print("No valid confidence scores found. Exiting.")
        return
    
    # Compute token-based uncertainty from verbalized results
    token_probs, entropies = compute_token_probability_uncertainty(verbalized_results)
    
    # If baseline results provided, also analyze those
    if args.baseline_results:
        print(f"\nLoading baseline results from {args.baseline_results}")
        baseline_results = load_results(args.baseline_results)
        baseline_probs, baseline_entropies = compute_token_probability_uncertainty(baseline_results)
    else:
        baseline_results = None
        baseline_probs = None
        baseline_entropies = None
    
    # Compute statistics
    stats = compute_statistics(verbalized_conf, token_probs, entropies)
    print_statistics(stats)
    
    # Generate plots
    print(f"\nGenerating plots in {args.output_dir}/")
    
    # Distribution plot
    plot_distributions(verbalized_conf, 
                      os.path.join(args.output_dir, 'verbalized_confidence_distribution.png'))
    
    # Comparison plots
    if len(token_probs) == len(verbalized_conf) and len(token_probs) > 0:
        plot_comparison(verbalized_conf, token_probs, 'Token Probability',
                       os.path.join(args.output_dir, 'verbalized_vs_token_prob.png'))
    
    if len(entropies) == len(verbalized_conf) and len(entropies) > 0:
        plot_comparison(verbalized_conf, -entropies, 'Negative Entropy (Confidence)',
                       os.path.join(args.output_dir, 'verbalized_vs_entropy.png'))
    
    print("\n" + "="*80)
    print("Analysis complete!")
    print("="*80)
    
    # Save statistics to file
    stats_file = os.path.join(args.output_dir, 'statistics.txt')
    with open(stats_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("VERBALIZED CONFIDENCE ANALYSIS\n")
        f.write("="*80 + "\n\n")
        
        for metric, values in stats.items():
            f.write(f"\n{metric.replace('_', ' ').title()}:\n")
            for key, val in values.items():
                if 'p' in key:
                    f.write(f"  {key}: {val:.3e}\n")
                else:
                    f.write(f"  {key}: {val:.4f}\n")
    
    print(f"\nStatistics saved to {stats_file}")


if __name__ == "__main__":
    main()
