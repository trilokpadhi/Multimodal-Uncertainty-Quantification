#!/usr/bin/env python3
"""
Evaluate calibration of verbalized confidence scores
Compute ECE, accuracy, and generate reliability diagrams
Uses entailment-based accuracy calculation (DeBERTa NLI model)
"""

import os
import sys
import pickle
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.append('./src2')


def load_vqa_annotations():
    """Load VQA ground truth answers"""
    import json
    import glob
    
    # Try timestamped files first (from filter_data.py)
    search_patterns = [
        './datasets_/VQA/v2/annotations/v2_mscoco_val2014_annotations_*_*.json',
        './annotations/v2_mscoco_val2014_annotations_*_*.json'
    ]
    
    annotation_file = None
    for pattern in search_patterns:
        matches = glob.glob(pattern)
        if matches:
            # Use the most recent file
            annotation_file = sorted(matches)[-1]
            break
    
    # If no timestamped file found, try original files
    if annotation_file is None:
        fallback_files = [
            './datasets_/VQA/v2/annotations/v2_mscoco_val2014_annotations.json',
            './annotations/v2_mscoco_val2014_annotations.json'
        ]
        for f in fallback_files:
            if os.path.exists(f):
                annotation_file = f
                break
    
    if annotation_file is None:
        raise FileNotFoundError("VQA annotations not found!")
    
    print(f"Loading annotations from: {annotation_file}")
    with open(annotation_file, 'r') as file:
        data = json.load(file)
    
    # Create mapping: question_id -> list of correct answers
    answer_map = {}
    for ann in data['annotations']:
        qid = str(ann['question_id'])
        # Get all 10 answers (or use most_common_answer if available from filtered data)
        if 'most_common_answer' in ann:
            # Filtered data has most_common_answer
            answers = [ann['most_common_answer']]
        else:
            # Original data has answers array
            answers = [a['answer'] for a in ann['answers']]
        answer_map[qid] = answers
    
    return answer_map


def is_correct_entailment(question, predicted_answer, ground_truth_answer, tokenizer, model, device='cpu'):
    """
    Check if predicted answer is correct using entailment (DeBERTa NLI)
    Returns True if model predicts entailment (label=2) between:
    - Premise: question + predicted_answer
    - Hypothesis: question + ground_truth_answer
    """
    premise = f"{question} {predicted_answer}"
    hypothesis = f"{question} {ground_truth_answer}"
    
    inputs = tokenizer(premise, hypothesis, return_tensors='pt', truncation=True, padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        logits = model(**inputs).logits
    
    prediction = torch.argmax(logits, dim=1).item()
    
    # Label 2 = entailment
    return prediction == 2


def compute_ece(confidences, accuracies, n_bins=10):
    """
    Compute Expected Calibration Error using the same method as generate_metrics.py
    Uses binning with np.digitize and computes unweighted average over bins
    """
    bins = np.linspace(0, 1, n_bins + 1)
    bin_idx = np.digitize(confidences, bins) - 1
    
    avg_accs = []
    centers = []
    bin_data = []
    
    for i in range(len(bins) - 1):
        mask = (bin_idx == i)
        if mask.any():
            avg_acc = np.mean(accuracies[mask])
            avg_conf = np.mean(confidences[mask])
            c = (bins[i] + bins[i + 1]) / 2
            avg_accs.append(avg_acc)
            centers.append(c)
            
            bin_data.append({
                'bin_lower': bins[i],
                'bin_upper': bins[i + 1],
                'confidence': avg_conf,
                'accuracy': avg_acc,
                'count': mask.sum()
            })
        else:
            bin_data.append({
                'bin_lower': bins[i],
                'bin_upper': bins[i + 1],
                'confidence': (bins[i] + bins[i + 1]) / 2,
                'accuracy': 0,
                'count': 0
            })
    
    avg_accs = np.array(avg_accs)
    centers = np.array(centers)
    
    # ECE computed as in generate_metrics.py
    if len(centers) > 0:
        ece = np.mean(np.abs(avg_accs - centers))
    else:
        ece = 0.0
    
    return ece, bin_data


def plot_reliability_diagram(bin_data, method_name, output_format, save_path, ece_value):
    """Plot reliability diagram matching generate_metrics.py style"""
    # Extract bins with data
    avg_accs = []
    centers = []
    for b in bin_data:
        if b['count'] > 0:
            avg_accs.append(b['accuracy'])
            centers.append(b['confidence'])
    
    avg_accs = np.array(avg_accs)
    centers = np.array(centers)
    
    plt.figure(figsize=(6, 5))
    
    label_str = f"{method_name}"
    plt.plot(centers, avg_accs, 'o-', label=label_str)
    plt.plot([0, 1], [0, 1], '--', color='gray', label='Perfect')
    plt.fill_between(centers, centers, avg_accs, alpha=0.1)
    
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title(f"Reliability Diagram: {label_str}")
    plt.legend(loc='lower right')
    
    # Compute MCE
    if len(centers) > 0:
        mce = np.max(np.abs(avg_accs - centers))
    else:
        mce = 0.0
    
    txt = f"ECE: {ece_value:.3f}\nMCE: {mce:.3f}"
    plt.text(0.05, 0.95, txt, transform=plt.gca().transAxes,
             verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"   Reliability diagram saved: {save_path}")


def extract_sample_data(result_file, answer_map, tokenizer, model, device):
    """Extract confidence and accuracy from a single result file"""
    with open(result_file, 'rb') as f:
        results = pickle.load(f)
    
    # Extract method and format from filename
    filename = Path(result_file).name
    parts = filename.replace('.pkl', '').split('_')
    
    # Parse method name
    if 'baseline' in filename:
        method_name = 'baseline_cot'
        idx = 3
    elif 'topk' in filename:
        method_name = 'topk'
        idx = 2
    elif 'vcap' in filename:
        method_name = 'vcap'
        idx = 2
    elif 'self' in filename and 'reflection' in filename:
        method_name = 'self_reflection'
        idx = 3
    else:
        method_name = 'unknown'
        idx = 2
    
    output_format = parts[idx] if idx < len(parts) else 'unknown'
    
    # Get question text
    question = results.get('questions', [''])[0] if 'questions' in results else ''
    
    samples = []
    
    # For Top-K, select only the response with highest confidence
    if method_name == 'topk':
        # Collect all responses with their confidences
        responses_data = []
        for key in results.keys():
            if key.startswith('response_'):
                conf = results[key].get('verbalized_confidence', -1)
                parsed_ans = results[key].get('parsed_answer', '')
                parsing_success = results[key].get('parsing_successful', False)
                qid = results[key].get('question_id', '')
                
                # Handle None confidence values
                if conf is None:
                    conf = -1
                
                if conf >= 0 and parsing_success and qid in answer_map:
                    responses_data.append({
                        'confidence': conf,
                        'parsed_answer': parsed_ans,
                        'question_id': qid
                    })
        
        # Select the response with highest confidence
        if responses_data:
            best_response = max(responses_data, key=lambda x: x['confidence'])
            ground_truth = answer_map[best_response['question_id']][0] if answer_map[best_response['question_id']] else ''
            
            # Check correctness using entailment
            is_correct = is_correct_entailment(
                question, best_response['parsed_answer'], ground_truth, tokenizer, model, device
            )
            
            samples.append({
                'confidence': best_response['confidence'],
                'accuracy': 1 if is_correct else 0,
                'parsing_success': True
            })
    
    else:
        # For other methods, process all responses (though typically there's only response_0)
        for key in results.keys():
            if key.startswith('response_'):
                conf = results[key].get('verbalized_confidence', -1)
                parsed_ans = results[key].get('parsed_answer', '')
                parsing_success = results[key].get('parsing_successful', False)
                qid = results[key].get('question_id', '')
                
                # Handle None confidence values
                if conf is None:
                    conf = -1
                
                if conf >= 0 and parsing_success and qid in answer_map:
                    # Use the most common answer (first one) from ground truth
                    ground_truth = answer_map[qid][0] if answer_map[qid] else ''
                    
                    # Check correctness using entailment
                    is_correct = is_correct_entailment(
                        question, parsed_ans, ground_truth, tokenizer, model, device
                    )
                    
                    samples.append({
                        'confidence': conf,
                        'accuracy': 1 if is_correct else 0,
                        'parsing_success': parsing_success
                    })
    
    return method_name, output_format, samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', type=str, required=True, help='Directory with verbalized results')
    parser.add_argument('--output_dir', type=str, default='./calibration_evaluation', help='Output directory')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda:0, cpu, etc). Auto-detect if not specified')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Determine device
    if args.device:
        device = args.device
    else:
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    
    print(f"Using device: {device}")
    
    # Load DeBERTa NLI model for entailment checking
    print("Loading DeBERTa NLI model for entailment-based accuracy...")
    deberta_name = 'microsoft/deberta-base-mnli'
    tokenizer = AutoTokenizer.from_pretrained(deberta_name)
    model = AutoModelForSequenceClassification.from_pretrained(deberta_name).to(device)
    model.eval()
    print("✅ Model loaded\n")
    
    # Load VQA annotations
    answer_map = load_vqa_annotations()
    print(f"✅ Loaded {len(answer_map)} VQA annotations\n")
    
    # Find all result files
    result_files = list(Path(args.results_dir).glob('explanations_*.pkl'))
    print(f"Found {len(result_files)} result files\n")
    
    # Aggregate samples by method and format
    method_data = defaultdict(lambda: {'confidences': [], 'accuracies': [], 'parsing_successes': []})
    
    print("Processing files...")
    for result_file in tqdm(result_files):
        method_name, output_format, samples = extract_sample_data(
            str(result_file), answer_map, tokenizer, model, device
        )
        
        key = f"{method_name}_{output_format}"
        
        for sample in samples:
            method_data[key]['confidences'].append(sample['confidence'])
            method_data[key]['accuracies'].append(sample['accuracy'])
            method_data[key]['parsing_successes'].append(sample['parsing_success'])
    
    # Compute ECE for each method
    all_results = []
    
    print("\n" + "="*80)
    print("Computing calibration metrics...")
    print("="*80)
    
    for key, data in method_data.items():
        method_name, output_format = key.rsplit('_', 1)
        
        if len(data['confidences']) == 0:
            print(f"⚠️  No valid data for {method_name} ({output_format})")
            continue
        
        confidences = np.array(data['confidences'])
        accuracies = np.array(data['accuracies'])
        
        # Compute metrics
        avg_confidence = confidences.mean()
        avg_accuracy = accuracies.mean()
        ece, bin_data = compute_ece(confidences, accuracies, n_bins=10)
        
        # Plot reliability diagram
        plot_path = os.path.join(args.output_dir, f'reliability_{method_name}_{output_format}.png')
        plot_reliability_diagram(bin_data, method_name, output_format, plot_path, ece)
        
        result = {
            'method': method_name,
            'format': output_format,
            'num_samples': len(confidences),
            'avg_confidence': avg_confidence,
            'accuracy': avg_accuracy,
            'ece': ece,
            'parsing_success_rate': sum(data['parsing_successes']) / len(data['parsing_successes']) * 100
        }
        
        all_results.append(result)
        
        print(f"\n{method_name} ({output_format}):")
        print(f"   Samples: {result['num_samples']}")
        print(f"   Accuracy: {result['accuracy']:.3f}")
        print(f"   ECE: {result['ece']:.4f}")
        print(f"   Avg Confidence: {result['avg_confidence']:.3f}")
    
    # Create summary table
    if all_results:
        df = pd.DataFrame(all_results)
        df = df.sort_values('ece')
        
        print("\n" + "="*80)
        print("CALIBRATION SUMMARY (sorted by ECE)")
        print("="*80)
        print(df.to_string(index=False))
        
        # Save summary
        summary_file = os.path.join(args.output_dir, 'calibration_summary.csv')
        df.to_csv(summary_file, index=False)
        print(f"\n✅ Summary saved to: {summary_file}")
        
        # Best method
        best = df.iloc[0]
        print(f"\n🏆 Best calibrated method: {best['method']} ({best['format'].upper()})")
        print(f"   ECE: {best['ece']:.4f}")
        print(f"   Accuracy: {best['accuracy']:.3f}")


if __name__ == "__main__":
    main()
