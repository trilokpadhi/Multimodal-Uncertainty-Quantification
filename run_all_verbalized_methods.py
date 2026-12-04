#!/usr/bin/env python3
"""
Run all verbalized prompting methods on VQA dataset
Tests: Baseline CoT, Top-K, VCAP, Self-Reflection (both XML & JSON)
"""

import os
import sys
import torch
import pickle
import argparse
from pathlib import Path
from PIL import Image

sys.path.append('./src2')

from transformers import AutoProcessor, LlavaForConditionalGeneration

# Import all verbalized methods
from inference_utils import (
    generate_explanations_MM_baseline_cot,
    generate_explanations_MM_topk,
    generate_explanations_MM_vcap,
    generate_explanations_MM_self_reflection
)


def load_model(model_id="llava-hf/llava-1.5-7b-hf", device=0):
    """Load LLaVA model with AutoProcessor for proper image token handling"""
    print(f"Loading model: {model_id}")
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id, 
        torch_dtype=torch.float16, 
        low_cpu_mem_usage=True
    ).to(device)
    
    # Use AutoProcessor - handles <image> tokens correctly
    processor = AutoProcessor.from_pretrained(model_id)
    
    print(f"✅ Model loaded on cuda:{device}")
    return model, processor


def load_vqa_sample(num_samples=10):
    """Load a small sample from filtered VQA dataset with ground truth answers"""
    import json
    import glob
    
    # Try to find the filtered VQA file (with timestamp)
    # Pattern: v2_OpenEnded_mscoco_val2014_questions_*_*.json
    search_patterns = [
        './datasets_/VQA/v2/questions/v2_OpenEnded_mscoco_val2014_questions_*_*.json',
        './questions/v2_OpenEnded_mscoco_val2014_questions_*_*.json'
    ]
    
    questions_file = None
    for pattern in search_patterns:
        matches = glob.glob(pattern)
        if matches:
            # Use the most recent file
            questions_file = sorted(matches)[-1]
            break
    
    if questions_file is None:
        raise FileNotFoundError(
            "Could not find filtered VQA questions file. Did you run filter_data.py?\n"
            f"Searched for: {search_patterns}"
        )
    
    print(f"Loading questions from: {questions_file}")
    with open(questions_file, 'r') as f:
        questions_data = json.load(f)
    
    # Load annotations (ground truth answers)
    annotation_patterns = [
        './datasets_/VQA/v2/annotations/v2_mscoco_val2014_annotations_*_*.json',
        './annotations/v2_mscoco_val2014_annotations_*_*.json'
    ]
    
    annotations_file = None
    for pattern in annotation_patterns:
        matches = glob.glob(pattern)
        if matches:
            annotations_file = sorted(matches)[-1]
            break
    
    if annotations_file is None:
        raise FileNotFoundError("Could not find VQA annotations file!")
    
    print(f"Loading annotations from: {annotations_file}")
    with open(annotations_file, 'r') as f:
        annotations_data = json.load(f)
    
    # Create mapping: question_id -> ground truth answer
    answer_map = {}
    for ann in annotations_data['annotations']:
        qid = str(ann['question_id'])
        # Use most_common_answer if available (from filtered data)
        if 'most_common_answer' in ann:
            answer_map[qid] = ann['most_common_answer']
        else:
            # Otherwise use first answer
            answer_map[qid] = ann['answers'][0]['answer'] if ann['answers'] else 'unknown'
    
    # Take first N samples
    samples = questions_data['questions'][:num_samples]
    
    # Format for inference
    image_paths = []
    question_ids = []
    promptified_questions = []
    ground_truth_answers = []
    
    for q in samples:
        image_id = q['image_id']
        # Try both train2014 and val2014
        possible_paths = [
            f'./datasets_/VQA/v2/images/train2014/COCO_train2014_{image_id:012d}.jpg',
            f'./datasets_/VQA/v2/images/val2014/COCO_val2014_{image_id:012d}.jpg',
            f'./train2014/COCO_train2014_{image_id:012d}.jpg',
            f'./val2014/COCO_val2014_{image_id:012d}.jpg'
        ]
        
        img_path = None
        for p in possible_paths:
            if os.path.exists(p):
                img_path = p
                break
        
        if img_path is None:
            print(f"⚠️  Warning: Image not found for {image_id}, skipping...")
            continue
        
        qid = str(q['question_id'])
        image_paths.append(img_path)
        question_ids.append(qid)
        promptified_questions.append(q['question'])
        ground_truth_answers.append(answer_map.get(qid, 'unknown'))
    
    sample = {
        'image_paths': image_paths,
        'question_ids': question_ids,
        'promptified_questions': promptified_questions,
        'answers': ground_truth_answers  # Add ground truth answers
    }
    
    print(f"✅ Loaded {len(image_paths)} samples (with ground truth answers)")
    return sample


def run_experiment(method_name, method_fn, model, processor, sample, params, config_logging, output_format='xml'):
    """Run a single verbalized method experiment"""
    print("\n" + "="*80)
    print(f"Running: {method_name} ({output_format.upper()})")
    print("="*80)
    
    try:
        # Call the method
        if method_name == 'topk':
            result_file = method_fn(
                model=model,
                processor=processor,
                sample=sample,
                rank=0,
                params=params,
                config_logging=config_logging,
                k=3,
                output_format=output_format
            )
        else:
            result_file = method_fn(
                model=model,
                processor=processor,
                sample=sample,
                rank=0,
                params=params,
                config_logging=config_logging,
                output_format=output_format
            )
        
        # Load and analyze results
        result_path = os.path.join(config_logging['explanation_dir'], result_file)
        with open(result_path, 'rb') as f:
            results = pickle.load(f)
        
        # Count parsing successes
        parsing_success_count = 0
        confidence_values = []
        
        for key in results.keys():
            if key.startswith('response_'):
                if results[key].get('parsing_successful', False):
                    parsing_success_count += 1
                    conf = results[key].get('verbalized_confidence', -1)
                    if conf >= 0:
                        confidence_values.append(conf)
        
        total_responses = len([k for k in results.keys() if k.startswith('response_')])
        success_rate = (parsing_success_count / total_responses * 100) if total_responses > 0 else 0
        
        avg_confidence = sum(confidence_values) / len(confidence_values) if confidence_values else 0
        
        print(f"✅ {method_name} ({output_format}) completed!")
        print(f"   Parsing success: {parsing_success_count}/{total_responses} ({success_rate:.1f}%)")
        print(f"   Avg confidence: {avg_confidence:.3f}")
        print(f"   Results saved: {result_file}")
        
        return {
            'method': method_name,
            'format': output_format,
            'result_file': result_file,
            'parsing_success': parsing_success_count,
            'total_responses': total_responses,
            'success_rate': success_rate,
            'avg_confidence': avg_confidence
        }
        
    except Exception as e:
        print(f"❌ Error running {method_name} ({output_format}): {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_samples', type=int, default=10, help='Number of VQA samples to test')
    parser.add_argument('--model_id', type=str, default='llava-hf/llava-1.5-7b-hf', help='Model ID')
    parser.add_argument('--output_dir', type=str, default='./verbalized_outputs', help='Output directory')
    parser.add_argument('--methods', type=str, default='all', help='Comma-separated methods: baseline_cot,topk,vcap,self_reflection or "all"')
    parser.add_argument('--formats', type=str, default='both', help='Output formats: xml, json, or both')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load model
    model, processor = load_model(args.model_id, device=0)
    
    # Load VQA sample
    sample = load_vqa_sample(num_samples=args.num_samples)
    
    # Parameters
    params = {
        'temperature': 0.7,
        'top_p': 0.9,
        'num_beams': 1,
        'max_new_tokens': 512,
        'no_of_responses_sampled_per_image': 1  # 1 response for verbalized methods (confidence score is the uncertainty measure)
    }
    
    config_logging = {
        'explanation_dir': args.output_dir
    }
    
    # Define methods to test
    methods = {
        'baseline_cot': generate_explanations_MM_baseline_cot,
        'topk': generate_explanations_MM_topk,
        'vcap': generate_explanations_MM_vcap,
        'self_reflection': generate_explanations_MM_self_reflection
    }
    
    # Filter methods if specified
    if args.methods != 'all':
        method_names = [m.strip() for m in args.methods.split(',')]
        methods = {k: v for k, v in methods.items() if k in method_names}
    
    # Determine formats - Using XML only (JSON commented out for now)
    if args.formats == 'both':
        formats = ['xml']  # , 'json']  # XML works best based on testing
    else:
        formats = [args.formats]
    
    # Run experiments
    results_summary = []
    
    # Process each question individually
    num_questions = len(sample['question_ids'])
    
    for method_name, method_fn in methods.items():
        for output_format in formats:
            # Process each question in the batch
            for idx in range(num_questions):
                # Create single-question sample
                single_sample = {
                    'image_paths': [sample['image_paths'][idx]],
                    'question_ids': [sample['question_ids'][idx]],
                    'promptified_questions': [sample['promptified_questions'][idx]],
                    'answers': [sample['answers'][idx]]
                }
                
                result = run_experiment(
                    method_name=method_name,
                    method_fn=method_fn,
                    model=model,
                    processor=processor,
                    sample=single_sample,
                    params=params,
                    config_logging=config_logging,
                    output_format=output_format
                )
                if result and idx == 0:  # Only add first question's result to summary
                    results_summary.append(result)
                
                # Clear cache
                torch.cuda.empty_cache()
    
    # Print summary
    print("\n" + "="*80)
    print("EXPERIMENT SUMMARY")
    print("="*80)
    print(f"\n{'Method':<20} {'Format':<8} {'Parsing Success':<20} {'Avg Confidence':<15}")
    print("-"*80)
    
    for r in results_summary:
        print(f"{r['method']:<20} {r['format']:<8} {r['parsing_success']}/{r['total_responses']} ({r['success_rate']:.1f}%){'':<5} {r['avg_confidence']:.3f}")
    
    # Save summary
    summary_file = os.path.join(args.output_dir, 'experiment_summary.txt')
    with open(summary_file, 'w') as f:
        f.write("Verbalized Prompting Experiment Summary\n")
        f.write("="*80 + "\n\n")
        f.write(f"Num samples: {args.num_samples}\n")
        f.write(f"Model: {args.model_id}\n")
        f.write(f"Responses per image: {params['no_of_responses_sampled_per_image']}\n\n")
        f.write(f"{'Method':<20} {'Format':<8} {'Parsing Success':<20} {'Avg Confidence':<15}\n")
        f.write("-"*80 + "\n")
        for r in results_summary:
            f.write(f"{r['method']:<20} {r['format']:<8} {r['parsing_success']}/{r['total_responses']} ({r['success_rate']:.1f}%){'':<5} {r['avg_confidence']:.3f}\n")
    
    print(f"\n✅ Summary saved to: {summary_file}")
    print(f"✅ All results saved to: {args.output_dir}")
    
    # Recommendation
    print("\n" + "="*80)
    print("NEXT STEPS")
    print("="*80)
    print("1. Review parsing success rates - choose the format (XML/JSON) that works best")
    print("2. Compare verbalized confidence with actual accuracy")
    print("3. Generate calibration metrics (ECE, reliability diagrams)")
    print("4. Compare with token-level uncertainty methods")
    print("5. Scale up to full VQA dataset with best-performing method")
    

if __name__ == "__main__":
    main()
