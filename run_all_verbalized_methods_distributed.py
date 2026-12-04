#!/usr/bin/env python3
"""
Run all verbalized prompting methods on VQA dataset with data parallelism
Distributes questions across multiple GPUs using torch.distributed
Uses HuggingFace transformers for llava-hf models
"""

import os
import sys

# Fix protobuf/sentencepiece conflict
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'

import torch
import torch.distributed as dist
import pickle
import argparse
import yaml
import shutil
from pathlib import Path
from tqdm import tqdm
from PIL import Image

sys.path.append('./src2')

# Import transformers for llava-hf models
from transformers import AutoProcessor, LlavaForConditionalGeneration

# Import all verbalized methods
from inference_utils import (
    generate_explanations_MM_baseline_cot,
    generate_explanations_MM_topk,
    generate_explanations_MM_vcap,
    generate_explanations_MM_self_reflection
)


def load_model(model_id, device):
    """Load LLaVA model using HuggingFace transformers with AutoProcessor"""
    print(f"[Rank {dist.get_rank()}] Loading model: {model_id}")
    
    # Use HuggingFace transformers loader with AutoProcessor
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id, 
        torch_dtype=torch.float16, 
        low_cpu_mem_usage=True
    ).to(device)
    
    # Use AutoProcessor - this handles <image> tokens correctly for llava-hf models
    processor = AutoProcessor.from_pretrained(model_id)
    
    model.eval()
    
    print(f"[Rank {dist.get_rank()}] ✅ Model loaded on {device}")
    return model, processor


def load_vqa_data_distributed(data_config, rank, world_size):
    """Load VQA data and split by rank"""
    import json
    import glob
    
    # Only rank 0 prints file loading messages
    verbose = (rank == 0)
    
    # Get paths from config
    root_dir = data_config.get('root_dir', './datasets_/VQA')
    question_file = data_config.get('question_file')
    annotation_file = data_config.get('annotation_file')
    
    # If specific files provided, use them
    if question_file and annotation_file:
        questions_path = os.path.join(root_dir, question_file)
        annotations_path = os.path.join(root_dir, annotation_file)
    else:
        # Otherwise search for timestamped files
        search_patterns = [
            f'{root_dir}/v2/questions/v2_OpenEnded_mscoco_val2014_questions_*_*.json',
            './questions/v2_OpenEnded_mscoco_val2014_questions_*_*.json'
        ]
        
        questions_path = None
        for pattern in search_patterns:
            matches = glob.glob(pattern)
            if matches:
                questions_path = sorted(matches)[-1]
                break
        
        if questions_path is None:
            raise FileNotFoundError("Could not find filtered VQA questions file!")
        
        annotation_patterns = [
            f'{root_dir}/v2/annotations/v2_mscoco_val2014_annotations_*_*.json',
            './annotations/v2_mscoco_val2014_annotations_*_*.json'
        ]
        
        annotations_path = None
        for pattern in annotation_patterns:
            matches = glob.glob(pattern)
            if matches:
                annotations_path = sorted(matches)[-1]
                break
        
        if annotations_path is None:
            raise FileNotFoundError("Could not find VQA annotations file!")
    
    if verbose:
        print(f"Loading questions from: {questions_path}")
    
    with open(questions_path, 'r') as f:
        questions_data = json.load(f)
    
    if verbose:
        print(f"Loading annotations from: {annotations_path}")
    
    with open(annotations_path, 'r') as f:
        annotations_data = json.load(f)
    
    # Create answer mapping
    answer_map = {}
    for ann in annotations_data['annotations']:
        qid = str(ann['question_id'])
        if 'most_common_answer' in ann:
            answer_map[qid] = ann['most_common_answer']
        else:
            answer_map[qid] = ann['answers'][0]['answer'] if ann['answers'] else 'unknown'
    
    # Get number of samples from config
    num_samples = data_config.get('samples', len(questions_data['questions']))
    
    # Take first N samples and split by rank
    all_samples = questions_data['questions'][:num_samples]
    
    # Split: rank gets indices [rank, rank+world_size, rank+2*world_size, ...]
    rank_samples = all_samples[rank::world_size]
    
    # Format for inference
    samples = []
    image_dir = data_config.get('image_dir', 'val2014')
    
    for q in rank_samples:
        image_id = q['image_id']
        possible_paths = [
            f'{root_dir}/v2/images/{image_dir}/COCO_{image_dir}_{image_id:012d}.jpg',
            f'{root_dir}/v2/images/train2014/COCO_train2014_{image_id:012d}.jpg',
            f'{root_dir}/v2/images/val2014/COCO_val2014_{image_id:012d}.jpg',
            f'./{image_dir}/COCO_{image_dir}_{image_id:012d}.jpg',
            f'./train2014/COCO_train2014_{image_id:012d}.jpg',
            f'./val2014/COCO_val2014_{image_id:012d}.jpg'
        ]
        
        img_path = None
        for p in possible_paths:
            if os.path.exists(p):
                img_path = p
                break
        
        if img_path is None:
            print(f"[Rank {rank}] ⚠️  Warning: Image not found for {image_id}, skipping...")
            continue
        
        qid = str(q['question_id'])
        samples.append({
            'image_path': img_path,
            'question_id': qid,
            'question': q['question'],
            'answer': answer_map.get(qid, 'unknown')
        })
    
    print(f"[Rank {rank}] ✅ Loaded {len(samples)} samples (out of {num_samples} total)")
    return samples


def load_slake_data_distributed(data_config, rank, world_size):
    """Load SLAKE data and split by rank"""
    from datasets import load_dataset
    
    verbose = (rank == 0)
    
    # Load SLAKE dataset directly from HuggingFace (includes images)
    if verbose:
        print(f"Loading SLAKE dataset from HuggingFace (mdwiratathya/SLAKE-vqa-english)...")
    
    dataset = load_dataset("mdwiratathya/SLAKE-vqa-english")
    
    # Get the split (default: test)
    split = data_config.get('split', 'test')
    if split not in dataset:
        raise ValueError(f"Split '{split}' not found. Available: {list(dataset.keys())}")
    
    split_data = dataset[split]
    
    if verbose:
        print(f"Loaded {len(split_data)} samples from {split} split")
    
    # Get number of samples
    num_samples = data_config.get('samples', len(split_data))
    all_samples = list(split_data)[:num_samples]
    
    # Split by rank
    rank_samples = all_samples[rank::world_size]
    
    # Format for inference
    samples = []
    for idx, item in enumerate(rank_samples):
        # Images are already PIL Image objects from HuggingFace
        samples.append({
            'image_path': item['image'],  # PIL Image object, not file path
            'question_id': f"slake_{split}_{rank}_{idx}",  # Generate unique ID
            'question': item['question'],
            'answer': item['answer']
        })
    
    if verbose:
        print(f"[Rank {rank}] ✅ Loaded {len(samples)} SLAKE samples")
        print(f"[Rank {rank}] → Images are PIL objects from HuggingFace cache")
    
    return samples


def run_method_on_sample(method_name, method_fn, model, processor, sample_data, params, config_logging, output_format):
    """Run a single method on a single sample"""
    # Create sample dict in expected format
    sample = {
        'image_paths': [sample_data['image_path']],
        'question_ids': [sample_data['question_id']],
        'qids': [sample_data['question_id']],  # Medical methods use 'qids'
        'promptified_questions': [sample_data['question']],
        'answers': [sample_data['answer']]
    }
    
    try:
        # Medical methods use separate tokenizer and image_processor
        is_medical = method_name.endswith('_med')
        
        if method_name == 'topk':
            result_file = method_fn(
                model=model,
                processor=processor,
                sample=sample,
                rank=dist.get_rank(),
                params=params,
                config_logging=config_logging,
                k=3,
                output_format=output_format
            )
        elif is_medical:
            # Medical methods expect tokenizer and image_processor separately
            result_file = method_fn(
                model=model,
                tokenizer=processor.tokenizer,
                image_processor=processor.image_processor,
                sample=sample,
                rank=dist.get_rank(),
                params=params,
                config_logging=config_logging,
                output_format=output_format
            )
        else:
            result_file = method_fn(
                model=model,
                processor=processor,
                sample=sample,
                rank=dist.get_rank(),
                params=params,
                config_logging=config_logging,
                output_format=output_format
            )
        return True
    except Exception as e:
        print(f"[Rank {dist.get_rank()}] ❌ Error on question {sample_data['question_id']} with {method_name}: {e}")
        return False


def verbalized_pipeline_distributed(config):
    """Main distributed pipeline"""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    
    # Set device
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"
    
    # Load model
    model_id = config['mm_model']['model_path']
    model, processor = load_model(model_id, device)
    
    # Load data for this rank (supports VQA and SLAKE datasets)
    dataset_type = config['data'].get('dataset', 'vqa').lower()
    
    if dataset_type == 'slake':
        samples = load_slake_data_distributed(
            data_config=config['data'],
            rank=rank,
            world_size=world_size
        )
    else:  # Default to VQA
        samples = load_vqa_data_distributed(
            data_config=config['data'],
            rank=rank,
            world_size=world_size
        )
    
    # Parameters from config
    params = {
        'temperature': config['mm_model'].get('temperature', 0.7),
        'top_p': config['mm_model'].get('top_p', 0.9),
        'num_beams': config['mm_model'].get('num_beams', 1),
        'max_new_tokens': config['mm_model'].get('max_new_tokens', 512),
        'no_of_responses_sampled_per_image': config['mm_model'].get('no_of_responses_sampled_per_image', 1)
    }
    
    # Create output directory for this rank
    base_output_dir = config['logging']['explanation_dir']
    rank_output_dir = os.path.join(base_output_dir, f'rank_{rank}')
    os.makedirs(rank_output_dir, exist_ok=True)
    
    config_logging = {
        'explanation_dir': rank_output_dir
    }
    
    # Define methods
    methods = {
        'baseline_cot': generate_explanations_MM_baseline_cot,
        'topk': generate_explanations_MM_topk,
        'vcap': generate_explanations_MM_vcap,
        'self_reflection': generate_explanations_MM_self_reflection
    }
    
    # Filter methods if specified in config
    verbalized_config = config.get('verbalized_prompting', {})
    method_filter = verbalized_config.get('methods', 'all')
    
    if method_filter != 'all':
        # Handle both list and comma-separated string formats
        if isinstance(method_filter, list):
            method_names = [m.strip() for m in method_filter]
        else:
            method_names = [m.strip() for m in method_filter.split(',')]
        methods = {k: v for k, v in methods.items() if k in method_names}
    
    # Determine format from config
    output_format = verbalized_config.get('format', 'xml')
    
    # Run all methods on all samples for this rank
    total_tasks = len(samples) * len(methods)
    completed = 0
    
    print(f"\n[Rank {rank}] Processing {len(samples)} samples with {len(methods)} methods")
    print(f"[Rank {rank}] Total tasks: {total_tasks}")
    
    for sample_data in tqdm(samples, desc=f"Rank {rank}", position=rank):
        for method_name, method_fn in methods.items():
            success = run_method_on_sample(
                method_name=method_name,
                method_fn=method_fn,
                model=model,
                processor=processor,
                sample_data=sample_data,
                params=params,
                config_logging=config_logging,
                output_format=output_format
            )
            if success:
                completed += 1
            
            # Clear cache
            torch.cuda.empty_cache()
    
    print(f"[Rank {rank}] ✅ Completed {completed}/{total_tasks} tasks")
    
    # Synchronize
    dist.barrier()
    
    # Rank 0 merges results
    if rank == 0:
        print("\n" + "="*80)
        print("Merging results from all ranks...")
        print("="*80)
        
        # Create main output directory
        merged_dir = config['logging']['explanation_dir']
        all_results_dir = os.path.join(merged_dir, 'all_results')
        os.makedirs(all_results_dir, exist_ok=True)
        
        # Count and copy files from each rank
        total_files = 0
        for r in range(world_size):
            rank_dir = os.path.join(merged_dir, f'rank_{r}')
            if os.path.exists(rank_dir):
                files = [f for f in os.listdir(rank_dir) if f.endswith('.pkl')]
                print(f"  Rank {r}: {len(files)} files")
                
                # Copy files to all_results/
                for f in files:
                    src = os.path.join(rank_dir, f)
                    dst = os.path.join(all_results_dir, f)
                    shutil.copy2(src, dst)
                
                total_files += len(files)
        
        print(f"\n✅ Merged {total_files} pickle files into: {all_results_dir}/")
        print(f"✅ Original rank-specific results preserved in: {merged_dir}/rank_*/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to config YAML file')
    parser.add_argument('--gpus', type=int, default=4, help='number of GPUs to use for distributed processing   (default: 4)')
    args = parser.parse_args()
    
    # Initialize distributed
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    
    # Validate GPU count
    if rank == 0:
        print(f"\n{'='*80}")
        print(f"🚀 Distributed Training Initialized")
        print(f"{'='*80}")
        print(f"  World Size (Total Processes): {world_size}")
        print(f"  Expected GPUs: {args.gpus}")
        print(f"  Available CUDA devices: {torch.cuda.device_count()}")
        print(f"{'='*80}\n")
        
        if world_size != args.gpus:
            print(f"⚠️  WARNING: Expected {args.gpus} GPUs but got {world_size} processes!")
            print(f"⚠️  Make sure to launch with: torchrun --nproc_per_node={args.gpus}")
        else:
            print(f"✅ All {world_size} GPUs are configured correctly!\n")
    
    # Synchronize before starting
    dist.barrier()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    verbalized_pipeline_distributed(config)
    
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
