"""
Bayesian Grounding with MC Dropout for Grounding DINO

This script implements Monte Carlo Dropout for uncertainty quantification in grounding.
Instead of using temperature scaling (post-processing), we enable dropout at inference time
and run multiple forward passes to estimate epistemic uncertainty.

Key differences from previous approach:
- Old: Single forward pass + temperature scaling calibration
- New: Multiple forward passes with dropout enabled + uncertainty estimates (mean, variance, std)
"""

import os
import logging
import argparse
import yaml
import torch
import torch.distributed as dist
from tqdm import tqdm
import pickle
from transformers import pipeline, AutoProcessor, AutoModelForMaskGeneration
from inference_utils import generate_grounded_segmentation_mc_dropout

# ------------------------------------------------------------------
# Logging setup
logging.basicConfig(filename='inference_bayesian_log.log', level=logging.INFO)


def enable_mc_dropout(model):
    """
    Enable Monte Carlo Dropout for Bayesian inference.
    
    Sets model to eval mode first (to freeze BatchNorm, etc.),
    then selectively enables dropout layers for MC sampling.
    
    This is the correct implementation as confirmed by PyTorch maintainers:
    - First call model.eval() to set everything to eval mode
    - Then call .train() only on Dropout modules
    
    Args:
        model: PyTorch model
    
    Returns:
        model: Model with MC Dropout enabled
    """
    model.eval()  # First set everything to eval mode
    
    dropout_count = 0
    # Then find and enable dropout layers
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Dropout):
            module.train()  # Re-enable dropout for MC sampling
            dropout_count += 1
            print(f"Enabled MC Dropout for layer: {name}")
    
    print(f"Total dropout layers enabled: {dropout_count}")
    return model


def grounding_inference_pipeline(config, rank, world_size):
    """
    Main inference pipeline for Bayesian grounding with MC Dropout.
    
    Process:
    1. Load Grounding DINO with MC Dropout enabled
    2. Load SAM for segmentation (optional)
    3. For each explanation file:
       - Run MC Dropout inference (n_samples forward passes)
       - Compute mean, variance, std of detection scores
       - Save results with uncertainty estimates
    """
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"

    # 1) Load Grounding DINO model using pipeline API
    print(f"Rank {rank}: Loading Grounding DINO model from {config['grounding']['detector_id']}")
    
    # Load using pipeline (matches existing codebase)
    object_detector = pipeline(
        model=config['grounding']['detector_id'],
        task="zero-shot-object-detection",
        device=device
    )
    object_detector.model = object_detector.model.half().to(device)
    
    # Enable MC Dropout on the underlying model
    print(f"Rank {rank}: Enabling MC Dropout on Grounding DINO")
    object_detector.model = enable_mc_dropout(object_detector.model)
    
    # Load SAM for segmentation (optional, based on config)
    segmentator = None
    processor_sam = None
    if config['grounding'].get('use_sam', True):
        print(f"Rank {rank}: Loading SAM model for segmentation")
        segmentator = AutoModelForMaskGeneration.from_pretrained(
            config['grounding']['segmenter_id']
        ).half().to(device)
        processor_sam = AutoProcessor.from_pretrained(config['grounding']['segmenter_id'])

    # 2) Get the full list of .pkl files, then create a subset for each rank
    all_files = os.listdir(config['logging']['explanation_dir'])
    all_files = sorted(all_files)
    subset_files = all_files[rank::world_size]

    print(f"Rank {rank}: Processing {len(subset_files)} files out of {len(all_files)} total")

    # 3) Iterate over the subset of files for this rank
    for file in tqdm(subset_files, desc=f"Rank {rank} processing"):
        path = os.path.join(config['logging']['explanation_dir'], file)
        with open(path, 'rb') as f:
            sample = pickle.load(f)

        # Get question ID (handle both VQA and other datasets)
        question_id = sample.get('question_ids', sample.get('qids', [None]))[0]
        print(f"Rank {rank} - Processing question {question_id}")

        # 4) Bayesian Grounding with MC Dropout
        generate_grounded_segmentation_mc_dropout(
            sample_explanations_file_name=file,
            threshold=config['grounding']['threshold'],
            object_detector=object_detector,
            segmentator=segmentator,
            processor_sam=processor_sam,
            rank=rank,
            config_logging=config['logging'],
            n_samples=config['bayesian'].get('n_samples', 10),
            use_sam=config['grounding'].get('use_sam', True)
        )


def main():
    parser = argparse.ArgumentParser(
        description="Bayesian Grounding with MC Dropout for Grounding DINO"
    )
    parser.add_argument(
        '--config', 
        type=str, 
        default='configs/bayesian_grounding_vqa.yaml',
        help='Path to the config file'
    )
    parser.add_argument(
        '--no_distributed', 
        action='store_true',
        help='Run without distributed mode'
    )
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as file:
        config = yaml.safe_load(file)

    if args.no_distributed:
        print("Running in non-distributed mode")
        grounding_inference_pipeline(config, rank=0, world_size=1)
    else:
        print("Running in distributed mode")
        # 1. Initialize the process group
        dist.init_process_group(backend="nccl")

        # 2. Determine the local rank and world size
        rank = dist.get_rank()
        world_size = dist.get_world_size()

        print(f"Initialized process group: rank {rank}/{world_size}")

        # 4. Run the distributed inference pipeline
        grounding_inference_pipeline(config, rank, world_size)

        # 5. Barrier + Cleanup
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
