#!/usr/bin/env python3
"""
Normalize CLIP/BioMedCLIP grounding scores to 0-1 range using min-max normalization.

Automatically detects whether the scores are from CLIP or BioMedCLIP and normalizes accordingly.

Usage:
    python normalize_clip_scores.py <clip_grounding_dir>
    
Example:
    python normalize_clip_scores.py outputs_feb_25/vcap_grounded/clip/
    python normalize_clip_scores.py outputs_feb_25/llava_med_baseline_cot_slake_grounded/biomedclip/
"""

import os
import sys
import pickle
import numpy as np
from tqdm import tqdm


def normalize_clip_scores(clip_dir):
    """
    Apply min-max normalization to CLIP scores across all samples.
    
    Two-pass approach:
    1. First pass: Load all scores to find global min and max
    2. Second pass: Normalize and update files
    """
    
    if not os.path.exists(clip_dir):
        print(f"Error: Directory not found: {clip_dir}")
        return
    
    pkl_files = sorted([f for f in os.listdir(clip_dir) if f.endswith('.pkl')])
    
    if len(pkl_files) == 0:
        print(f"Error: No pickle files found in {clip_dir}")
        return
    
    print(f"Found {len(pkl_files)} files in {clip_dir}")
    
    # ========================================
    # PASS 1: Collect all CLIP/BioMedCLIP scores
    # ========================================
    print("\n[Pass 1/2] Collecting scores...")
    all_scores = []
    score_type = None  # Will detect automatically: 'clip' or 'biomedclip'
    
    for pkl_file in tqdm(pkl_files, desc="  Loading scores"):
        pkl_path = os.path.join(clip_dir, pkl_file)
        
        try:
            with open(pkl_path, 'rb') as f:
                sample = pickle.load(f)
            
            # Auto-detect score type and get the averaged score
            score = None
            if 'avg_biomedclip_score' in sample:
                score = sample['avg_biomedclip_score']
                score_type = 'biomedclip'
            elif 'avg_clip_score' in sample:
                score = sample['avg_clip_score']
                score_type = 'clip'
            elif 'response_0' in sample:
                if 'biomedclip_score' in sample['response_0']:
                    score = sample['response_0']['biomedclip_score']
                    score_type = 'biomedclip'
                elif 'clip_score' in sample['response_0']:
                    score = sample['response_0']['clip_score']
                    score_type = 'clip'
            
            if score is None:
                continue
            
            all_scores.append(score)
            
        except Exception as e:
            print(f"  Warning: Error loading {pkl_file}: {e}")
            continue
    
    if len(all_scores) == 0:
        print("Error: No valid CLIP/BioMedCLIP scores found")
        return
    
    # Compute global min and max
    min_score = min(all_scores)
    max_score = max(all_scores)
    mean_score = np.mean(all_scores)
    std_score = np.std(all_scores)
    
    score_name = 'BioMedCLIP' if score_type == 'biomedclip' else 'CLIP'
    print(f"\n[Statistics - {score_name}]")
    print(f"  Samples:   {len(all_scores)}")
    print(f"  Min score: {min_score:.4f}")
    print(f"  Max score: {max_score:.4f}")
    print(f"  Mean:      {mean_score:.4f}")
    print(f"  Std:       {std_score:.4f}")
    
    if max_score == min_score:
        print("\nWarning: All scores are identical. Normalization not needed.")
        return
    
    # ========================================
    # PASS 2: Normalize and update files
    # ========================================
    print(f"\n[Pass 2/2] Normalizing scores to [0, 1]...")
    
    updated_count = 0
    
    for pkl_file in tqdm(pkl_files, desc="  Updating files"):
        pkl_path = os.path.join(clip_dir, pkl_file)
        
        try:
            with open(pkl_path, 'rb') as f:
                sample = pickle.load(f)
            
            # Get the raw score (auto-detect type)
            raw_score = None
            if score_type == 'biomedclip':
                if 'avg_biomedclip_score' in sample:
                    raw_score = sample['avg_biomedclip_score']
                elif 'response_0' in sample and 'biomedclip_score' in sample['response_0']:
                    raw_score = sample['response_0']['biomedclip_score']
            else:  # clip
                if 'avg_clip_score' in sample:
                    raw_score = sample['avg_clip_score']
                elif 'response_0' in sample and 'clip_score' in sample['response_0']:
                    raw_score = sample['response_0']['clip_score']
            
            if raw_score is None:
                continue
            
            # Min-max normalize to [0, 1]
            normalized_score = (raw_score - min_score) / (max_score - min_score)
            
            # Update the file with normalized score
            if score_type == 'biomedclip':
                sample['biomedclip_score_raw'] = raw_score
                sample['biomedclip_score_normalized'] = normalized_score
                
                # Update response_0 for evaluation compatibility
                if 'response_0' not in sample:
                    sample['response_0'] = {}
                sample['response_0']['biomedclip_score'] = normalized_score
                sample['response_0']['biomedclip_score_raw'] = raw_score
            else:  # clip
                sample['clip_score_raw'] = raw_score
                sample['clip_score_normalized'] = normalized_score
                
                # Update response_0 for evaluation compatibility
                if 'response_0' not in sample:
                    sample['response_0'] = {}
                sample['response_0']['clip_score'] = normalized_score
                sample['response_0']['clip_score_raw'] = raw_score
            
            # Save updated file
            with open(pkl_path, 'wb') as f:
                pickle.dump(sample, f)
            
            updated_count += 1
            
        except Exception as e:
            print(f"  Warning: Error processing {pkl_file}: {e}")
            continue
    
    print(f"\n[Complete] Successfully normalized {updated_count}/{len(pkl_files)} files")
    print(f"  Raw scores:        [{min_score:.4f}, {max_score:.4f}]")
    print(f"  Normalized scores: [0.0000, 1.0000]")


def main():
    if len(sys.argv) != 2:
        print("Usage: python normalize_clip_scores.py <clip_grounding_dir>")
        print("\nExample:")
        print("  python normalize_clip_scores.py outputs_feb_25/vcap_grounded/clip/")
        print("  python normalize_clip_scores.py outputs_feb_25/baseline_cot_grounded/clip/")
        sys.exit(1)
    
    clip_dir = sys.argv[1]
    normalize_clip_scores(clip_dir)


if __name__ == "__main__":
    main()
