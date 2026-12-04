"""
Test script for Bayesian Grounding with MC Dropout

This script tests the MC Dropout implementation on a single sample
to verify that:
1. Dropout layers are properly enabled at inference time
2. Multiple forward passes produce different results
3. Uncertainty estimates are computed correctly
"""

import torch
import numpy as np
from transformers import pipeline
from PIL import Image
import sys
import os

# Add src2 to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src2'))


def enable_mc_dropout(model):
    """Enable MC Dropout for Bayesian inference."""
    model.eval()
    dropout_count = 0
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Dropout):
            module.train()
            dropout_count += 1
            print(f"  ✓ Enabled dropout: {name}")
    return dropout_count


def test_mc_dropout():
    print("="*70)
    print("Testing Bayesian Grounding with MC Dropout")
    print("="*70)
    
    # 1. Load model using pipeline - EXACTLY like main_grounding_gdsam.py
    print("\n1. Loading Grounding DINO model...")
    model_id = "IDEA-Research/grounding-dino-tiny"
    
    if not torch.cuda.is_available():
        print("   ✗ CUDA not available. This test requires GPU.")
        return False
    
    # Use CUDA device string, exactly like main_grounding_gdsam.py
    torch.cuda.set_device(0)
    device = "cuda:0"
    print(f"   Device: {device}")
    
    object_detector = pipeline(
        model=model_id,
        task="zero-shot-object-detection",
        device=device
    )
    object_detector.model = object_detector.model.half().to(device)
    
    print("   ✓ Model loaded successfully")
    
    # 2. Enable MC Dropout
    print("\n2. Enabling MC Dropout...")
    dropout_count = enable_mc_dropout(object_detector.model)
    print(f"   ✓ Total dropout layers enabled: {dropout_count}")
    
    if dropout_count == 0:
        print("\n   ⚠ WARNING: No dropout layers found!")
        print("   This model may not benefit from MC Dropout.")
        return False
    
    # 3. Create a dummy image
    print("\n3. Creating test image...")
    # Create a simple colored image
    img = Image.new('RGB', (640, 480), color=(73, 109, 137))
    print("   ✓ Test image created (640x480)")
    
    # 4. Run MC Dropout inference
    print("\n4. Running MC Dropout inference...")
    text = "a blue background."
    n_samples = 10
    threshold = 0.01
    
    print(f"   Text prompt: '{text}'")
    print(f"   Number of samples: {n_samples}")
    print(f"   Threshold: {threshold}")
    
    all_scores = []
    
    with torch.no_grad():
        with torch.cuda.amp.autocast():  # Use autocast for half precision
            for i in range(n_samples):
                # Run detection with pipeline
                results = object_detector(
                    img,
                    candidate_labels=[text],
                    threshold=threshold
                )
                
                # Get max score
                if len(results) > 0:
                    max_score = max([r['score'] for r in results])
                else:
                    max_score = 0.0
                
                all_scores.append(max_score)
                
                if (i + 1) % 5 == 0:
                    print(f"   Progress: {i+1}/{n_samples} samples")
    
    # 5. Compute statistics
    print("\n5. Computing uncertainty estimates...")
    scores_array = np.array(all_scores)
    mean_score = scores_array.mean()
    std_score = scores_array.std()
    variance_score = scores_array.var()
    min_score = scores_array.min()
    max_score = scores_array.max()
    
    print(f"   Mean score:     {mean_score:.4f}")
    print(f"   Std deviation:  {std_score:.4f}")
    print(f"   Variance:       {variance_score:.4f}")
    print(f"   Min score:      {min_score:.4f}")
    print(f"   Max score:      {max_score:.4f}")
    print(f"   Range:          {max_score - min_score:.4f}")
    
    # 6. Verify variability
    print("\n6. Verifying MC Dropout behavior...")
    
    # Check if scores are not all the same
    unique_scores = len(np.unique(scores_array))
    print(f"   Unique scores: {unique_scores}/{n_samples}")
    
    if unique_scores == 1:
        print("   ✗ FAILED: All scores are identical!")
        print("   This suggests dropout is NOT active during inference.")
        return False
    elif unique_scores < n_samples * 0.5:
        print("   ⚠ WARNING: Low variability in scores")
        print("   Dropout may not be working as expected.")
        return False
    else:
        print("   ✓ PASSED: Scores show variability (dropout is working)")
    
    # Check if std is non-zero
    if std_score < 1e-6:
        print("   ✗ FAILED: Standard deviation is near zero!")
        return False
    else:
        print(f"   ✓ PASSED: Non-zero uncertainty (std={std_score:.4f})")
    
    print("\n" + "="*70)
    print("✓ MC Dropout implementation is working correctly!")
    print("="*70)
    
    return True


if __name__ == "__main__":
    try:
        success = test_mc_dropout()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
