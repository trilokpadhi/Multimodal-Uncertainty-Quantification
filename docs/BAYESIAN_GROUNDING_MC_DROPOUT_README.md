# Bayesian Grounding with MC Dropout

## Overview

This implementation uses **Monte Carlo Dropout (MC Dropout)** for Bayesian uncertainty quantification in grounding models, specifically Grounding DINO.

### Key Difference from Previous Approach

| Aspect | Previous (Temperature Scaling) | New (MC Dropout) |
|--------|-------------------------------|------------------|
| **When** | Post-processing calibration | During inference |
| **Method** | Single forward pass + temperature scaling formula | Multiple forward passes with dropout enabled |
| **What it calibrates** | `new_conf = (conf * (gr_score^(1/T))) + C` | Model's internal uncertainty |
| **Uncertainty type** | Empirical calibration | Epistemic (model) uncertainty |
| **Parameters** | Temperature T, offset C | Number of samples n_samples |
| **Output** | Single calibrated confidence score | Mean, variance, std of scores |

## How MC Dropout Works

### 1. Enable Dropout at Inference Time

Unlike standard inference (where dropout is disabled), MC Dropout keeps dropout layers active:

```python
model.eval()  # Freeze BatchNorm, etc.
for module in model.modules():
    if isinstance(module, torch.nn.Dropout):
        module.train()  # Re-enable dropout
```

### 2. Multiple Forward Passes

Run the model **n_samples** times with different dropout masks:

```python
for i in range(n_samples):
    outputs = model(inputs)  # Dropout randomly drops units
    scores.append(extract_score(outputs))
```

### 3. Compute Uncertainty Estimates

```python
mean_score = np.mean(scores)
std_score = np.std(scores)
variance_score = np.var(scores)
```

- **Mean**: Best estimate of the score
- **Std/Variance**: Uncertainty (higher = less confident)

## Model Details

### Grounding DINO Version

```yaml
model_id: "IDEA-Research/grounding-dino-tiny"
```

This is the same model used in previous experiments, ensuring fair comparison.

### Dropout Layers

Grounding DINO-tiny contains dropout layers in its transformer architecture. MC Dropout leverages these existing layers for uncertainty estimation.

## Usage

### 1. Single GPU (Non-distributed)

```bash
python src2/main_grounding_bayesian_mc_dropout.py \
    --config configs/bayesian_grounding_vqa.yaml \
    --no_distributed
```

### 2. Multi-GPU (Distributed)

```bash
# Using the launch script (4 GPUs)
./launch_bayesian_grounding_distributed.sh configs/bayesian_grounding_vqa.yaml 4

# Or manually with torchrun
torchrun --nproc_per_node=4 \
    src2/main_grounding_bayesian_mc_dropout.py \
    --config configs/bayesian_grounding_vqa.yaml
```

### 3. Configuration

Edit `configs/bayesian_grounding_vqa.yaml`:

```yaml
bayesian:
  method: "mc_dropout"
  n_samples: 10  # Number of forward passes

grounding:
  detector_id: "IDEA-Research/grounding-dino-tiny"
  threshold: 0.01
  use_sam: true  # Enable SAM segmentation
```

#### Key Parameters

- **n_samples**: Number of MC dropout samples
  - **10**: Fast, reasonable uncertainty estimates
  - **20**: Better accuracy, moderate computation
  - **50-100**: High accuracy, slow

## Output Format

Each processed question generates a pickle file with:

```python
{
    'question_id': '321476001',
    'bayesian_method': 'mc_dropout',
    'n_samples': 10,
    'response_0': {
        'decoded_outputs': 'yes',
        
        # MC Dropout results
        'grounding_mc_dropout_mean': 0.75,        # Mean score
        'grounding_mc_dropout_std': 0.12,         # Standard deviation
        'grounding_mc_dropout_variance': 0.014,   # Variance
        'grounding_mc_dropout_best_score': 0.83,  # Best single score
        'grounding_mc_dropout_scores': [0.75, 0.78, ...],  # All scores
        'grounding_mc_dropout_n_samples': 10,
        
        # Optional: SAM segmentation
        'grounding_mc_dropout_sam_score': 0.76
    },
    'response_1': { ... },
    ...
}
```

## Comparison: Temperature Scaling vs MC Dropout

### Temperature Scaling (Previous)

**Pros:**
- Fast (single forward pass)
- Simple post-processing
- No model modifications needed

**Cons:**
- Requires calibration set + grid search for T and C
- Doesn't capture model uncertainty
- Formula is hand-crafted

### MC Dropout (New)

**Pros:**
- Captures epistemic uncertainty
- Principled Bayesian approach
- No calibration set needed (uncertainty from dropout)
- Variance/std directly measure uncertainty

**Cons:**
- Slower (n_samples × forward pass time)
- Requires dropout in model architecture
- More memory for multiple passes

## Theoretical Background

MC Dropout approximates Bayesian inference by treating dropout as approximate variational inference:

```
p(y|x) ≈ (1/T) Σ p(y|x, θ_t)
```

where θ_t are different dropout masks sampled at inference time.

**Reference:**
- Gal, Y., & Ghahramani, Z. (2016). "Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning." ICML.

## Next Steps

### 1. Run Experiments

```bash
# Run Bayesian grounding
./launch_bayesian_grounding_distributed.sh configs/bayesian_grounding_vqa.yaml

# Compare with temperature scaling results
python src2/compare_uncertainty_methods.py \
    --bayesian_dir runs_vqa6/.../grounding_bayesian_mc_dropout \
    --tempscale_dir runs_vqa6/.../grounding_with_gdsam
```

### 2. Evaluate Calibration

Use the existing calibration evaluation scripts but with MC Dropout scores:

```python
# Instead of temperature-scaled scores
calibrated_conf = conf * (gr_score ** (1/T)) + C

# Use MC Dropout mean and uncertainty
mean_conf = mc_dropout_mean
uncertainty = mc_dropout_std
```

### 3. Analyze Uncertainty

```python
import pickle
import numpy as np

results = pickle.load(open('grounding_bayesian_123456.pkl', 'rb'))
response = results['response_0']

print(f"Mean score: {response['grounding_mc_dropout_mean']:.3f}")
print(f"Uncertainty (std): {response['grounding_mc_dropout_std']:.3f}")
print(f"Variance: {response['grounding_mc_dropout_variance']:.3f}")

# High std = model is uncertain
# Low std = model is confident
```

## Troubleshooting

### Q: "No dropout layers found"

**A:** Grounding DINO should have dropout layers. Check:
```python
for name, module in model.named_modules():
    if isinstance(module, torch.nn.Dropout):
        print(f"Found: {name}")
```

If none found, the model architecture may not have dropout. Consider:
1. Using a different model checkpoint
2. Adding dropout layers manually
3. Using other Bayesian methods (e.g., ensemble)

### Q: "Results are identical across samples"

**A:** Dropout may not be enabled. Verify:
```python
model.training  # Should be False
dropout_layer.training  # Should be True
```

### Q: "Too slow"

**A:** Reduce `n_samples` in config:
- For testing: `n_samples: 5`
- For production: `n_samples: 10-20`

## Files Created

1. **`src2/main_grounding_bayesian_mc_dropout.py`**: Main script
2. **`src2/inference_utils.py`**: Added `generate_grounded_segmentation_mc_dropout()` and `detect_mc_dropout()`
3. **`configs/bayesian_grounding_vqa.yaml`**: Configuration file
4. **`launch_bayesian_grounding_distributed.sh`**: Launch script
5. **`BAYESIAN_GROUNDING_MC_DROPOUT_README.md`**: This file
