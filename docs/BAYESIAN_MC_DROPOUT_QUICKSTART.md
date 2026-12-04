# Bayesian Grounding Quick Start Guide

## TL;DR

Replace temperature scaling with MC Dropout for Bayesian uncertainty in grounding:

```bash
# 1. Test the implementation
python test_bayesian_mc_dropout.py

# 2. Run on your data (4 GPUs)
./launch_bayesian_grounding_distributed.sh configs/bayesian_grounding_vqa.yaml 4

# 3. Check results
# Output: runs_vqa6/.../grounding_bayesian_mc_dropout/grounding_bayesian_*.pkl
```

## What Changed?

### Before (Temperature Scaling)
```python
# Single forward pass
score = model(image, text)

# Post-process calibration
calibrated = score * (gr_score ** (1/T)) + C
```

### After (MC Dropout)
```python
# Multiple forward passes with dropout
scores = []
for _ in range(n_samples):
    score = model(image, text)  # Dropout active
    scores.append(score)

# Uncertainty from variance
mean = np.mean(scores)
std = np.std(scores)  # This is the uncertainty!
```

## Why MC Dropout?

| Feature | Temperature Scaling | MC Dropout |
|---------|-------------------|------------|
| Calibration needed? | ✅ Yes (requires validation set) | ❌ No |
| Uncertainty type | Empirical | Epistemic (Bayesian) |
| Model changes | None | Enable dropout at inference |
| Computation | 1× forward pass | n× forward passes |
| Output | Single score | Mean + uncertainty |

## Step-by-Step

### 1. Verify Setup

```bash
# Check you have the model
python -c "from transformers import AutoModelForZeroShotObjectDetection; \
           print('✓ Model available')"

# Test MC Dropout
python test_bayesian_mc_dropout.py
```

Expected output:
```
✓ Model loaded successfully
✓ Total dropout layers enabled: X
✓ PASSED: Scores show variability (dropout is working)
✓ MC Dropout implementation is working correctly!
```

### 2. Configure

Edit `configs/bayesian_grounding_vqa.yaml`:

```yaml
bayesian:
  n_samples: 10  # Start with 10, increase for better accuracy

logging:
  explanation_dir: "path/to/your/explanations"
  grounding_dir_bayesian_mc_dropout: "path/to/output"
```

### 3. Run

```bash
# Non-distributed (1 GPU) - for testing
python src2/main_grounding_bayesian_mc_dropout.py \
    --config configs/bayesian_grounding_vqa.yaml \
    --no_distributed

# Distributed (4 GPUs) - for production
./launch_bayesian_grounding_distributed.sh configs/bayesian_grounding_vqa.yaml 4
```

### 4. Check Output

```python
import pickle
import numpy as np

# Load result
result = pickle.load(open('grounding_bayesian_123456.pkl', 'rb'))

# Check one response
r = result['response_0']
print(f"Mean score: {r['grounding_mc_dropout_mean']:.3f}")
print(f"Uncertainty: {r['grounding_mc_dropout_std']:.3f}")

# High std = uncertain, Low std = confident
```

## Choosing n_samples

| n_samples | Speed | Accuracy | Use Case |
|-----------|-------|----------|----------|
| 5 | Fast | Low | Quick testing |
| 10 | Medium | Good | Default, balanced |
| 20 | Slow | Better | Production |
| 50-100 | Very slow | Best | Research, final eval |

**Rule of thumb**: Start with 10, double if uncertainty estimates seem noisy.

## Common Issues

### Issue 1: "No dropout layers found"

Check model architecture:
```python
from transformers import AutoModelForZeroShotObjectDetection
model = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny")
for name, m in model.named_modules():
    if isinstance(m, torch.nn.Dropout):
        print(f"Found: {name}")
```

If no dropout found, the model doesn't support MC Dropout naturally.

### Issue 2: "All scores identical"

Dropout not active. Check:
```python
model.eval()  # ✓ Model in eval mode
for m in model.modules():
    if isinstance(m, torch.nn.Dropout):
        print(m.training)  # Should print True
```

### Issue 3: "Too slow"

Reduce n_samples or use fewer responses:
```yaml
bayesian:
  n_samples: 5  # Reduce from 10

mm_model:
  no_of_responses_sampled_per_image: 10  # Reduce from 20
```

## Comparison with Temperature Scaling

```python
# Load both results
bayesian = pickle.load(open('grounding_bayesian_123.pkl', 'rb'))
tempscale = pickle.load(open('grounding_456.pkl', 'rb'))

# Compare
r_bay = bayesian['response_0']
r_temp = tempscale['response_0']

print("Bayesian MC Dropout:")
print(f"  Mean: {r_bay['grounding_mc_dropout_mean']:.3f}")
print(f"  Uncertainty: {r_bay['grounding_mc_dropout_std']:.3f}")

print("\nTemperature Scaling:")
print(f"  Score: {r_temp['grounding_with_gd_score']:.3f}")
# Note: No uncertainty estimate available
```

## Next Steps

1. **Evaluate calibration**: Compare ECE with temperature scaling
2. **Analyze uncertainty**: Study when std is high/low
3. **Threshold tuning**: Use uncertainty for adaptive thresholds
4. **Ensemble**: Combine with other uncertainty methods

## Files Reference

- **Main script**: `src2/main_grounding_bayesian_mc_dropout.py`
- **Config**: `configs/bayesian_grounding_vqa.yaml`
- **Launch script**: `launch_bayesian_grounding_distributed.sh`
- **Test script**: `test_bayesian_mc_dropout.py`
- **Full docs**: `BAYESIAN_GROUNDING_MC_DROPOUT_README.md`

## Support

If you encounter issues:

1. Run the test script: `python test_bayesian_mc_dropout.py`
2. Check logs: `inference_bayesian_log.log`
3. Verify config paths in YAML file
4. Check GPU memory: `nvidia-smi`
