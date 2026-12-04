# Verbalized Prompting Evaluation Workflow

This document outlines the complete workflow for evaluating verbalized prompting methods on VQA dataset.

## Prerequisites ✅

- [x] VQA dataset downloaded and filtered
- [x] LLaVA model tested
- [x] 4 verbalized methods implemented in `inference_utils.py`
- [x] Test script validated

## Workflow Steps

### Step 1: Initial Testing (30 min)

Test all methods on a small sample to identify the best format (XML vs JSON).

```bash
# Test all 4 methods × 2 formats on 10 samples
python run_all_verbalized_methods.py \
    --num_samples 10 \
    --methods all \
    --formats both \
    --output_dir ./verbalized_outputs_test

# Expected output: 
# - 8 result files (4 methods × 2 formats)
# - Parsing success rates for each method/format combination
# - Average confidence scores
```

**Expected Results:**
- Parsing success rate: 60-90% (depends on model's instruction-following)
- Identify which format (XML/JSON) has higher parsing success


---

### Step 2: Calibration Evaluation (20 min)

Evaluate how well verbalized confidence correlates with actual accuracy.

```bash
# Evaluate calibration for all methods
python evaluate_verbalized_calibration.py \
    --results_dir ./verbalized_outputs_test \
    --output_dir ./calibration_results_test

# Expected output:
# - ECE (Expected Calibration Error) for each method
# - Reliability diagrams (plots)
# - Calibration summary CSV
```

**What to look for:**
- **Low ECE** (< 0.1): Well-calibrated confidence
- **High ECE** (> 0.2): Overconfident or underconfident
- **Reliability diagram**: Points close to diagonal = good calibration


---

### Step 3: Choose Best Method (Decision Point)

Based on Steps 1-2, choose the best method:

| Criterion | What to Check |
|-----------|---------------|
| **Parsing Success** | > 80% success rate |
| **Calibration (ECE)** | Lower is better (< 0.15) |
| **Accuracy** | Higher is better |
| **Inference Cost** | Single-stage (CoT, Top-K) faster than two-stage (VCAP, Self-Reflection) |

**Example Decision:**
```
Results:
- Baseline CoT (JSON): 85% parsing, ECE=0.12, Accuracy=0.65 ✅ BEST
- Top-K (JSON): 80% parsing, ECE=0.15, Accuracy=0.63
- VCAP (JSON): 90% parsing, ECE=0.18, Accuracy=0.67 (but 2x slower)
- Self-Reflection (JSON): 88% parsing, ECE=0.14, Accuracy=0.66 (but 2x slower)

Decision: Use Baseline CoT (JSON) - good balance of speed, parsing, and calibration
```


---

### Step 4: Scale Up to Full Dataset (2-4 hours)

Run the best method on the full filtered VQA dataset.

```bash
# Run best method on full dataset
python run_all_verbalized_methods.py \
    --num_samples 1000 \
    --methods baseline_cot \
    --formats json \
    --output_dir ./verbalized_outputs_full

# Evaluate calibration on full dataset
python evaluate_verbalized_calibration.py \
    --results_dir ./verbalized_outputs_full \
    --output_dir ./calibration_results_full
```

**Expected Output:**
- 1000 samples × 3 responses = 3000 predictions
- Final ECE on full dataset
- Final accuracy
- Reliability diagram


---

### Step 5: Compare with Baseline Uncertainty Methods (Optional)

If you have existing uncertainty quantification methods (token probabilities, entropy, etc.), compare them.

```bash
# First, run baseline inference (standard method without verbalized prompting)
# Assuming you have: ./outputs/baseline_results.pkl

python compare_uncertainty_methods.py \
    --baseline_file ./outputs/baseline_results.pkl \
    --verbalized_file ./verbalized_outputs_full/explanations_baseline_cot_json_*.pkl \
    --output_dir ./comparison_results
```

**What to Check:**
- Correlation between verbalized confidence and token probability
- Which method has better calibration?
- Do they capture different types of uncertainty?


---

### Step 6: Generate Final Report

Create a summary of all results:

```bash
# Generate comprehensive evaluation report
python generate_verbalized_report.py \
    --calibration_dir ./calibration_results_full \
    --comparison_dir ./comparison_results \
    --output_file ./VERBALIZED_PROMPTING_RESULTS.md
```

(You'll need to create this report generation script based on your needs)


---

## Quick Start Commands

```bash
# 1. Quick test (10 samples, ~10 min)
python run_all_verbalized_methods.py --num_samples 10 --methods all --formats both --output_dir ./test_outputs

# 2. Evaluate calibration
python evaluate_verbalized_calibration.py --results_dir ./test_outputs --output_dir ./test_calibration

# 3. Choose best method, then scale up (1000 samples, ~2 hours)
python run_all_verbalized_methods.py --num_samples 1000 --methods baseline_cot --formats json --output_dir ./full_outputs

# 4. Final calibration evaluation
python evaluate_verbalized_calibration.py --results_dir ./full_outputs --output_dir ./final_calibration
```


---

## Expected Timeline

| Step | Duration | GPU Hours |
|------|----------|-----------|
| Initial testing (10 samples × 8 methods) | 30 min | 0.5 |
| Calibration evaluation | 10 min | 0 (CPU) |
| Full dataset (1000 samples × 1 method) | 2-3 hours | 2-3 |
| Comparison analysis | 20 min | 0 (CPU) |
| **Total** | **3-4 hours** | **2.5-3.5** |


---

## Troubleshooting

### Issue: Low Parsing Success Rate (< 60%)

**Possible Causes:**
- Model not following instruction format well
- Prompt needs refinement

**Solutions:**
1. Try the other format (if XML fails, try JSON)
2. Add more few-shot examples in the prompt
3. Increase `max_new_tokens` to give model more space
4. Lower `temperature` (0.3-0.5) for more deterministic outputs

### Issue: High ECE (> 0.2)

**Possible Causes:**
- Model is overconfident or underconfident
- Not enough samples for calibration

**Solutions:**
1. Apply temperature scaling on confidence scores
2. Collect more samples
3. Try different verbalized methods (e.g., Self-Reflection may be better calibrated)

### Issue: Very Low Accuracy (< 0.4)

**Possible Causes:**
- Model struggling with VQA task
- Wrong evaluation protocol

**Solutions:**
1. Check VQA answer matching logic (should match if ≥3/10 annotators agree)
2. Try different base model (e.g., LLaVA-1.6 or larger model)
3. Check if questions are too difficult


---

## Key Metrics to Report

When writing up results, report these metrics:

| Metric | Description | Target |
|--------|-------------|--------|
| **Parsing Success** | % of responses successfully parsed | > 80% |
| **Accuracy** | Overall VQA accuracy | > 0.50 |
| **ECE** | Expected Calibration Error | < 0.15 |
| **Avg Confidence** | Mean verbalized confidence | 0.6-0.8 |
| **Correlation with Token Prob** | Pearson r | 0.3-0.7 |


---

## Integration into Main Pipeline

Once you've identified the best method, integrate it into your main pipeline:

```python
# In your main inference script
from src2.inference_utils import generate_explanations_MM_baseline_cot

# Add verbalized prompting option
if config.get('use_verbalized_confidence', False):
    result_file = generate_explanations_MM_baseline_cot(
        model=model,
        processor=processor,
        sample=sample,
        rank=rank,
        params=params,
        config_logging=config_logging,
        output_format='json'  # Use best-performing format
    )
else:
    # Use standard inference
    result_file = generate_explanations_MM(...)
```


---

## Next Research Directions

After completing this workflow, consider:

1. **Ensemble Methods**: Combine verbalized confidence with token-level uncertainty
2. **Selective Prediction**: Use confidence to decide when to abstain
3. **Active Learning**: Use uncertainty to select samples for annotation
4. **Multi-modal Grounding**: Combine verbalized confidence with visual grounding scores
5. **Cross-dataset Evaluation**: Test on SLAKE medical dataset


---

## File Structure After Workflow

```
Multimodal-Uncertainty-Quantification/
├── run_all_verbalized_methods.py          # Step 1: Run all methods
├── evaluate_verbalized_calibration.py     # Step 2: Evaluate calibration
├── compare_uncertainty_methods.py         # Step 5: Compare methods
├── verbalized_outputs_test/               # Test results (10 samples)
│   ├── explanations_baseline_cot_xml_*.pkl
│   ├── explanations_baseline_cot_json_*.pkl
│   ├── explanations_topk_xml_*.pkl
│   └── ...
├── verbalized_outputs_full/               # Full results (1000 samples)
│   └── explanations_baseline_cot_json_*.pkl
├── calibration_results_test/              # Test calibration analysis
│   ├── reliability_baseline_cot_json.png
│   ├── calibration_summary.csv
│   └── ...
├── calibration_results_full/              # Full calibration analysis
│   ├── reliability_baseline_cot_json.png
│   ├── calibration_summary.csv
│   └── ...
└── comparison_results/                     # Method comparison
    ├── comparison_scatter.png
    ├── comparison_distributions.png
    └── correlation_summary.txt
```


---

## Questions Before You Start?

**Q: Which method should I start with?**  
A: Start with Baseline CoT (simplest, fastest). Only try two-stage methods (VCAP, Self-Reflection) if single-stage methods don't work well.

**Q: XML or JSON?**  
A: Test both! Different models follow different formats better. LLaVA often works better with JSON.

**Q: How many samples to test?**  
A: 10 samples for initial testing, 100-1000 for final evaluation.

**Q: What if parsing always fails?**  
A: Try adding explicit few-shot examples in the prompt, or use regex to extract confidence even from malformed output.


---

**Ready to start? Run Step 1! 🚀**

```bash
python run_all_verbalized_methods.py --num_samples 10 --methods all --formats both --output_dir ./verbalized_outputs_test
```
