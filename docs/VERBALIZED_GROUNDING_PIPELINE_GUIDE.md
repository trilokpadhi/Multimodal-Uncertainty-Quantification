# Verbalized Confidence + Grounding Calibration Pipeline

## Overview

This unified pipeline evaluates **verbalized confidence scores** from Vision-Language Models (VLMs) combined with **visual grounding** for improved calibration.

### What It Does

1. **Loads verbalized confidence** from methods like CoT, VCAP, Top-K, Self-Reflection
2. **Loads grounding scores** from models like SAM, Llama 3.2V, Qwen VL
3. **Computes baseline ECE** for each verbalized method (no grounding)
4. **Applies exponent calibration**: `calibrated = baseline × grounding^(1/T) + C`
5. **Optimizes T and C** to minimize ECE on calibration set (20% of data)
6. **Evaluates on test set** (80% of data) and generates reliability diagrams

### Output

For each verbalized method, you get:
- **1 baseline ECE** (verbalized confidence alone)
- **N calibrated ECE scores** (one per grounding model)

**Example with 2 verbalized methods + 3 grounding models:**
- CoT baseline: 1 ECE
- CoT + SAM: 1 ECE
- CoT + Llama32: 1 ECE
- CoT + Qwen: 1 ECE
- VCAP baseline: 1 ECE
- VCAP + SAM: 1 ECE
- VCAP + Llama32: 1 ECE
- VCAP + Qwen: 1 ECE
- **Total: 8 ECE scores**

---

## Quick Start

### 1. Make the script executable

```bash
chmod +x run_verbalized_grounding_evaluation.sh
```

### 2. Edit the configuration (if needed)

Open `run_verbalized_grounding_evaluation.sh` and update these paths:

```bash
# Verbalized prompting result directories
VERBALIZED_DIRS=(
    "verbalized_outputs_baseline_cot/all_results"
    "verbalized_outputs_vcap/all_results"
)

# Grounding model result directories
GROUNDING_DIRS=(
    "runs_vqa6/.../grounding"
    "runs_vqa6/.../grounding_with_llama32_11B"
    "runs_vqa6/.../grounding_with_qwen_vl"
)
```

### 3. Run the pipeline

```bash
bash run_verbalized_grounding_evaluation.sh
```

---

## Manual Execution

If you prefer to run the Python script directly:

```bash
python src2/evaluate_verbalized_with_grounding.py \
    --verbalized_dirs \
        verbalized_outputs_baseline_cot/all_results \
        verbalized_outputs_vcap/all_results \
    --grounding_dirs \
        runs_vqa6/llava_vqa_grounding/grounding \
        runs_vqa6/llava_vqa_grounding/grounding_with_llama32_11B \
        runs_vqa6/llava_vqa_grounding/grounding_with_qwen_vl \
    --output_dir verbalized_evaluation_results \
    --dataset vqa_random_1000
```

---

## Expected Input Format

### Verbalized Prompting Results

Pickle files in format:
```python
{
    'question_ids': ['321476001'],
    'answers': ['yes'],  # Ground truth
    'response_0': {
        'verbalized_confidence': 0.85,  # [0, 1]
        'parsed_answer': 'yes',
        'parsing_successful': True
    }
}
```

### Grounding Results

Pickle files in format:
```python
{
    'question_id': '321476001',
    'response_0': {
        'grounding_sam_score': 0.75,  # [0, 1] or "yes"/"no"
        # OR
        'llama_32_response': 'yes',
        # OR
        'qwen_vl_response': 1.0
    }
}
```

The pipeline automatically:
- Converts binary responses ("yes"/"no") to scores (1.0/0.0)
- Handles different naming conventions for grounding scores
- Min-max scales all scores to [0, 1]

---

## Output Files

### 1. `evaluation_summary.csv`

Summary table with ECE scores:

| Verbalized_Method | Grounding_Model | ECE | Best_T | Best_C | N_Questions |
|-------------------|-----------------|-----|--------|--------|-------------|
| Baseline Cot | None (Baseline) | 0.235 | - | - | 1000 |
| Baseline Cot | SAM | 0.045 | 12.5 | 0.1 | 800 |
| Baseline Cot | Llama32 11B | 0.032 | 8.3 | 0.05 | 800 |
| Baseline Cot | Qwen VL | 0.038 | 15.2 | 0.15 | 800 |
| VCAP | None (Baseline) | 0.198 | - | - | 1000 |
| VCAP | SAM | 0.041 | 10.1 | 0.12 | 800 |
| ... | ... | ... | ... | ... | ... |

### 2. `reliability_*.png`

Reliability diagrams for each combination:
- X-axis: Confidence
- Y-axis: Accuracy
- Multiple curves: Baseline vs Calibrated
- ECE displayed in legend

Example filenames:
- `reliability_Baseline_Cot_SAM.png`
- `reliability_Baseline_Cot_Llama32_11B.png`
- `reliability_VCAP_Qwen_VL.png`

---

## Calibration Method

### Formula

```python
calibrated_confidence = (baseline_confidence × grounding_score^(1/T)) + C
```

### Parameters

- **T (Temperature)**: Controls grounding influence
  - Low T (e.g., 1-10): Grounding has strong impact
  - High T (e.g., 50-100): Grounding has minimal impact
  - Grid search: 500 values in [0.1, 100]

- **C (Offset)**: Adjusts overall confidence level
  - Positive C: Increases confidence
  - Negative C: Decreases confidence
  - Grid search: 51 values in [0, 0.5]

### Optimization

- **Split**: 20% calibration, 80% evaluation
- **Objective**: Minimize ECE on calibration set
- **Method**: Exhaustive grid search
- **Validation**: 5-fold cross-validation (optional)

---

## Troubleshooting

### Issue: No common questions between verbalized and grounding

**Symptom**: "No common questions between X and Y"

**Cause**: Question IDs don't match between datasets

**Solution**:
1. Check question ID format in both datasets
2. Ensure they're extracted correctly in the loading functions
3. Try adding debug prints to see actual IDs:
   ```python
   print(vdf['question_id'].head())
   print(gdf['question_id'].head())
   ```

### Issue: Grounding scores not found

**Symptom**: "No valid data extracted" for grounding

**Cause**: Script can't find grounding score keys in pickle files

**Solution**:
1. Inspect a sample pickle file:
   ```python
   import pickle
   with open('grounding/sample.pkl', 'rb') as f:
       print(pickle.load(f))
   ```
2. Update the `load_grounding_results()` function to include your score key

### Issue: Low parsing success rate

**Symptom**: "Parsing success rate: 45% (450/1000)"

**Cause**: XML/JSON parsing failures in verbalized responses

**Solution**:
- Check the raw outputs: `decoded_outputs` field
- The pipeline still uses data even with parsing failures (uses raw output)
- For better results, improve prompt engineering for cleaner structured outputs

---

## Advanced Usage

### Add Support for New Grounding Models

Edit `load_grounding_results()` in `evaluate_verbalized_with_grounding.py`:

```python
# Add your new score key here
for key in ['grounding_sam_score', 'llama_32_response', 'qwen_vl_response',
           'your_new_score_key']:  # ← Add here
    if key in response:
        grounding_score = response[key]
        break
```

### Modify Calibration Parameters

Edit parameter candidates in `evaluate_verbalized_with_grounding()`:

```python
# Default
T_candidates = np.linspace(0.1, 100, 500)  # 500 values
C_candidates = np.linspace(0, 0.5, 51)     # 51 values

# Finer grid (slower but more accurate)
T_candidates = np.linspace(0.1, 100, 1000)  # 1000 values
C_candidates = np.linspace(0, 1.0, 101)     # 101 values

# Coarser grid (faster but less accurate)
T_candidates = np.linspace(0.1, 100, 100)   # 100 values
C_candidates = np.linspace(0, 0.5, 21)      # 21 values
```

### Change Calibration/Evaluation Split

Edit the split ratio in `evaluate_verbalized_with_grounding()`:

```python
# Default: 20% calibration, 80% evaluation
df_calib = df.sample(frac=0.2, random_state=42)

# Alternative: 30% calibration, 70% evaluation
df_calib = df.sample(frac=0.3, random_state=42)
```

---

## Expected Runtime

- **1000 questions, 2 verbalized methods, 3 grounding models**:
  - Loading: ~30 seconds
  - Calibration: ~5 minutes per combination (6 combinations)
  - Plotting: ~10 seconds per diagram
  - **Total**: ~30-35 minutes

- **Factors affecting speed**:
  - Number of T × C candidates (default: 500 × 51 = 25,500 evaluations per combination)
  - Number of questions
  - Number of method × grounding combinations

---

## Comparison with Baseline Methods

### Our Method (Grounding-Based Calibration)
- **Baseline**: Verbalized confidence (e.g., CoT outputs "85% confident")
- **Grounding**: Visual grounding score validates if response is visually supported
- **Calibration**: Combine using exponent formula with learned T and C
- **Result**: Significantly lower ECE (0.03-0.05 typical)

### Pure Verbalized Methods (No Grounding)
- **Baseline**: Verbalized confidence only
- **Result**: Higher ECE (0.15-0.30 typical) due to overconfidence

### Key Insight
Grounding acts as a **gating mechanism** that reduces confidence when responses lack visual support, leading to better-calibrated predictions.

---

## Citation

If you use this pipeline, please cite:

```bibtex
@article{your_paper_2026,
  title={Multimodal Uncertainty Quantification with Grounding-Based Calibration},
  author={Your Name},
  journal={arXiv preprint},
  year={2026}
}
```

---

## Questions?

For issues or questions, please:
1. Check the troubleshooting section above
2. Inspect intermediate outputs (pickle files, CSV)
3. Add debug prints to trace execution
4. Contact the maintainer

---

**Last Updated**: February 23, 2026
