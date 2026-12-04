# Verbalized Prompting + Grounding Calibration Guide

## Overview

This guide explains the complete pipeline for **grounding-based calibration** of verbalized confidence scores in VLMs. The calibration method combines verbalized confidence (from prompting methods) with visual grounding scores to produce well-calibrated uncertainty estimates.

## Calibration Method

**Exponent Calibration with Offset:**
```python
calibrated_confidence = (verbalized_confidence × grounding_score^(1/T)) + C
```

**Components:**
- `verbalized_confidence`: Confidence from prompting methods (CoT, Top-K, VCAP, Self-Reflection)
- `grounding_score`: Visual grounding confidence from GDSAM/Llama32/Qwen/CLIP
- `T`: Temperature parameter [0.1, 100] - controls grounding influence
- `C`: Offset parameter [0, 0.5] - adjusts overall confidence level
- Both T and C are optimized via grid search to minimize ECE

## Current Status

### Completed Verbalized Methods
- ✅ **Top-K** (1000 samples) - `verbalized_outputs_topk/all_results/`
- ✅ **Self-Reflection** (1000 samples) - `verbalized_outputs_self_reflection/all_results/`

### Pending Verbalized Methods
- ⏳ **Baseline CoT** - Run: `bash launch_verbalized_distributed.sh configs/verbalized_vqa_baseline_cot.yaml`
- ⏳ **VCAP** - Run: `bash launch_verbalized_distributed.sh configs/verbalized_vqa_vcap.yaml`

## Pipeline Steps

### Step 1: Run Grounding Models (4 models × 2 methods = 8 experiments)

The grounding models validate whether model-generated responses are visually supported:

1. **GDSAM** (GroundingDINO + SAM) - Segmentation-based grounding
2. **Llama 3.2V 11B** - VLM-based yes/no verification
3. **Qwen VL 2.5 7B** - VLM-based yes/no verification
4. **CLIP** - Image-text similarity

**For Top-K:**
```bash
bash launch_grounding.sh gdsam configs/grounding_topk_vqa.yaml 4
bash launch_grounding.sh qwen configs/grounding_topk_vqa.yaml 4
bash launch_grounding.sh llama32 configs/grounding_topk_vqa.yaml 4
bash launch_grounding.sh clip configs/grounding_topk_vqa.yaml 4
```

**For Self-Reflection:**
```bash
bash launch_grounding.sh gdsam configs/grounding_self_reflection_vqa.yaml 4
bash launch_grounding.sh qwen configs/grounding_self_reflection_vqa.yaml 4
bash launch_grounding.sh llama32 configs/grounding_self_reflection_vqa.yaml 4
bash launch_grounding.sh clip configs/grounding_self_reflection_vqa.yaml 4
```

**What happens:**
- Each command runs distributed grounding with 4 GPUs via torchrun
- Processes all 1000 samples from `verbalized_outputs_{method}/all_results/`
- Saves grounding scores to `verbalized_outputs_{method}_grounded/{model}/`
- Each grounding model adds its scores to the pickle files

**Expected runtime:** ~2-4 hours per grounding model per method
- GDSAM: Fastest (~1-2 hours)
- Llama32/Qwen: Slower (~2-4 hours, VLM inference)
- CLIP: Fast (~1 hour)

**Output structure:**
```
verbalized_outputs_topk_grounded/
├── gdsam/
│   └── *.pkl (grounding scores from GDSAM)
├── llama32_11b/
│   └── *.pkl (grounding scores from Llama 3.2V)
├── qwen_vl_25_7b/
│   └── *.pkl (grounding scores from Qwen VL)
└── clip/
    └── *.pkl (grounding scores from CLIP)
```

### Step 2: Evaluate Calibration

After grounding completes, evaluate calibrated confidence:

```bash
bash run_verbalized_calibration_eval.sh
```

**What happens:**
1. Loads verbalized confidence scores from `verbalized_outputs_{method}/all_results/`
2. Loads grounding scores from `verbalized_outputs_{method}_grounded/{model}/`
3. For each combination (method × grounding):
   - Computes baseline ECE (verbalized confidence only)
   - Applies exponent calibration: `verbalized × grounding^(1/T) + C`
   - Grid search over T ∈ [0.1, 100] and C ∈ [0, 0.5]
   - Optimizes on 20% calibration set, evaluates on 80% test set
   - Generates reliability diagrams
4. Saves results to timestamped directory

**Output:**
```
verbalized_grounding_evaluation_20260224_HHMMSS/
├── combined_calibration_summary.csv          # All results in one file
├── topk_gdsam/
│   ├── evaluation_summary.csv               # Metrics for this combination
│   ├── reliability_diagram_baseline.png     # Before calibration
│   └── reliability_diagram_calibrated.png   # After calibration
├── topk_llama32_11b/
│   └── ...
├── topk_qwen_vl_25_7b/
│   └── ...
├── self_reflection_gdsam/
│   └── ...
└── ... (8 subdirectories total for 2 methods × 4 grounding)
```

**Evaluation Metrics:**
- **ECE (Expected Calibration Error)**: Gap between confidence and accuracy (lower is better)
- **MCE (Maximum Calibration Error)**: Worst-case bin error
- **Accuracy**: Answer correctness vs. ground truth
- **Optimal T, C**: Best temperature and offset parameters

### Step 3: Analyze Results

**View summary of all calibrations:**
```bash
cat verbalized_grounding_evaluation_*/combined_calibration_summary.csv | column -t -s, | less -S
```

**View reliability diagrams:**
```bash
ls verbalized_grounding_evaluation_*/*/reliability_*.png
```

**Expected improvements:**
- Baseline ECE: ~0.20-0.50 (verbalized confidence alone)
- Calibrated ECE: ~0.01-0.05 (with grounding, 80-95% reduction)

## Configuration Files

### Grounding Configs
- `configs/grounding_topk_vqa.yaml` - Top-K grounding settings
- `configs/grounding_self_reflection_vqa.yaml` - Self-Reflection grounding settings

### Scripts
- `launch_grounding.sh` - Distributed grounding launcher (existing script)
- `run_verbalized_calibration_eval.sh` - Evaluate calibration for all combinations

### Python Scripts
- `src2/main_grounding_gdsam.py` - GDSAM grounding implementation
- `src2/main_grounding_llama32.py` - Llama 3.2V grounding implementation
- `src2/main_grounding_qwen_VL.py` - Qwen VL grounding implementation
- `src2/main_grounding_clip.py` - CLIP grounding implementation
- `src2/evaluate_verbalized_with_grounding.py` - Calibration evaluation script

## Quick Start

**Run grounding for each method:**

```bash
# Top-K grounding (run all 4 models)
bash launch_grounding.sh gdsam configs/grounding_topk_vqa.yaml 4
bash launch_grounding.sh qwen configs/grounding_topk_vqa.yaml 4
bash launch_grounding.sh llama32 configs/grounding_topk_vqa.yaml 4
bash launch_grounding.sh clip configs/grounding_topk_vqa.yaml 4

# Self-Reflection grounding (run all 4 models)
bash launch_grounding.sh gdsam configs/grounding_self_reflection_vqa.yaml 4
bash launch_grounding.sh qwen configs/grounding_self_reflection_vqa.yaml 4
bash launch_grounding.sh llama32 configs/grounding_self_reflection_vqa.yaml 4
bash launch_grounding.sh clip configs/grounding_self_reflection_vqa.yaml 4

# After all grounding completes, evaluate calibration
bash run_verbalized_calibration_eval.sh
```

## Troubleshooting

**Issue: "Config not found"**
- Make sure you're in the project root directory
- Check that config files exist: `ls configs/grounding_*.yaml`

**Issue: "No valid verbalized outputs found"**
- Run verbalized prompting first: `bash launch_verbalized_distributed.sh configs/verbalized_vqa_topk.yaml`
- Check output directories: `ls verbalized_outputs_*/all_results/`

**Issue: Grounding fails with "directory not found"**
- Check that `explanation_dir` in config points to correct directory
- Ensure `all_results/` folder exists and has pickle files

**Issue: Out of GPU memory**
- Reduce `NUM_GPUS` in scripts (default: 4)
- Run grounding models sequentially instead of in parallel
- Use smaller grounding model (GDSAM uses least memory)

## Expected Results

Based on previous experiments (from readme.md):

| Baseline Method | Grounding Model | Baseline ECE | Calibrated ECE | Improvement |
|----------------|-----------------|--------------|----------------|-------------|
| Lexical Similarity | Llama 3.2V 11B | 0.237 | 0.008 | 96.6% |
| Num Clusters | Llama 3.2V 11B | 0.657 | 0.009 | 98.6% |
| Any Baseline | Qwen VL 2.5 7B | ~0.3-0.5 | 0.028-0.053 | ~90% |

**Best grounding models (historically):**
1. **Llama 3.2V 11B** - Most accurate calibration (ECE: 0.008-0.009)
2. **Qwen VL 2.5 7B** - Strong performance (ECE: 0.028-0.053)
3. **GDSAM** - Good for clear objects, medical images
4. **CLIP** - General purpose, reasonable performance

## References

- **Paper**: See `2506.21408v1.pdf` for theoretical background
- **Implementation**: `src2/main_reliability_diagram_final_metric_march12.py` (original calibration code)
- **README**: Main project readme has detailed calibration framework overview
