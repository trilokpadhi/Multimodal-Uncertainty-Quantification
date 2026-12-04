# Bayesian MC Dropout - Confidence Scores Summary

## 📊 What You Have Now

**File**: `my_outputs_vqa_bayesian_mc_dropout/merged_scaled_all_baselines.csv`
- **989 questions** from VQA dataset
- **61 columns** with all metrics
- **10 calibrated confidence scores** (2 baselines × 5 grounding models)

---

## 🎯 Available Confidence Scores

### 1. BASELINE CONFIDENCE (No Grounding)
These are your original uncertainty metrics without any grounding:

| Metric | Column Name | Description |
|--------|-------------|-------------|
| **Lexical Similarity** | `lexical_similarity_mean_min_max_scaled` | Average pairwise ROUGE-L similarity of responses |
| **Num Clusters** | `num_clusters_mean_min_max_scaled` | Number of semantic clusters (via entailment) |

---

### 2. GROUNDING SCORES (Standalone)
These are confidence scores from different grounding models:

| Grounding Model | Column Name | Method |
|-----------------|-------------|--------|
| **Bayesian MC Dropout** ⭐ | `grounding_bayesian_mc_dropout_processed_mean_min_max_scaled` | **Your new method!** Mean of 10 MC Dropout forward passes |
| **Grounding SAM** | `grounding_grounding_sam_processed_mean_min_max_scaled` | Grounding DINO + SAM segmentation scores |
| **LLaMA 3.2V 11B** | `grounding_llama32_11b_processed_mean_min_max_scaled` | VLM binary grounding (yes/no) |
| **Qwen VL 2.5 7B** | `grounding_qwen_vl_25_7B_processed_mean_min_max_scaled` | VLM binary grounding (yes/no) |
| **CLIP** | `grounding_clip_processed_mean_min_max_scaled` | CLIP similarity scores |

---

### 3. CALIBRATED CONFIDENCE ⭐ (Baseline × Grounding)
These combine baseline confidence with grounding scores for better calibration:

**Formula**: `Calibrated_Confidence = Baseline_Confidence × Grounding_Score`

#### With Lexical Similarity Baseline:
- `calibrated_lexical_similarity_mean_with_bayesian_mc_dropout_min_max_scaled` ⭐
- `calibrated_lexical_similarity_mean_with_sam_min_max_scaled`
- `calibrated_lexical_similarity_mean_with_llama32_11b_min_max_scaled`
- `calibrated_lexical_similarity_mean_with_qwen_vl_25_7B_min_max_scaled`
- `calibrated_lexical_similarity_mean_with_clip_min_max_scaled`

#### With Num Clusters Baseline:
- `calibrated_num_clusters_mean_with_bayesian_mc_dropout_min_max_scaled` ⭐
- `calibrated_num_clusters_mean_with_sam_min_max_scaled`
- `calibrated_num_clusters_mean_with_llama32_11b_min_max_scaled`
- `calibrated_num_clusters_mean_with_qwen_vl_25_7B_min_max_scaled`
- `calibrated_num_clusters_mean_with_clip_min_max_scaled`

---

## 🚀 How to Use These Scores

### Step 1: Plot Reliability Diagrams

Compare different confidence scores to see which gives best calibration:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv('my_outputs_vqa_bayesian_mc_dropout/merged_scaled_all_baselines.csv')

# Choose confidence scores to compare
confidence_columns = [
    'lexical_similarity_mean_min_max_scaled',  # Baseline
    'calibrated_lexical_similarity_mean_with_bayesian_mc_dropout_min_max_scaled',  # Bayesian
    'calibrated_lexical_similarity_mean_with_sam_min_max_scaled',  # SAM
    'calibrated_lexical_similarity_mean_with_llama32_11b_min_max_scaled',  # LLaMA
]

# Accuracy column
accuracy_col = 'accuracy_mean'
```

### Step 2: Compute ECE (Expected Calibration Error)

Use `main_reliability_diagram_final_metric_march12.py` or compute manually:

```python
def compute_ece(confidences, accuracies, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (confidences >= bins[i]) & (confidences < bins[i + 1])
        bin_size = np.sum(in_bin)
        if bin_size > 0:
            bin_acc = np.mean(accuracies[in_bin])
            bin_conf = np.mean(confidences[in_bin])
            ece += (bin_size / len(confidences)) * abs(bin_acc - bin_conf)
    return ece
```

### Step 3: Temperature Scaling Calibration

Apply temperature scaling to further improve calibration:
- Split data into calibration (20%) and evaluation (80%) sets
- Find optimal temperature T that minimizes ECE on calibration set
- Apply to evaluation set: `calibrated_conf = baseline_conf^(1/T)`

---

## 📈 Recommended Comparisons

### For Your Paper/Experiments:

1. **Baseline vs Bayesian MC Dropout**
   - Compare: `lexical_similarity_mean_min_max_scaled` 
   - vs: `calibrated_lexical_similarity_mean_with_bayesian_mc_dropout_min_max_scaled`

2. **Bayesian MC Dropout vs Other Grounding Methods**
   - Compare all: `calibrated_lexical_similarity_mean_with_*_min_max_scaled`
   - Show that MC Dropout gives better calibration than SAM/LLaMA/Qwen/CLIP

3. **With Temperature Scaling**
   - Apply temperature scaling on top of calibrated confidences
   - Show further improvement

4. **Uncertainty Analysis**
   - Use `grounding_bayesian_mc_dropout_std` and `grounding_bayesian_mc_dropout_variance`
   - Analyze epistemic uncertainty from MC Dropout

---

## 🎯 Key Findings to Show

1. **Calibration Improvement**: Does Bayesian MC Dropout reduce ECE compared to baseline?
2. **Better than SAM**: Does MC Dropout outperform deterministic grounding (SAM)?
3. **Better than VLMs**: Does it outperform LLaMA/Qwen grounding?
4. **Uncertainty Estimates**: MC Dropout provides std/variance - other methods don't
5. **Scalability**: MC Dropout is faster than querying VLMs (LLaMA, Qwen)

---

## 📝 Next Steps

### 1. Generate Reliability Diagrams
```bash
# Adapt and run
python src2/main_reliability_diagram_final_metric_march12.py
```

### 2. Compare All Methods
Create a summary table showing ECE for each method

### 3. Statistical Tests
Run significance tests to show improvements are statistically significant

---

## 💡 Tips

- **Best baseline**: Lexical similarity usually performs better than num_clusters
- **MC Dropout strength**: Provides uncertainty estimates (std, variance) that other methods don't
- **Efficiency**: MC Dropout is much faster than querying VLMs for every response
- **N samples**: You used 10 samples - could try 5, 20, 50 for ablation study

---

## 🔍 Column Name Decoder

If you see long column names like:
- `calibrated_lexical_similarity_mean_with_bayesian_mc_dropout_processed_min_max_scaled`

It means:
- `calibrated_` = This is baseline × grounding
- `lexical_similarity` = Which baseline
- `bayesian_mc_dropout` = Which grounding model
- `min_max_scaled` = Normalized to [0, 1]

---

**Generated on**: February 19, 2026
**Dataset**: VQA v2 (989 questions, 20 responses each)
**MC Dropout samples**: 10 forward passes per image
