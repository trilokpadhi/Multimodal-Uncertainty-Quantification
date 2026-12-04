# Bayesian Grounding Architecture

## Overview
Integration of BayesAdapt (ScalaBL) for uncertainty-aware grounding in multimodal VQA.

---

## Current Pipeline vs. New Pipeline

### **CURRENT PIPELINE** (Temperature-Scaled Grounding)

```
┌─────────────────────────────────────────────────────────────────┐
│ STEP 1: LLaVA Response Generation                               │
├─────────────────────────────────────────────────────────────────┤
│ Script: src2/main_llava.py                                      │
│ Input:  SLAKE dataset (100 samples)                             │
│ Output: explanations_{qid}.pkl (20 responses per question)      │
│                                                                  │
│ For each question:                                              │
│   - Sample 20 times with temperature=0.5                        │
│   - Save: decoded_outputs, transition_scores, prompt            │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ STEP 2: Deterministic Grounding                                 │
├─────────────────────────────────────────────────────────────────┤
│ Script: src2/main_grounding_qwen_VL.py                          │
│ Output: grounding_{qid}.pkl                                     │
│                                                                  │
│ For each of 20 LLaVA responses:                                 │
│   Prompt: "Is this statement correct?"                          │
│   Qwen-VL Response: "Yes" / "No" / "Not sure"  (1 sample)      │
│                                                                  │
│ Final: grounding_score = (#Yes) / 20                            │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ STEP 3: Baseline UQ Metrics                                     │
├─────────────────────────────────────────────────────────────────┤
│ Script: src2/generate_metrics.py                                │
│ Output: baseline.csv                                            │
│                                                                  │
│ Compute:                                                         │
│   - Predictive Entropy                                          │
│   - Lexical Similarity (ROUGE-L)                                │
│   - Semantic Entropy (DeBERTa entailment clustering)            │
│   - Number of semantic clusters                                 │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ STEP 4: Accuracy Computation                                    │
├─────────────────────────────────────────────────────────────────┤
│ Script: src2/generate_metrics.py                                │
│ Output: accuracy.csv                                            │
│                                                                  │
│ For each question:                                              │
│   accuracy = (#correct responses) / 20                          │
│   (using DeBERTa entailment with ground truth)                  │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ STEP 5: Merge & Scale                                           │
├─────────────────────────────────────────────────────────────────┤
│ Script: src2/generate_metrics.py                                │
│ Output: merged.csv → merged_scaled.csv                          │
│                                                                  │
│ Merge: baseline + accuracy + grounding                          │
│ Scale: Min-max normalization [0,1]                              │
│   - grounding_qwen_vl_processed_score                           │
│   - predictive_entropy_min_max_scaled                           │
│   - etc.                                                         │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ STEP 6: Temperature Scaling Calibration                         │
├─────────────────────────────────────────────────────────────────┤
│ Script: src2/main_reliability_diagram_final_metric_march12.py   │
│                                                                  │
│ For each baseline UQ metric:                                    │
│   1. Split: 20% calibration, 80% evaluation                     │
│   2. Find best (T, C) that minimizes ECE on calibration set     │
│   3. Apply: c_final = c_UQ × (g^(1/T)) + C                      │
│   4. Evaluate ECE on evaluation set                             │
│                                                                  │
│ Output:                                                          │
│   - Reliability diagrams                                        │
│   - ECE summary CSV                                             │
│   - Eval DataFrames per CV fold                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

### **NEW PIPELINE** (Bayesian Grounding)

```
┌─────────────────────────────────────────────────────────────────┐
│ STEP 1: LLaVA Response Generation (UNCHANGED)                   │
├─────────────────────────────────────────────────────────────────┤
│ Script: src2/main_llava.py                                      │
│ Config: configs/llava_slake_random.yaml                         │
│ Output: explanations_{qid}.pkl (20 responses per question)      │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ STEP 2: Bayesian Grounding (NEW)                                │
├─────────────────────────────────────────────────────────────────┤
│ Script: src2/main_grounding_qwen_bayesian.py (NEW)              │
│ Model:  BayesAdapt/logs2/.../scalabl/.../state_dict.pt          │
│ Output: grounding_bayesian_{qid}.pkl                            │
│                                                                  │
│ For each of 20 LLaVA responses:                                 │
│   # Sample M=10 times from posterior q(s)                       │
│   bayesian_samples = []                                         │
│   for m in range(10):                                           │
│     s_m ~ q(s_μ, s_σ)  # Sample latent vector                   │
│     W_m = W_0 + B·diag(s_m)·A  # Project to weights             │
│     response = Qwen_VL(W_m).generate(image, prompt)             │
│     bayesian_samples.append(response)  # "Yes"/"No"             │
│                                                                  │
│   # Bayesian Model Average                                      │
│   p_yes = count("Yes") / 10                                     │
│   grounding_scores.append(p_yes)                                │
│                                                                  │
│ Final: ḡ_BMA = mean(grounding_scores)  # avg over 20 responses  │
│        ḡ_std = std(grounding_scores)   # epistemic uncertainty  │
│                                                                  │
│ Save:                                                            │
│   - grounding_bayesian_qwen_vl: [p_yes_0, ..., p_yes_19]        │
│   - grounding_bayesian_qwen_vl_mean: ḡ_BMA                      │
│   - grounding_bayesian_qwen_vl_std: ḡ_std                       │
│   - bayesian_samples_per_response: [[s1,s2,..s10], ...]         │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ STEP 3: Baseline UQ Metrics (UNCHANGED)                         │
├─────────────────────────────────────────────────────────────────┤
│ Script: src2/generate_metrics.py                                │
│ Output: baseline.csv                                            │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ STEP 4: Accuracy (UNCHANGED)                                    │
├─────────────────────────────────────────────────────────────────┤
│ Script: src2/generate_metrics.py                                │
│ Output: accuracy.csv                                            │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ STEP 5: Merge & Scale (MODIFIED)                                │
├─────────────────────────────────────────────────────────────────┤
│ Script: src2/generate_metrics_bayesian.py (NEW)                 │
│ Output: merged_bayesian.csv → merged_bayesian_scaled.csv        │
│                                                                  │
│ Load:                                                            │
│   - baseline.csv                                                │
│   - accuracy.csv                                                │
│   - grounding_bayesian_{qid}.pkl (NEW)                          │
│                                                                  │
│ New columns:                                                     │
│   - grounding_bayesian_qwen_vl_mean                             │
│   - grounding_bayesian_qwen_vl_std                              │
│   - grounding_bayesian_qwen_vl_mean_min_max_scaled              │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│ STEP 6: Bayesian Calibration (MODIFIED)                         │
├─────────────────────────────────────────────────────────────────┤
│ Script: src2/main_reliability_bayesian.py (NEW)                 │
│                                                                  │
│ NO TEMPERATURE SCALING - Direct multiplication:                 │
│                                                                  │
│   c_final_bayesian = c_UQ × ḡ_BMA                               │
│                                                                  │
│ Compare:                                                         │
│   1. Baseline: c_UQ (no grounding)                              │
│   2. Temp-scaled: c_UQ × g^(1/T) + C                            │
│   3. Bayesian (ours): c_UQ × ḡ_BMA                              │
│                                                                  │
│ Output:                                                          │
│   - Reliability diagrams (all 3 methods)                        │
│   - ECE comparison table                                        │
│   - Statistical significance tests                              │
└─────────────────────────────────────────────────────────────────┘
```

---

## Key Architectural Decisions

### 1. **BayesAdapt Model Loading**
```python
# Load trained ScalaBL checkpoint
checkpoint_path = "BayesAdapt/logs2/Qwen/Qwen3-VL-8B-Instruct/16bit/scalabl/rank8/vlm/seed0/slake/state_dict.pt"
config_path = checkpoint_path.replace("state_dict.pt", "config.yaml")

# Initialize model with LoRA + ScalaBL wrapper
model = load_bayesian_model(
    hf_model="Qwen/Qwen3-VL-8B-Instruct",
    checkpoint=checkpoint_path,
    config=config_path
)
```

### 2. **Sampling Strategy**
- **M = 10 samples** per LLaVA response (following paper recommendation)
- Sample from `q(s) = N(s_μ, diag(s_σ))`
- Each sample projects to different weights via LoRA

### 3. **Grounding Score Computation**
```python
# For each LLaVA response
for response in llava_responses:  # 20 responses
    bayesian_samples = []
    
    # Sample M=10 times
    for _ in range(10):
        # Reparameterization trick
        epsilon = torch.randn_like(s_sigma)
        s = s_mu + s_sigma * epsilon
        
        # Project to weights
        W = W_0 + B @ torch.diag(s) @ A
        
        # Generate grounding response
        answer = model(image, grounding_prompt)  # "Yes"/"No"
        bayesian_samples.append(answer)
    
    # Compute probability of "Yes"
    p_yes = bayesian_samples.count("Yes") / 10
    grounding_scores.append(p_yes)

# Bayesian Model Average
g_BMA = np.mean(grounding_scores)  # over 20 LLaVA responses
g_std = np.std(grounding_scores)   # epistemic uncertainty
```

### 4. **No Hyperparameter Tuning**
- ❌ No temperature scaling (T)
- ❌ No offset parameter (C)
- ✅ Direct multiplication: `c_final = c_UQ × ḡ_BMA`
- Bayesian averaging inherently calibrated

### 5. **Evaluation Metrics**
```python
metrics = {
    'ECE': expected_calibration_error(confidences, accuracies),
    'MCE': maximum_calibration_error(confidences, accuracies),
    'Brier': brier_score(confidences, accuracies),
    'NLL': negative_log_likelihood(confidences, labels)
}
```

---

## Implementation Files

### **New Files to Create**

1. **`src2/main_grounding_qwen_bayesian.py`**
   - Load BayesAdapt ScalaBL checkpoint
   - Sample M=10 times per response
   - Compute Bayesian grounding scores

2. **`src2/inference_utils_bayesian.py`**
   - `generate_bayesian_grounding()` function
   - `sample_from_posterior()` helper
   - `compute_bayesian_score()` helper

3. **`src2/generate_metrics_bayesian.py`**
   - Load Bayesian grounding results
   - Merge with baseline + accuracy
   - Create `merged_bayesian_scaled.csv`

4. **`src2/main_reliability_bayesian.py`**
   - Compare 3 methods (baseline, temp-scaled, Bayesian)
   - Generate comparative reliability diagrams
   - Statistical significance tests

5. **`configs/bayesian_slake.yaml`**
   - New config for Bayesian pipeline
   - BayesAdapt checkpoint paths
   - Sampling parameters (M=10)

### **Modified Files**

1. **`src2/generate_metrics.py`**
   - Add `load_bayesian_grounding_dict()` function
   - Support new grounding format

---

## Data Flow

### **Pickle File Structure**

#### **explanations_{qid}.pkl** (existing)
```python
{
    'qids': [11934],
    'questions': ['What modality is used?'],
    'answers': ['CT'],
    'img_names': ['xmlab102/source.jpg'],
    'response_0': {
        'prompt': '...',
        'decoded_outputs': 'The image is a sagittal CT scan...',
        'transition_scores': [...],
        'generated_token_ids': [...]
    },
    # ... response_1 to response_19
}
```

#### **grounding_bayesian_{qid}.pkl** (NEW)
```python
{
    'qids': [11934],
    'grounding_bayesian_qwen_vl_per_response': [
        # For each of 20 LLaVA responses
        {
            'llava_response': 'The image is a sagittal CT scan...',
            'bayesian_samples': ['Yes', 'Yes', 'No', 'Yes', ...],  # 10 samples
            'p_yes': 0.8,  # 8/10
            'confidence': 0.8,
            'uncertainty': 0.2
        },
        # ... 19 more
    ],
    'grounding_bayesian_qwen_vl_mean': 0.75,  # ḡ_BMA
    'grounding_bayesian_qwen_vl_std': 0.15,   # ḡ_std
    'metadata': {
        'checkpoint': 'logs2/.../state_dict.pt',
        'num_samples_per_response': 10,
        'num_responses': 20
    }
}
```

### **CSV Structure**

#### **merged_bayesian_scaled.csv** (NEW)
```csv
question_id,predictive_entropy,lexical_similarity,semantic_entropy,num_clusters,accuracy,
grounding_bayesian_qwen_vl_mean,grounding_bayesian_qwen_vl_std,
grounding_bayesian_qwen_vl_mean_min_max_scaled,
predictive_entropy_min_max_scaled,lexical_similarity_min_max_scaled,...
```

---

## Execution Plan

### **Phase 1: Setup (1 day)**
```bash
# 1. Create config
cp configs/llava_slake_random.yaml configs/bayesian_slake.yaml
# Edit: Add BayesAdapt paths, M=10, output dirs

# 2. Verify BayesAdapt checkpoint
ls -lh BayesAdapt/logs2/Qwen/Qwen3-VL-8B-Instruct/16bit/scalabl/rank8/vlm/seed0/slake/state_dict.pt
```

### **Phase 2: LLaVA Inference (2 hours)**
```bash
# Generate 100 samples (20 responses each)
python src2/main_llava.py --config configs/bayesian_slake.yaml --no_distributed
```

### **Phase 3: Bayesian Grounding (4 hours)**
```bash
# NEW: Bayesian grounding with M=10 samples
python src2/main_grounding_qwen_bayesian.py --config configs/bayesian_slake.yaml --no_distributed
```

### **Phase 4: Baseline Metrics (1 hour)**
```bash
# Compute baseline UQ metrics (unchanged)
python src2/generate_metrics.py  # Update paths in main()
```

### **Phase 5: Merge & Evaluate (30 mins)**
```bash
# Merge with Bayesian grounding
python src2/generate_metrics_bayesian.py

# Generate comparative evaluation
python src2/main_reliability_bayesian.py
```

---

## Expected Results

### **Hypothesis**
```
ECE_baseline > ECE_temp_scaled > ECE_bayesian

Example:
- Baseline (no grounding):      ECE = 0.15
- Temp-scaled (T, C tuned):     ECE = 0.08
- Bayesian (ours):              ECE = 0.05
```

### **Ablation Studies**
1. Effect of M: {1, 5, 10, 20, 50}
2. Effect of LoRA rank: {4, 8, 16}
3. With/without epistemic uncertainty term

---

## Next Steps

1. ✅ Review architecture
2. Create `src2/main_grounding_qwen_bayesian.py`
3. Create `src2/inference_utils_bayesian.py`
4. Test on 5 samples first
5. Run full pipeline on 100 samples
6. Compare with temperature-scaled baseline

---

## Questions / Decisions Needed

1. **Should we still save deterministic grounding for comparison?**
   - Yes, for ablation: Bayesian vs Deterministic
   
2. **Use g_std as additional uncertainty signal?**
   - Option: `c_final = c_UQ × ḡ_BMA × (1 - ḡ_std)`
   
3. **Number of samples per question?**
   - Currently: 100 questions
   - Can test on 10, 50, 100, 500
   
4. **Computational cost acceptable?**
   - 100 questions × 20 responses × 10 samples = 20,000 forward passes
   - Est: ~4-6 hours on single GPU
