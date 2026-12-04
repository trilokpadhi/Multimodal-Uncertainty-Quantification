# Bayesian Grounding Implementation Guide

## 🎯 What Was Implemented

Created a complete pipeline for Bayesian uncertainty-aware grounding using BayesAdapt (ScalaBL):

### Files Created

1. **`src2/main_grounding_qwen_bayesian.py`** - Main Bayesian grounding script
2. **`configs/bayesian_slake.yaml`** - Configuration file
3. **`test_bayesian_grounding.sh`** - Test script for small-scale validation
4. **`BAYESIAN_GROUNDING_ARCHITECTURE.md`** - Complete architecture documentation

---

## 📊 Three-Factor Uncertainty Model

```python
c_final = c_UQ × ḡ_BMA × epistemic_confidence

where:
  c_UQ = LLaVA self-consistency (baseline UQ metric)
  ḡ_BMA = Bayesian averaged grounding score (mean)
  epistemic_confidence = 1 - ḡ_std (grounding model uncertainty)
```

### Components:

1. **LLaVA Aleatoric Uncertainty** - Self-consistency across 20 samples
2. **Grounding Correctness** - Bayesian model average (M=10 samples)
3. **Epistemic Uncertainty** - Variance of grounding model's predictions

---

## 🚀 Quick Start

### Prerequisites

```bash
cd /staging/users/tpadhi1/Multimodal-Uncertainty-Quantification
conda activate llava_test

# Verify BayesAdapt checkpoint exists
ls -lh BayesAdapt/logs2/Qwen/Qwen3-VL-8B-Instruct/16bit/scalabl/rank8/vlm/seed0/slake/state_dict.pt
```

### Step 1: Generate LLaVA Responses (if not done)

First, you need LLaVA responses for the test:

```bash
# Option A: Use existing explanations from previous runs
# Check if you have existing explanation files
ls runs_slake/llava_med_slake_random_1000/explanations/ | head -5

# Option B: Generate new ones (modify config to generate only 5-10 samples)
# Edit configs/bayesian_slake.yaml:
#   data.samples: 10  # Start small
# Then run:
python src2/main_llava.py --config configs/bayesian_slake.yaml --no_distributed
```

**Important:** Make sure `logging.explanation_dir` in the config points to where your LLaVA explanations are!

### Step 2: Update Config Paths

Edit [configs/bayesian_slake.yaml](configs/bayesian_slake.yaml):

```yaml
logging:
  # Point to existing LLaVA explanations
  explanation_dir: "runs_slake/llava_med_slake_random_1000/explanations"
  
  # Where to save Bayesian grounding results
  grounding_dir_bayesian: "runs_slake/bayesian_test/grounding_bayesian"

bayesadapt:
  # Verify these paths
  checkpoint_path: "BayesAdapt/logs2/Qwen/Qwen3-VL-8B-Instruct/16bit/scalabl/rank8/vlm/seed0/slake/state_dict.pt"
  config_path: "BayesAdapt/logs2/Qwen/Qwen3-VL-8B-Instruct/16bit/scalabl/rank8/vlm/seed0/slake/config.yaml"
  num_samples: 10  # M=10 Bayesian samples per response
```

### Step 3: Run Bayesian Grounding

```bash
# Test on small sample first (5-10 questions)
python src2/main_grounding_qwen_bayesian.py \
    --config configs/bayesian_slake.yaml \
    --no_distributed
```

**Expected Runtime:**
- 5 questions × 20 responses × 10 samples = 1,000 forward passes
- ~5-10 minutes on A100

### Step 4: Verify Results

```bash
# Check output
ls runs_slake/bayesian_test/grounding_bayesian/

# Inspect a sample
python3 << 'EOF'
import pickle
import glob

files = glob.glob('runs_slake/bayesian_test/grounding_bayesian/grounding_bayesian_*.pkl')
if files:
    with open(files[0], 'rb') as f:
        data = pickle.load(f)
    
    print(f"Question ID: {data['qids'][0]}")
    print(f"Question: {data['questions'][0]}")
    print(f"\n=== Aggregated Scores ===")
    print(f"g_BMA (mean): {data['grounding_bayesian_qwen_vl_mean']:.3f}")
    print(f"g_std: {data['grounding_bayesian_qwen_vl_std']:.3f}")
    print(f"Epistemic confidence: {data['epistemic_confidence']:.3f}")
    
    print(f"\n=== Per-Response Detail ===")
    for i, resp in enumerate(data['per_response_grounding'][:3]):
        print(f"\nResponse {i}:")
        print(f"  LLaVA: {resp['llava_response'][:80]}...")
        print(f"  Bayesian samples: {resp['bayesian_samples']}")
        print(f"  p(Yes): {resp['p_yes']:.2f}")
EOF
```

**Expected Output:**
```
Question ID: 11934
Question: What modality is used to take this image?

=== Aggregated Scores ===
g_BMA (mean): 0.725
g_std: 0.183
Epistemic confidence: 0.817

=== Per-Response Detail ===
Response 0:
  LLaVA: The image is a sagittal CT scan of the abdomen...
  Bayesian samples: ['Yes', 'Yes', 'Yes', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes']
  p(Yes): 0.90
```

---

## 📈 Full Pipeline Execution

Once the test works:

### 1. Scale Up to 100 Questions

```bash
# Edit configs/bayesian_slake.yaml
#   data.samples: 100

python src2/main_grounding_qwen_bayesian.py \
    --config configs/bayesian_slake.yaml \
    --no_distributed
```

**Runtime:** ~4-6 hours for 100 questions

### 2. Compute Baseline Metrics

```bash
# Use existing generate_metrics.py
# Make sure it processes the correct explanation_dir
python src2/generate_metrics.py
```

This generates:
- `baseline.csv` - Predictive entropy, lexical similarity, semantic entropy
- `accuracy.csv` - Ground truth accuracy

### 3. Merge with Bayesian Grounding

You'll need to create `src2/generate_metrics_bayesian.py` (or modify existing) to:

```python
# Load Bayesian grounding results
def load_bayesian_grounding(grounding_dir):
    results = {}
    for pkl_file in glob.glob(f"{grounding_dir}/grounding_bayesian_*.pkl"):
        with open(pkl_file, 'rb') as f:
            data = pickle.load(f)
        
        qid = data['qids'][0]
        results[qid] = {
            'g_BMA_mean': data['grounding_bayesian_qwen_vl_mean'],
            'g_BMA_std': data['grounding_bayesian_qwen_vl_std'],
            'epistemic_confidence': data['epistemic_confidence']
        }
    return results

# Merge
df_baseline = pd.read_csv('baseline.csv')
df_accuracy = pd.read_csv('accuracy.csv')
bayesian_grounding = load_bayesian_grounding('runs_slake/bayesian_test/grounding_bayesian')

# Add Bayesian columns
df_baseline['g_BMA_mean'] = df_baseline['question_id'].map(
    lambda qid: bayesian_grounding.get(qid, {}).get('g_BMA_mean', 0)
)
df_baseline['g_BMA_std'] = df_baseline['question_id'].map(
    lambda qid: bayesian_grounding.get(qid, {}).get('g_BMA_std', 0)
)
df_baseline['epistemic_confidence'] = df_baseline['question_id'].map(
    lambda qid: bayesian_grounding.get(qid, {}).get('epistemic_confidence', 1)
)

# Merge with accuracy
df_merged = pd.merge(df_baseline, df_accuracy, on='question_id')

# Compute final confidence
for uq_metric in ['lexical_similarity', 'predictive_entropy', 'semantic_entropy']:
    # Convert to confidence if needed
    if 'entropy' in uq_metric:
        c_UQ = 1 - df_merged[f'{uq_metric}_normalized']
    else:
        c_UQ = df_merged[uq_metric]
    
    # Three-factor model
    df_merged[f'c_final_bayesian_{uq_metric}'] = (
        c_UQ * 
        df_merged['g_BMA_mean'] * 
        df_merged['epistemic_confidence']
    )

df_merged.to_csv('merged_bayesian.csv', index=False)
```

### 4. Evaluation & Comparison

Create reliability diagrams comparing:
1. **Baseline**: c_UQ only
2. **Temp-scaled**: c_UQ × g^(1/T) + C
3. **Bayesian (ours)**: c_UQ × ḡ_BMA × epistemic_confidence

```python
from sklearn.calibration import calibration_curve

for method in ['baseline', 'temp_scaled', 'bayesian']:
    conf = df_merged[f'confidence_{method}']
    acc = df_merged['accuracy']
    
    prob_true, prob_pred = calibration_curve(acc, conf, n_bins=10)
    
    ece = np.mean(np.abs(prob_true - prob_pred))
    print(f"{method}: ECE = {ece:.3f}")
    
    plt.plot(prob_pred, prob_true, marker='o', label=f'{method} (ECE={ece:.3f})')

plt.plot([0, 1], [0, 1], '--', color='gray', label='Perfect')
plt.xlabel('Confidence')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig('reliability_diagram_comparison.png')
```

---

## 🔍 Key Implementation Details

### How Bayesian Sampling Works

```python
# In the ScalaBL wrapper (automatically happens during model.generate()):

# 1. Sample latent vector from posterior
epsilon = torch.randn_like(s_sigma)
s = s_mu + s_sigma * epsilon  # Reparameterization trick

# 2. Project to LoRA weights
W = W_0 + B @ diag(s) @ A

# 3. Forward pass with sampled weights
output = model.generate(W, inputs)
```

Each call to `model.generate()` samples a different `s`, resulting in different predictions.

### Grounding Score Computation

```python
# For each LLaVA response
for response in llava_responses:  # 20 responses
    bayesian_samples = []
    
    # Sample M=10 times
    for _ in range(10):
        answer = model.generate(image, grounding_prompt)
        bayesian_samples.append(answer)  # ["Yes", "No", "Yes", ...]
    
    # Probability of "Yes"
    p_yes = count("Yes") / 10
    grounding_scores.append(p_yes)

# Aggregated scores
g_BMA = mean(grounding_scores)  # Grounding confidence
g_std = std(grounding_scores)   # Epistemic uncertainty
epistemic_conf = 1 - g_std      # Inverse relationship
```

---

## 🐛 Troubleshooting

### Issue: ModuleNotFoundError: No module named 'qwen_vl_utils'

```bash
pip install qwen-vl-utils
# or
pip install git+https://github.com/QwenLM/Qwen-VL.git
```

### Issue: CUDA out of memory

Reduce batch size or number of samples:
```yaml
bayesadapt:
  num_samples: 5  # Reduce from 10 to 5
```

### Issue: Checkpoint not found

Verify paths:
```bash
ls BayesAdapt/logs2/Qwen/Qwen3-VL-8B-Instruct/16bit/scalabl/rank8/vlm/seed0/slake/
# Should show: config.yaml, state_dict.pt
```

### Issue: Image path errors

Update image paths in config:
```yaml
data:
  root_dir: "/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification/datasets_/Slake1.0/"
  image_dir: "imgs/"
```

---

## 📊 Expected Results

### Hypothesis

```
ECE_baseline > ECE_temp_scaled > ECE_bayesian

Example on SLAKE:
- Baseline (lexical similarity only):        ECE = 0.150
- Temp-scaled (UQ × g^(1/T) + C):           ECE = 0.082
- Bayesian (UQ × g_BMA × epistemic_conf):   ECE = 0.054
```

### Ablation Studies

Test effect of:
1. **Number of samples M**: {5, 10, 20}
2. **Epistemic term formulation**:
   - Linear: `1 - g_std`
   - Inverse: `1 / (1 + g_std)`
   - Exponential: `exp(-λ * g_std)`
3. **With/without epistemic term**: `c = UQ × g_BMA` vs `c = UQ × g_BMA × (1 - g_std)`

---

## 📁 Output File Structure

```
runs_slake/bayesian_test/
├── explanations/                    # LLaVA responses (input)
│   ├── explanations_11934.pkl
│   ├── explanations_11935.pkl
│   └── ...
│
└── grounding_bayesian/              # Bayesian grounding (output)
    ├── grounding_bayesian_11934.pkl
    ├── grounding_bayesian_11935.pkl
    └── ...

my_outputs_bayesian/                 # Merged results
├── baseline.csv
├── accuracy.csv
├── grounding_bayesian.csv
└── merged_bayesian_scaled.csv
```

---

## 🎓 Next Steps

1. ✅ **Test on 5-10 samples** - Verify implementation works
2. ⏳ **Scale to 100 samples** - Full test run
3. ⏳ **Create metrics integration** - Modify generate_metrics.py
4. ⏳ **Generate comparisons** - Reliability diagrams
5. ⏳ **Ablation studies** - Test different configurations
6. ⏳ **Scale to 500+ samples** - Full evaluation

---

## 📚 References

- Architecture: [BAYESIAN_GROUNDING_ARCHITECTURE.md](BAYESIAN_GROUNDING_ARCHITECTURE.md)
- BayesAdapt Paper: `bayes adapt uq .pdf`
- Multimodal UQ Paper: `multimodal uq - sri.pdf`

---

## ❓ Questions?

Check the architecture document or inspect the code comments in:
- [src2/main_grounding_qwen_bayesian.py](src2/main_grounding_qwen_bayesian.py)
- [configs/bayesian_slake.yaml](configs/bayesian_slake.yaml)
