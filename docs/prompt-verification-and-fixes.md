# Verbalized Prompts Verification & Fixes

## Date: February 24, 2026

## Analysis Summary

Compared the implementation in [inference_utils.py](../src2/inference_utils.py) with the paper's prompt specifications from the attached images.

---

## ✅ Issues Found and Fixed

### 1. **Top-K Prompting** (Lines 1395-1458)

**Issues:**
- ❌ Missing "Please reason step by step" instruction (required by paper)
- ❌ Missing note: "If the number of options for the question is less than 3, only provide the confidence score for each option as the answer"

**Fixed:**
Both XML and JSON formats now include:
```
- If the number of options for the question is less than {k}, only provide the confidence score for each option as the answer.
- Please reason step by step.
```

### 2. **Self-Reflection Round 1** (Lines 1858-1901)

**Issue:**
- ⚠️ Example was too generic ("yes") - not VQA-specific

**Fixed:**
Updated to use a concrete VQA example:
```
Question: How many people are visible in the image?

A: Let me analyze the image carefully. I can see several individuals in the scene. On the left side, there are two people standing together. In the center, there is one person sitting. On the right side, I can see one more person walking. Counting all visible individuals: 2 + 1 + 1 = 4 people total.
<answer>4</answer>
```

### 3. **Self-Reflection Round 2** (Lines 1940-1968)

**Status:** ✅ Already matches paper specifications perfectly
- Correct task description
- Proper reflection instructions
- Correct XML/JSON format

---

## 📋 Comparison with Paper Images

### Image 1: Self-Reflection Round 1
- ✅ Task structure matches
- ✅ "Please reason step by step" present
- ✅ XML format with `<answer>` tag
- ✅ Now has VQA-relevant example

### Image 2: Self-Reflection Round 2
- ✅ Task: "Reflect on the following problem and solution"
- ✅ Format: `<confidence>confidence score here</confidence>`
- ✅ Example with reasoning
- ✅ Perfect match with paper

### Image 3: Top-K (Graph Maxflow Example)
- ✅ Instructions to provide top K guesses
- ✅ Now includes "Please reason step by step"
- ✅ Now includes note about handling fewer than K options
- ✅ XML format with answer1/confidence1, answer2/confidence2, etc.
- ✅ VQA-relevant example (sports question)

---

## 🔧 Configuration Files

All configuration files are located in `configs/` directory:

1. **Baseline CoT**: `configs/verbalized_vqa_baseline_cot.yaml`
2. **Top-K**: `configs/verbalized_vqa_topk.yaml`
3. **VCAP**: `configs/verbalized_vqa_vcap.yaml`
4. **Self-Reflection**: `configs/verbalized_vqa_self_reflection.yaml`

### Key Configuration Parameters:

```yaml
# Data configuration
data:
  dataset: "vqa"
  samples: 1000
  
# Model configuration
mm_model:
  model_path: "llava-hf/llava-1.5-7b-hf"
  temperature: 0.7
  top_p: 0.9
  num_beams: 1
  max_new_tokens: 512
  no_of_responses_sampled_per_image: 1

# Verbalized prompting configuration
verbalized_prompting:
  methods: "baseline_cot"  # or "topk", "vcap", "self_reflection"
  format: "xml"  # or "json"
```

---

## 🚀 How to Run

### Option 1: Run All Methods in Parallel (Recommended)

Uses 4 GPUs to run all methods simultaneously:

```bash
bash launch_all_verbalized_parallel.sh
```

This will:
- GPU 0: Baseline CoT
- GPU 1: Top-K
- GPU 2: VCAP
- GPU 3: Self-Reflection

### Option 2: Run Individual Method

Run a specific method on a specific GPU:

```bash
# Baseline CoT
CUDA_VISIBLE_DEVICES=0 python run_all_verbalized_methods_distributed.py \
    --config configs/verbalized_vqa_baseline_cot.yaml

# Top-K
CUDA_VISIBLE_DEVICES=1 python run_all_verbalized_methods_distributed.py \
    --config configs/verbalized_vqa_topk.yaml

# VCAP
CUDA_VISIBLE_DEVICES=2 python run_all_verbalized_methods_distributed.py \
    --config configs/verbalized_vqa_vcap.yaml

# Self-Reflection
CUDA_VISIBLE_DEVICES=3 python run_all_verbalized_methods_distributed.py \
    --config configs/verbalized_vqa_self_reflection.yaml
```

### Option 3: Run with Custom Settings

```bash
python run_all_verbalized_methods.py \
    --methods baseline_cot,topk,vcap,self_reflection \
    --format xml \
    --samples 1000 \
    --gpu 0
```

---

## 📊 Output Directories

Results will be saved in:
- `verbalized_outputs_baseline_cot/`
- `verbalized_outputs_topk/`
- `verbalized_outputs_vcap/`
- `verbalized_outputs_self_reflection/`

Each directory contains:
- `all_results/` - Individual pickle files per question
- Evaluation metrics (ECE, MCE, accuracy, etc.)

---

## ✅ Verification Checklist

- [x] Top-K includes "Please reason step by step"
- [x] Top-K includes note about handling fewer options
- [x] Self-Reflection Round 1 has VQA-specific example
- [x] Self-Reflection Round 2 matches paper format
- [x] All XML formats use proper tags
- [x] All JSON formats have correct structure
- [x] Configuration files are ready
- [x] Launch scripts are available

---

## 🎯 Next Steps

1. Run the parallel script to generate results for all methods
2. Evaluate calibration metrics (ECE, MCE)
3. Compare verbalized confidence vs. token-based uncertainty
4. Analyze which method provides best-calibrated confidence scores

---

## Notes

- All prompts now align with the paper's specifications
- Examples are VQA-specific (counting, sports, etc.)
- Both XML and JSON formats are supported
- Code is ready for execution on VQA dataset with 1000 samples
