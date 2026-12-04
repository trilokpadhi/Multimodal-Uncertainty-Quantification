
# Multimodal Uncertainty Quantification 

**Update as of March 17**

This repository contains various scripts and utilities for multimodal uncertainty quantification. Below is a brief description of each file in the `src2` directory.

---

## Setup and Installation

### LLaVA-Med Installation

LLaVA-Med is a large language and vision model for biomedical applications. Follow these steps to set it up:

#### 1. Install LLaVA-Med Package

```bash
# Navigate to the LLaVA-Med directory
cd LLaVA-Med

# Create and activate conda environment
conda create -n llava-med python=3.10 -y
conda activate llava-med

# Install the package
pip install --upgrade pip
pip install -e .
```

#### 2. Fix bitsandbytes Issue

The LLaVA-Med environment may encounter bitsandbytes CUDA setup failures. Since we use float16 inference (not quantization), we can safely remove bitsandbytes:

```bash
# Run the fix script
bash fix_llava_med.sh
```

Or manually:

```bash
conda activate llava-med

# Uninstall bitsandbytes (not needed for float16 inference)
pip uninstall -y bitsandbytes

# Reinstall accelerate without bitsandbytes dependency
pip uninstall -y accelerate
pip install accelerate --no-deps
pip install psutil pyyaml huggingface-hub safetensors
```

#### 3. Test LLaVA-Med Installation

Use the provided test script to verify the installation:

```bash
conda activate llava-med

# Test with local image
python test_llava.py --case med \
    --question "What do you see?" \
    --image_path "train2014/COCO_train2014_000000000260.jpg"

# Test with URL
python test_llava.py --case med \
    --question "Describe this medical image." \
    --image_path "http://images.cocodataset.org/val2017/000000039769.jpg"

# Alternative: Use transformers library directly
python test_llava.py --case transformers \
    --question "What is shown?" \
    --image_path "path/to/image.jpg"
```

**Script Options:**
- `--case`: Choose between `med` (native LLaVA-Med package) or `transformers` (HuggingFace transformers)
- `--model_path`: Model path or HuggingFace ID (default: `microsoft/llava-med-v1.5-mistral-7b`)
- `--question`: Question to ask about the image
- `--image_path`: Path or URL to the image file

**Note on the bitsandbytes fix:**
- The issue occurs because bitsandbytes fails to find CUDA 12.4 libraries (`libbitsandbytes_cuda124.so`)
- We load models in float16 precision, so quantization libraries are not needed
- The fix removes bitsandbytes entirely, allowing the model to load successfully
- Model performance remains unchanged as we were not using quantization

---

## Files

- `data_utils.py`: Utility functions for data processing and manipulation.
- `generate_metrics.py`: Main script for generating various metrics including baseline results, accuracy, and grounding.
- `grounding_with_external_entropy.py`: Script for grounding with external entropy.
- `grounding_with_internal_entropy.py`: Script for grounding with internal entropy.
- `inference_llava.py`: Inference script for LLAVA model.
- `inference_utils.py`: Utility functions for inference.
- `main.py`: Main entry point for running different experiments.
- `main_gemini.py`: Main script for GEMINI experiments.
- `main_grounding.py`: Main script for grounding experiments.
- `main_grounding_bayesian_mc_dropout.py`: **NEW** Bayesian grounding with Monte Carlo Dropout for uncertainty quantification.
- `main_grounding_biomedclip_med.py`: Grounding script for BiomedCLIP model on medical data.
- `main_grounding_gdsam.py`: Grounding script for GDSAM model.
- `main_grounding_gemini_med.py`: Grounding script for GEMINI model on medical data.
- `main_grounding_llama32.py`: Grounding script for LLAMA32 model.
- `main_grounding_llama32_med.py`: Grounding script for LLAMA32 model on medical data.
- `main_grounding_qwen_VL.py`: Grounding script for QWEN VL model.
- `main_grounding_qwen_VL_med.py`: Grounding script for QWEN VL model on medical data.
- `main_llava.py`: Main script for LLAVA experiments.
- `main_llava_med.py`: Main script for LLAVA experiments on medical data.
- `main_reliability_diagram.py`: Script for generating reliability diagrams.
- `main_reliability_diagram2.py`: Another script for generating reliability diagrams with different settings.
- `main_reliability_diagram_final_metric_march12.py`: Final script for generating reliability diagrams with specific metrics (as of March 12).
- `main_reliability_diagram_with_variance.py`: Script for generating reliability diagrams with variance.
- `plot_calib_baselines_with_grounding.py`: Script for plotting calibration baselines with grounding.
- `plot_calib_baselines_with_grounding_debug.py`: Debug version of the script for plotting calibration baselines with grounding.

---

## Calibration Framework Overview

### **Multimodal Uncertainty Quantification with Grounding-Based Calibration**

This project proposes a novel calibration method that combines baseline uncertainty metrics with visual grounding to improve confidence estimation in Vision-Language Models (VLMs).

### **1. Four Baseline Uncertainty Metrics**

Computed in `src2/generate_metrics.py`:

1. **Predictive Entropy**: Entropy over the probability distribution of sampled responses
   ```
   H = -Σ p(r) * log(p(r))
   ```
   Measures overall response uncertainty across all sampled outputs.

2. **Semantic Entropy**: Entropy over semantic clusters formed by mutual entailment
   - Uses DeBERTa-MNLI to cluster responses with bidirectional entailment
   - Computes entropy over cluster probabilities
   - Captures semantic diversity rather than surface-level differences

3. **Lexical Similarity**: Average pairwise ROUGE-L similarity across responses
   - Higher similarity → higher confidence
   - Measures consistency at the lexical level

4. **Num Clusters**: Number of distinct semantic clusters
   - Fewer clusters → more confident (responses agree semantically)
   - Inverted to confidence score

**Conversion to Confidence:**
- For entropy metrics: `confidence = 1 - normalized_entropy`
- For similarity: `confidence = normalized_similarity`
- For clusters: `confidence = 1 - normalized_num_clusters`

### **2. Grounding Models**

Visual grounding validates whether model-generated responses are visually supported by the image. Implemented in `src2/inference_utils.py`:

#### **A. GroundingDINO + SAM (Segmentation-based)**
- **GroundingDINO**: Detects objects/regions mentioned in the response
- **SAM (Segment Anything)**: Generates precise segmentation masks
- **Score**: Detection/segmentation confidence (0-1)
- **Function**: `generate_grounded_segmentation()`
- **Model**: `IDEA-Research/grounding-dino-tiny`, `facebook/sam-vit-base`

#### **B. Llama 3.2 Vision (VLM-based)**
- Prompts VLM: *"Does this statement accurately reflect what is shown in the image?"*
- Response: "Yes", "No", or "Not sure"
- Converts to binary score: Yes=1, No=0, Not sure=0
- **Function**: `generate_grounding_with_llama3_2()`
- **Models**: Llama 3.2V 11B, Llama 3.2V 70B

#### **C. Qwen VL 2.5 7B (VLM-based)**
- Similar prompt-based verification approach
- Binary yes/no grounding with same prompt format
- **Function**: `generate_grounding_with_qwen_vl()`
- **Model**: Qwen VL 2.5 7B

#### **D. CLIP / BiomedCLIP (Similarity-based)**
- Image-text similarity scores
- Specialized BiomedCLIP for medical domain

#### **E. Bayesian MC Dropout (NEW)**
- Monte Carlo Dropout for epistemic uncertainty
- Multiple forward passes with dropout enabled
- Outputs: mean, variance, standard deviation
- **Function**: `generate_grounded_segmentation_mc_dropout()`
- See **Bayesian Grounding with MC Dropout** section below

### **3. Novel Calibration Method: Exponent Calibration with Offset**

**Core Innovation** (in `src2/main_reliability_diagram_final_metric_march12.py`):

```python
calibrated_confidence = (baseline_confidence × grounding_score^(1/T)) + C
```

**Components:**
- **baseline_confidence**: One of the 4 baseline metrics (lexical similarity, num clusters, etc.)
- **grounding_score**: Visual grounding confidence from SAM/Qwen/Llama/MC Dropout
- **T**: Temperature parameter [0.1, 100] - controls grounding influence
- **C**: Offset parameter [0, 0.5] - adjusts overall confidence level

**Why This Works:**
1. **Multiplicative combination**: Grounding acts as a gating mechanism
   - High grounding (visual support) → maintains baseline confidence
   - Low grounding (no visual support) → reduces confidence significantly

2. **Temperature to grounding**: `grounding^(1/T)` controls sensitivity
   - Low T: Grounding has strong impact
   - High T: Grounding has minimal impact
   - Learned via grid search to minimize ECE

3. **Offset C**: Handles systematic biases
   - Corrects for overconfidence/underconfidence
   - Particularly useful when baseline and grounding are both low

**Optimization Process:**
```python
# Grid search over parameter space
T_candidates = np.linspace(0.1, 100, 500)  # 500 temperature values
C_candidates = np.linspace(0, 0.5, 51)     # 51 offset values

# For each baseline × grounding combination:
# 1. Split data: 20% calibration, 80% evaluation
# 2. Find (T, C) that minimize ECE on calibration set
# 3. Apply to evaluation set
# 4. Repeat with 5-fold cross-validation
```

**Evaluation Metric:**
- **ECE (Expected Calibration Error)**: Measures gap between confidence and accuracy
  ```python
  ECE = Σ (|bin_accuracy - bin_confidence|) × (bin_size / total)
  ```

### **4. Results & Performance**

**Key Findings** (from CSV results):
- **Baseline ECE** (e.g., lexical similarity): ~0.237-0.657
- **With Grounding (calibrated)**: ~0.008-0.053
- **Improvement**: 85-95% ECE reduction!

**Best Grounding Models:**
1. **Llama3.2V 11B**: Consistently best calibration (ECE: 0.008-0.009)
2. **Qwen VL 2.5 7B**: Close second (ECE: 0.028-0.053)
3. **SAM**: Good for medical images with clear objects
4. **CLIP**: More general, but less accurate for specific domains

### **5. Pipeline Workflow**

```
┌─────────────────────────────────────────────────────┐
│ Step 1: Generate Responses (LLaVA/LLaVA-Med)       │
│   - Sample N responses per image (N=20)             │
│   - Record token probabilities                      │
└────────────────┬────────────────────────────────────┘
                 ↓
┌─────────────────────────────────────────────────────┐
│ Step 2: Compute Baseline Uncertainty Metrics       │
│   - Predictive Entropy                              │
│   - Semantic Entropy (DeBERTa clustering)           │
│   - Lexical Similarity (ROUGE-L)                    │
│   - Num Clusters                                    │
└────────────────┬────────────────────────────────────┘
                 ↓
┌─────────────────────────────────────────────────────┐
│ Step 3: Run Grounding Models                        │
│   - GroundingDINO + SAM                             │
│   - Llama 3.2V (11B/70B)                            │
│   - Qwen VL 2.5 7B                                  │
│   - CLIP / BiomedCLIP                               │
│   - Bayesian MC Dropout (optional)                  │
└────────────────┬────────────────────────────────────┘
                 ↓
┌─────────────────────────────────────────────────────┐
│ Step 4: Combine (Element-wise)                      │
│   calibrated = baseline × grounding^(1/T) + C       │
└────────────────┬────────────────────────────────────┘
                 ↓
┌─────────────────────────────────────────────────────┐
│ Step 5: Optimize T, C on Calibration Set (20%)     │
│   - Grid search over T ∈ [0.1, 100]                │
│   - Grid search over C ∈ [0, 0.5]                  │
│   - Minimize ECE                                    │
└────────────────┬────────────────────────────────────┘
                 ↓
┌─────────────────────────────────────────────────────┐
│ Step 6: Evaluate on Test Set (80%)                  │
│   - Compute ECE, MCE                                │
│   - Generate reliability diagrams                   │
│   - 5-fold cross-validation                         │
└────────────────┬────────────────────────────────────┘
                 ↓
┌─────────────────────────────────────────────────────┐
│ Step 7: Compare with Verbalized Methods (Optional)  │
│   - Baseline CoT, Top-K, VCAP, Self-Reflection     │
│   - JSON/XML verbalized confidence                  │
└─────────────────────────────────────────────────────┘
```

### **6. Key Scripts**

| Script | Purpose |
|--------|---------|
| `generate_metrics.py` | Computes 4 baseline uncertainty metrics (multi-GPU) |
| `inference_utils.py` | Response generation + all grounding implementations |
| `main_grounding_gdsam.py` | Distributed grounding with GroundingDINO+SAM |
| `main_grounding_llama32.py` | Grounding with Llama 3.2 Vision |
| `main_grounding_qwen_VL.py` | Grounding with Qwen VL |
| `main_grounding_bayesian_mc_dropout.py` | Bayesian grounding with MC Dropout |
| `compute_all_calibrated_confidences.py` | Baseline × Grounding multiplication |
| `main_reliability_diagram_final_metric_march12.py` | Temperature/exponent calibration + ECE evaluation |

---

## Usage

Each script can be run individually depending on the experiment or analysis you want to perform. For example, to generate metrics, you can run:

```sh
python [generate_metrics.py]
```

## VQA Dataset Overview
```
VQA/
├── v1/
│   ├── annotations/
│   │   ├── Annotations_Train_mscoco.zip
│   │   ├── Annotations_Val_mscoco.zip
│   │   ├── mscoco_train2014_annotations.json
│   │   ├── mscoco_val2014_annotations.json
│   ├── questions/
│   │   ├── MultipleChoice_mscoco_test2015_questions.json
│   │   ├── OpenEnded_mscoco_train2014_questions.json
│   │   ├── Questions_Test_mscoco.zip
│   │   ├── Questions_Train_mscoco.zip
│   │   ├── Questions_Val_mscoco.zip
│   ├── train2014.zip
│   ├── wget-log
├── v2/
│   ├── annotations/
│   │   ├── v2_Annotations_Train_mscoco.zip
│   │   ├── v2_Annotations_Val_mscoco.zip
│   │   ├── v2_mscoco_train2014_annotations.json
│   │   ├── v2_mscoco_val2014_annotations.json
│   ├── questions/
│   │   ├── v2_OpenEnded_mscoco_test2015_questions.json
│   │   ├── v2_OpenEnded_mscoco_train2014_questions.json
│   │   ├── v2_Questions_Test_mscoco.zip
│   │   ├── v2_Questions_Train_mscoco.zip
│   │   ├── v2_Questions_Val_mscoco.zip
```

### Key Differences Between V1 and V2

| Feature            | VQA v1.0                                      | VQA v2.0                                                      |
|--------------------|-----------------------------------------------|---------------------------------------------------------------|
| **Image Sources**  | MS COCO and abstract images.                  | Only MS COCO (no abstract images).                            |
| **Question Types** | Open-ended and multiple-choice tasks.         | Only open-ended tasks.                                        |
| **Dataset Size**   | Smaller dataset with 614,163 questions.       | Larger dataset with 1,105,904 questions.                      |
| **Bias Reduction** | Prone to language bias; answers may rely on question patterns. | Balanced dataset; each question pairs with multiple images for visual reasoning. |
| **Abstract Images**| Includes abstract cartoon-like images for experiments. | No abstract images; focuses on real-world MS COCO images.     |


### How to create filter VQA dataset

```bash
# Create directory structure
mkdir -p datasets_/VQA/v2/{questions,annotations,images}
cd datasets_/VQA/v2

# Download questions
wget https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Train_mscoco.zip
wget https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Questions_Val_mscoco.zip
unzip v2_Questions_Train_mscoco.zip -d questions/
unzip v2_Questions_Val_mscoco.zip -d questions/

# Download annotations
wget https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Annotations_Train_mscoco.zip
wget https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip
unzip v2_Annotations_Train_mscoco.zip -d annotations/
unzip v2_Annotations_Val_mscoco.zip -d annotations/

# Download COCO images
cd images/
wget http://images.cocodataset.org/zips/train2014.zip
wget http://images.cocodataset.org/zips/val2014.zip
unzip train2014.zip
unzip val2014.zip

cd /staging/users/tpadhi1/Multimodal-Uncertainty-Quantification

# Sample 1000 random questions from validation set
python src2/filter_data.py \
    --dataset vqa \
    --sample_size 1000 \
    --filter_type random
```

---

## SLAKE Dataset (Medical VQA)

SLAKE is a bilingual (English/Chinese) medical VQA dataset with radiology images. We filter for English-only "what" questions for medical uncertainty quantification with LLaVA-Med.

### Dataset Preparation

```bash
# 1. Create dataset directory
mkdir -p dataset/SLAKE/Slake1.0

# 2. Download and filter SLAKE dataset (English 'what' questions)
# This will download from Hugging Face: BoKelvin/SLAKE
python src2/filter_data.py \
    --dataset slake \
    --split train \
    --filter_type grounded \
    --output_dir dataset/SLAKE/Slake1.0

# Output: dataset/SLAKE/Slake1.0/filtered_slake_train_english_what/
```

**What this does:**
- Downloads SLAKE dataset from Hugging Face (`BoKelvin/SLAKE`)
- Filters for English questions only (`q_lang == 'en'`)
- Keeps only "what" questions (medical grounding focus)
- Saves filtered dataset for use with `load_from_disk()`

**Expected output structure:**
```
dataset/SLAKE/Slake1.0/
├── imgs/                          # Images (downloaded with dataset)
│   ├── xmlab1/source.jpg
│   ├── xmlab2/source.jpg
│   └── ...
└── filtered_slake_train_english_what/  # Filtered questions
    ├── dataset_info.json
    ├── state.json
    └── data/
```

### SLAKE Dataset Statistics

After filtering, you'll get English "what" questions from medical images including:
- **Modalities**: CT, MRI, X-ray
- **Anatomical locations**: Abdomen, Brain, Chest, etc.
- **Question types**: What modality, What organ, What abnormality, etc.
- **Answer types**: Open-ended and closed-ended

---

## Verbalized Prompting Experiments

This repository includes distributed implementations of 4 verbalized prompting baselines for uncertainty quantification in VLMs:

1. **Baseline CoT**: Single-stage chain-of-thought with verbalized confidence
2. **Top-K**: Generate K ranked answer candidates with confidence scores
3. **VCAP**: Visual Confidence-Aware Prompting (two-stage with visual perception)
4. **Self-Reflection**: Two-stage with solution generation and reflection

### Prerequisites

1. **Filtered VQA Dataset**: Run the filter script above to create a 1000-sample subset
2. **Environment**: Activate the `llava_test` conda environment
3. **GPUs**: 4 GPUs recommended for distributed processing

### Configuration Files

Each method has a dedicated config file in `configs/`:

- `configs/verbalized_vqa_baseline_cot.yaml` - Baseline CoT only
- `configs/verbalized_vqa_topk.yaml` - Top-K only
- `configs/verbalized_vqa_vcap.yaml` - VCAP only
- `configs/verbalized_vqa_self_reflection.yaml` - Self-Reflection only
- `configs/verbalized_vqa_distributed.yaml` - All 4 methods together

### Running Experiments

**Run each method individually with data parallelism (4 GPUs × 250 questions each):**

```bash
# Baseline CoT
./launch_verbalized_distributed.sh configs/verbalized_vqa_baseline_cot.yaml

# Top-K
./launch_verbalized_distributed.sh configs/verbalized_vqa_topk.yaml

# VCAP
./launch_verbalized_distributed.sh configs/verbalized_vqa_vcap.yaml


# Self-Reflection
./launch_verbalized_distributed.sh configs/verbalized_vqa_self_reflection.yaml
```

**Each command will:**
- Launch 4 processes (one per GPU) using `torchrun`
- Distribute 1000 questions across GPUs (250 per GPU)
- Save results to method-specific output directories with rank subfolders
- Generate 1 response per question (confidence score is the uncertainty measure)
- **Automatically merge** results from all ranks at rank 0 (no manual merge needed)

### Output Structure

```
verbalized_outputs_baseline_cot/
├── all_results/                      # ✅ Merged results (auto-created by rank 0)
│   ├── explanations_baseline_cot_xml_321476001.pkl
│   ├── explanations_baseline_cot_xml_548766001.pkl
│   └── ... (1000 files total from all ranks)
├── rank_0/                           # Original rank-specific results (preserved)
│   └── ... (250 files)
├── rank_1/
│   └── ... (250 files)
├── rank_2/
│   └── ... (250 files)
└── rank_3/
    └── ... (250 files)
```

**Note**: Results are automatically merged into `all_results/` by rank 0 after all GPUs complete. Use files in `all_results/` for evaluation.

---

## LLaVA-Med Verbalized Prompting (Medical VQA)

Medical-specific verbalized prompting methods for LLaVA-Med on SLAKE dataset. These methods use medical domain knowledge and anatomical reasoning.

### Available Methods

1. **Baseline CoT (Medical)** - `baseline_cot_med`: Single-stage CoT with medical examples (chest X-ray lesion counting)
2. **VCAP (Medical)** - `vcap_med`: Two-stage visual confidence-aware prompting
   - **Stage 1**: Systematically describe medical image (anatomical structures, abnormalities, devices)
   - **Stage 2**: Answer question using image + previous description

### Prerequisites

1. **SLAKE Dataset**: Prepared using instructions above
2. **Environment**: Activate `llava-med` conda environment
3. **LLaVA-Med**: Installed and bitsandbytes fixed (see Setup section)

### Configuration Files

Medical-specific configs in `configs/`:

- `configs/llava_med_baseline_cot.yaml` - Baseline CoT for medical VQA
- `configs/llava_med_vcap.yaml` - VCAP for medical VQA

### Running Medical VQA Experiments

**Run with distributed processing (4 GPUs recommended):**

```bash
# Activate medical VLM environment
conda activate llava-med

# Baseline CoT (Medical)
./launch_verbalized_distributed.sh configs/llava_med_baseline_cot.yaml

# VCAP (Medical) - Two-stage medical image description
./launch_verbalized_distributed.sh configs/llava_med_vcap.yaml
```

**What happens:**
- Loads filtered SLAKE dataset with English "what" questions
- Uses LLaVA-Med model (microsoft/llava-med-v1.5-mistral-7b)
- Generates 20 responses per medical image with confidence scores
- Medical-specific prompts with anatomical reasoning
- Saves to `outputs_feb_25/llava_med_{method}_slake/`
- **Automatically merges** results at rank 0 (no manual merge needed)

### Output Structure

```
outputs_feb_25/llava_med_baseline_cot_slake/
├── all_results/                      # ✅ Merged results (auto-created by rank 0)
│   ├── explanations_baseline_cot_med_xml_{qid}.pkl
│   └── ... (all questions from all ranks)
├── rank_0/                           # Original rank-specific results (preserved)
│   └── ...
├── rank_1/
│   └── ...
├── rank_2/
│   └── ...
└── rank_3/
    └── ...
```

### Key Differences from Standard VQA

- **Medical Examples**: Chest X-rays, CT scans, pathology images
- **Domain Vocabulary**: Anatomical structures, modalities, abnormalities
- **Two-stage VCAP**: First describes medical findings, then answers
- **Dataset**: SLAKE medical images vs. COCO natural images
- **Model**: LLaVA-Med (medical-tuned) vs. LLaVA (general)

**Note**: Results are automatically merged by rank 0 - use files in `all_results/` directory for evaluation.

---

This creates an `all_results/` folder in each output directory containing all 1000 pickle files.

### Data Format

Each pickle file contains:

```python
{
    'image_paths': ['path/to/image.jpg'],
    'question_ids': ['321476001'],
    'promptified_questions': ['Are the women happy?'],
    'answers': ['yes'],  # Ground truth
    'questions': ['Are the women happy?'],  # For compatibility
    'response_0': {
        'transition_scores': ndarray,  # Token-level log probabilities
        'decoded_outputs': str,  # Full model response
        'parsed_answer': str,  # Extracted answer
        'verbalized_confidence': float,  # 0.0-1.0
        'parsing_successful': bool,
        'prompting_method': 'baseline_cot_xml',
        'question_id': '321476001'
    }
}
```

### Customization

Edit the config YAML files to modify:

- **Model**: Change `mm_model.model_path` (default: `llava-hf/llava-1.5-7b-hf`)
- **Generation parameters**: Adjust `temperature`, `top_p`, `num_beams`, `max_new_tokens`
- **Data**: Update `data.samples`, `data.annotation_file`, `data.question_file`
- **Output format**: Set `verbalized_prompting.format` to `xml` or `json`
- **Output directory**: Modify `logging.explanation_dir`

### Evaluation

After collecting results, evaluate calibration metrics:

```bash
python evaluate_verbalized_calibration.py --results_dir verbalized_outputs_baseline_cot/all_results
```

This computes:
- **ECE** (Expected Calibration Error)
- **Accuracy** vs ground truth answers
- **Confidence distributions**
- **Reliability diagrams**

## Bayesian Grounding with MC Dropout

This repository now includes a **Bayesian approach** to grounding using **Monte Carlo Dropout (MC Dropout)** instead of temperature scaling.

### Key Differences

| Approach | Temperature Scaling (Previous) | MC Dropout (New) |
|----------|-------------------------------|------------------|
| **Method** | Post-processing calibration | Bayesian inference with dropout |
| **Forward Passes** | 1 | n_samples (default: 10) |
| **Output** | Single calibrated score | Mean + variance/std |
| **Uncertainty Type** | Empirical calibration | Epistemic (model) uncertainty |

### Models Used

- **Grounding DINO**: `IDEA-Research/grounding-dino-tiny` (same as previous experiments)
- **SAM**: `facebook/sam-vit-base` (optional segmentation)

### How MC Dropout Works

1. **Enable dropout at inference time**: Set model to eval mode, then selectively re-enable dropout layers
2. **Multiple forward passes**: Run the model n_samples times with different dropout masks
3. **Compute statistics**: Calculate mean, variance, and standard deviation of detection scores

The variance/std directly measures the model's uncertainty about its predictions.

### Usage

**Run Bayesian grounding with distributed processing (4 GPUs):**

```bash
./launch_bayesian_grounding_distributed.sh configs/bayesian_grounding_vqa.yaml 4
```

**Or manually with torchrun:**

```bash
torchrun --nproc_per_node=4 \
    src2/main_grounding_bayesian_mc_dropout.py \
    --config configs/bayesian_grounding_vqa.yaml
```

**Single GPU (non-distributed):**

```bash
python src2/main_grounding_bayesian_mc_dropout.py \
    --config configs/bayesian_grounding_vqa.yaml \
    --no_distributed
```

### Configuration

Edit `configs/bayesian_grounding_vqa.yaml`:

```yaml
bayesian:
  method: "mc_dropout"
  n_samples: 10  # Number of forward passes (10-50 recommended)

grounding:
  detector_id: "IDEA-Research/grounding-dino-tiny"
  threshold: 0.01
  use_sam: true  # Enable SAM segmentation
```

**Trade-off for n_samples:**
- **5-10**: Fast, reasonable uncertainty estimates
- **20**: Better accuracy, moderate computation
- **50-100**: High accuracy, slower

### Output Format

Each processed question generates a pickle file with MC Dropout results:

```python
{
    'question_id': '321476001',
    'bayesian_method': 'mc_dropout',
    'n_samples': 10,
    'response_0': {
        'decoded_outputs': 'yes',
        'grounding_mc_dropout_mean': 0.75,      # Mean score
        'grounding_mc_dropout_std': 0.12,       # Uncertainty (std)
        'grounding_mc_dropout_variance': 0.014, # Variance
        'grounding_mc_dropout_scores': [...],   # All n_samples scores
        'grounding_mc_dropout_sam_score': 0.76  # With SAM (optional)
    }
}
```

### Files

- **Script**: `src2/main_grounding_bayesian_mc_dropout.py`
- **Utils**: Added functions in `src2/inference_utils.py`
- **Config**: `configs/bayesian_grounding_vqa.yaml`
- **Launcher**: `launch_bayesian_grounding_distributed.sh`
- **Documentation**: `BAYESIAN_GROUNDING_MC_DROPOUT_README.md`

## Grounding 

### VCAP Grounding (Parallel - 4 GPUs each)

```bash
# Run GDSAM
bash launch_grounding.sh gdsam configs/grounding_vcap_vqa.yaml 4

# Run Qwen VL
bash launch_grounding.sh qwen configs/grounding_vcap_vqa.yaml 4

# Run Llama 3.2
bash launch_grounding.sh llama32 configs/grounding_vcap_vqa.yaml 4
```

### CoT Grounding (Parallel - 4 GPUs each)

```bash
# Run GDSAM
bash launch_grounding.sh gdsam configs/grounding_cot_vqa.yaml 4

# Run Qwen VL  
bash launch_grounding.sh qwen configs/grounding_cot_vqa.yaml 4

# Run Llama 3.2
bash launch_grounding.sh llama32 configs/grounding_cot_vqa.yaml 4
```

**Note:** Each command runs in parallel across 4 GPUs using `torchrun`. You can run all 3 methods sequentially with:
```bash
bash run_cot_grounding.sh
```


## Issues 

for qwen, we were getting qwen_2,5vl_ import error, and this was fixed by
```bash 
pip uninstall transformers
pip install git+https://github.com/huggingface/transformers.git@v4.49.0
```

Got issue MllamaforConditionalGeneration not found, fixed by upgrading transformers to v4.49.0, which includes the new MLLamaForConditionalGeneration class needed for LLaVA-Med.    
```bash
pip install "transformers>=4.49.0"
```

#### Med-LLava - CUDA Setup Failed with bitsandbytes

If you encounter the following error when running LLaVA-Med:

```
RuntimeError: Failed to import transformers.generation.utils because of the following error:

CUDA Setup failed despite GPU being available. Please run the following command to get more information:

python -m bitsandbytes
```

**Solution**: This occurs because bitsandbytes cannot find the CUDA libraries. Since LLaVA-Med uses float16 precision (not quantization), you can safely remove bitsandbytes:

```Shell
# Run the fix script from the project root directory
cd /path/to/Multimodal-Uncertainty-Quantification
bash fix_llava_med.sh
```

Or manually fix it:

```Shell
conda activate llava-med
pip uninstall -y bitsandbytes
pip uninstall -y accelerate
pip install accelerate --no-deps
pip install psutil pyyaml huggingface-hub safetensors
```

After applying the fix, test your installation with:

```Shell
python test_llava.py --case med --question 'What do you see?' --image_path 'train2014/COCO_train2014_000000000260.jpg'
```