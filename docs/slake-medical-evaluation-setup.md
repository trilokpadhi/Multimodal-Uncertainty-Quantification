# SLAKE Medical VQA Evaluation Setup

## Overview

Complete calibration evaluation pipeline for LLaVA-Med on SLAKE dataset with 3 medical grounding models: BioMedCLIP, Llama 3.2V 11B, and Med Qwen VL 2B.

## Architecture

### Verbalized Method
- **LLaVA-Med Baseline CoT on SLAKE**
  - Model: `microsoft/llava-med-v1.5-mistral-7b`
  - Output: `outputs_feb_25/llava_med_baseline_cot_slake/`
  - Format: Chain-of-Thought with XML verbalized confidence

### Medical Grounding Models

1. **BioMedCLIP** - Medical domain CLIP
   - Model: `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`
   - Type: Image-text similarity (continuous scores)
   - Framework: open_clip
   - Trained on: PubMed medical images

2. **Llama 3.2V 11B**
   - Model: `meta-llama/Llama-3.2-11B-Vision-Instruct`
   - Type: Binary yes/no grounding
   - Reuses existing VQA implementation

3. **Med Qwen VL 2B**
   - Model: `AdaptLLM/biomed-Qwen2-VL-2B-Instruct`
   - Type: Binary yes/no grounding
   - Fine-tuned for medical domain

## Files Created

### Configuration Files
- [configs/grounding_med_cot_biomedclip_slake.yaml](configs/grounding_med_cot_biomedclip_slake.yaml) - BioMedCLIP config
- [configs/grounding_med_cot_llama32_slake.yaml](configs/grounding_med_cot_llama32_slake.yaml) - Llama32 config
- [configs/grounding_med_cot_qwen_slake.yaml](configs/grounding_med_cot_qwen_slake.yaml) - Med Qwen config

### Launcher Scripts
- [launch_med_grounding.sh](launch_med_grounding.sh) - Unified launcher for all 3 medical grounding models
- [run_med_slake_eval.sh](run_med_slake_eval.sh) - Evaluation script for SLAKE results

### Updated Scripts
- [src2/med/main_grounding_biomedclip_med.py](src2/med/main_grounding_biomedclip_med.py) - Updated to handle rank directories
- [src2/med/main_grounding_qwen_VL_med.py](src2/med/main_grounding_qwen_VL_med.py) - Updated to handle rank directories
- [src2/inference_utils.py](src2/inference_utils.py) - Updated `generate_biomedclip_scores()` to compute averages
- [normalize_clip_scores.py](normalize_clip_scores.py) - Updated to handle both CLIP and BioMedCLIP
- [src2/evaluate_verbalized_with_grounding.py](src2/evaluate_verbalized_with_grounding.py) - Added BioMedCLIP and Med Qwen recognition

## Usage Workflow

### Step 1: Generate Grounding Scores

**BioMedCLIP:**
```bash
bash launch_med_grounding.sh biomedclip configs/grounding_med_cot_biomedclip_slake.yaml 4
```

**Llama 3.2V 11B:**
```bash
bash launch_med_grounding.sh llama32 configs/grounding_med_cot_llama32_slake.yaml 4
```

**Med Qwen VL:**
```bash
bash launch_med_grounding.sh qwen configs/grounding_med_cot_qwen_slake.yaml 4
```

### Step 2: Normalize BioMedCLIP Scores

```bash
python normalize_clip_scores.py outputs_feb_25/llava_med_baseline_cot_slake_grounded/biomedclip/
```

The script automatically detects BioMedCLIP scores and normalizes them to [0, 1] range.

### Step 3: Evaluate with Calibration

```bash
bash run_med_slake_eval.sh
```

Expected output: **5 ECE scores**
1. LLaVA-Med baseline (no grounding)
2. LLaVA-Med + Temperature Scaling
3. LLaVA-Med + BioMedCLIP
4. LLaVA-Med + Llama32 11B
5. LLaVA-Med + Med Qwen VL

## Output Structure

```
outputs_feb_25/
├── llava_med_baseline_cot_slake/          # Verbalized outputs
│   ├── rank_0/, rank_1/, rank_2/, rank_3/
│   └── all_results/                        # Merged results
└── llava_med_baseline_cot_slake_grounded/  # Grounding scores
    ├── biomedclip/
    │   └── clipscore_*.pkl                 # BioMedCLIP scores
    ├── llama32_11b/
    │   └── grounding_*.pkl                 # Binary yes/no responses
    └── med_qwen/
        └── grounding_*.pkl                 # Binary yes/no responses
```

## Key Implementation Details

### BioMedCLIP Score Handling
- Computes image-text similarity for each response
- Averages scores across all responses per question
- Stores average in `response_0['biomedclip_score']` for evaluation
- Requires normalization to [0, 1] range before evaluation

### Med Qwen Differences
- Uses biomed-specific fine-tuned model (2B parameters)
- Smaller than general Qwen VL 2.5 7B
- Output follows same binary yes/no format as Llama32

### Evaluation Integration
- Grounding model recognition updated in [evaluate_verbalized_with_grounding.py](src2/evaluate_verbalized_with_grounding.py#L452-L456)
- BioMedCLIP recognized as separate model from general CLIP
- Med Qwen recognized separately from general Qwen VL

## Port Assignments

Distributed processing port assignments (to avoid conflicts):
- BioMedCLIP: 29514
- Llama32: 29515
- Med Qwen: 29516

## Comparison: VQA vs SLAKE Grounding

| Aspect | VQA (General) | SLAKE (Medical) |
|--------|---------------|-----------------|
| Model | LLaVA 1.5 | LLaVA-Med |
| Dataset | MS COCO VQA | SLAKE Medical |
| Grounding 1 | GDSAM (segmentation) | BioMedCLIP (medical CLIP) |
| Grounding 2 | Llama32 11B | Llama32 11B (same) |
| Grounding 3 | Qwen VL 2.5 7B | Med Qwen VL 2B |
| Grounding 4 | CLIP (general) | - |
| Domain | General images | Medical images |

## Next Steps

1. **Run grounding** on all 3 models
2. **Normalize** BioMedCLIP scores
3. **Evaluate** to get calibrated ECE scores
4. **Compare** medical grounding vs general grounding performance
5. **Analyze** whether medical-specific models (BioMedCLIP, Med Qwen) improve calibration over general models

## Notes

- SLAKE uses `qids` key instead of `question_ids` (handled automatically)
- Med grounding scripts now properly handle rank subdirectories
- BioMedCLIP normalization handled by same script as general CLIP
- Temperature scaling baseline included for non-grounding comparison
