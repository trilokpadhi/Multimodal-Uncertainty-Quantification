# CLIP Grounding Integration

## Overview

Added CLIP (Contrastive Language-Image Pre-training) as a fourth grounding model alongside GDSAM, Llama32 11B, and Qwen VL 2.5 7B. CLIP computes image-text similarity scores to ground verbalized confidence predictions.

## Implementation Details

### 1. Files Modified/Created

**Modified Files:**
- [launch_grounding.sh](launch_grounding.sh): Added 'clip' method with port 29513
- [src2/inference_utils.py](src2/inference_utils.py): Implemented `generate_clip_scores()` function (lines 2872-2978)
- [src2/main_grounding_clip.py](src2/main_grounding_clip.py): Updated to handle rank directories and use config-based model path

**Created Files:**
- [configs/grounding_cot_clip_vqa.yaml](configs/grounding_cot_clip_vqa.yaml): Config for CLIP grounding on CoT baseline outputs
- [configs/grounding_vcap_clip_vqa.yaml](configs/grounding_vcap_clip_vqa.yaml): Config for CLIP grounding on VCAP outputs
- [docs/clip-grounding-integration.md](docs/clip-grounding-integration.md): This documentation

### 2. Technical Architecture

**Model:** `openai/clip-vit-base-patch32` (transformers library)

**Key Function:** `generate_clip_scores()` in [src2/inference_utils.py](src2/inference_utils.py)
- **Input:** Verbalized explanation pickle files
- **Process:** 
  - Loads image and response text
  - Computes CLIP similarity score using `CLIPModel` and `CLIPProcessor`
  - Similarity = `model(image, text).logits_per_image`
- **Output:** Saves `clipscore_{question_id}.pkl` with similarity scores for each response

**Directory Structure:**
```
outputs_feb_25/
├── baseline_cot/
│   └── rank_0/, rank_1/, rank_2/, rank_3/  # Input verbalized outputs
│       └── *.pkl
└── baseline_cot_grounded/
    └── clip/  # Output CLIP scores
        └── clipscore_*.pkl

outputs_feb_25/
├── vcap/
│   └── rank_0/, rank_1/, rank_2/, rank_3/  # Input verbalized outputs
│       └── *.pkl
└── vcap_grounded/
    └── clip/  # Output CLIP scores
        └── clipscore_*.pkl
```

### 3. Usage Instructions

#### Run CLIP Grounding on CoT Baseline:
```bash
bash launch_grounding.sh clip configs/grounding_cot_clip_vqa.yaml 4
```

#### Run CLIP Grounding on VCAP:
```bash
bash launch_grounding.sh clip configs/grounding_vcap_clip_vqa.yaml 4
```

#### Run All Grounding Methods (GDSAM, Llama32, Qwen, CLIP):
```bash
# For CoT baseline
bash launch_grounding.sh gdsam configs/grounding_cot_vqa.yaml 4
bash launch_grounding.sh llama32 configs/grounding_cot_llama32_vqa.yaml 4
bash launch_grounding.sh qwen configs/grounding_cot_qwen_vqa.yaml 4
bash launch_grounding.sh clip configs/grounding_cot_clip_vqa.yaml 4

# For VCAP
bash launch_grounding.sh gdsam configs/grounding_vcap_vqa.yaml 4
bash launch_grounding.sh llama32 configs/grounding_vcap_llama32_vqa.yaml 4
bash launch_grounding.sh qwen configs/grounding_vcap_qwen_vqa.yaml 4
bash launch_grounding.sh clip configs/grounding_vcap_clip_vqa.yaml 4
```

### 4. Configuration Format

**Config Structure** ([configs/grounding_cot_clip_vqa.yaml](configs/grounding_cot_clip_vqa.yaml)):
```yaml
grounding:
  clip_model_path: "openai/clip-vit-base-patch32"

logging:
  explanation_dir: "outputs_feb_25/baseline_cot"
  grounding_dir_with_clip: "outputs_feb_25/baseline_cot_grounded/clip"
```

**Key Parameters:**
- `clip_model_path`: HuggingFace model identifier for CLIP (default: `openai/clip-vit-base-patch32`)
- `explanation_dir`: Directory containing verbalized output pickle files (supports rank subdirectories)
- `grounding_dir_with_clip`: Output directory for CLIP grounding scores

### 5. Integration with Evaluation Pipeline

To evaluate CLIP grounding alongside other methods, update the evaluation scripts to include CLIP directories:

**Example for CoT evaluation:**
```bash
GROUNDING_DIRS=(
    "outputs_feb_25/baseline_cot_grounded/gdsam"
    "outputs_feb_25/baseline_cot_grounded/llama32_11b"
    "outputs_feb_25/baseline_cot_grounded/qwen_vl_25_7b"
    "outputs_feb_25/baseline_cot_grounded/clip"  # Add CLIP
)
```

**Expected Output:**
- 5 ECE scores per verbalized method: Baseline + GDSAM + Llama32 + Qwen + CLIP
- N_Questions should be ~1000 for each method (after merging all ranks)

## Comparison with BioMedCLIP

The codebase also includes `generate_biomedclip_scores()` which uses the open_clip library with BioMedCLIP for medical domain images. Key differences:

| Aspect | CLIP (this implementation) | BioMedCLIP |
|--------|---------------------------|------------|
| Library | transformers | open_clip |
| Model | openai/clip-vit-base-patch32 | microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 |
| Domain | General images | Medical images |
| API | CLIPModel + CLIPProcessor | create_model_from_pretrained + separate preprocess/tokenizer |
| Output key | `clip_score` | `biomedclip_score` |

## Port Assignments

Port assignments for distributed processing (to avoid conflicts):
- GDSAM: 29510
- Qwen VL: 29511
- Llama32 11B: 29512
- **CLIP: 29513** (new)

## Dependencies

Required packages (already in environment):
- `transformers`: For CLIPModel and CLIPProcessor
- `torch`: PyTorch backend
- `Pillow`: Image loading
- `tqdm`: Progress tracking

## Notes

1. **Rank Directory Support:** CLIP grounding script automatically handles both:
   - Files directly in `explanation_dir`
   - Files in rank subdirectories (`rank_0/`, `rank_1/`, etc.)

2. **Question ID Handling:** Supports both `question_ids` and `qids` keys in pickle files (VQA vs SLAKE formats)

3. **Path Conversion:** Automatically converts old mount paths to current staging paths

4. **Skip Existing:** Skips processing if CLIP score file already exists (idempotent)

5. **GPU Memory:** CLIP is more memory-efficient than Llama32/Qwen since it's a smaller model (~150M params vs 7-11B)

## Future Work

- Evaluate CLIP grounding performance vs other methods
- Consider BioMedCLIP for medical-specific datasets (SLAKE)
- Experiment with other CLIP variants (CLIP-L, CLIP-H)
- Compare zero-shot CLIP with fine-tuned medical vision models
