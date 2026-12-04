# Bayesian Grounding Implementation - Quick Start

## Overview
This pipeline implements Bayesian epistemic uncertainty quantification for multimodal VQA using dual environments for compatibility.

## Environment Setup

**Dual Environment Architecture:**
- **llava_test** (conda) - LLaVA inference & metrics
- **BayesAdapt/.venv** (virtualenv) - Bayesian grounding with ScalaBL

## Usage

### Quick Start (Automated)

```bash
# Complete pipeline with 100 samples
./run_bayesian_pipeline.sh 100
```

### Manual Execution

**Step 1: LLaVA Inference**
```bash
conda activate llava_test
python src2/main.py --config configs/llava_slake_random.yaml --num_samples 100
```

**Step 2: Bayesian Grounding**
```bash
source BayesAdapt/.venv/bin/activate
python src2/main_grounding_qwen_bayesian.py \
    --config configs/bayesian_slake.yaml \
    --num_samples 100 \
    --no_distributed
deactivate
```

**Step 3: Metrics Generation**
```bash
conda activate llava_test
# TODO: python src2/generate_metrics_bayesian.py
```

## Testing

```bash
# Test on 5 samples
./test_bayesian_grounding.sh
```

## Output Structure

```
my_outputs_slake_random/
├── explanations/          # LLaVA responses (20 per question)
├── bayesian_grounding/    # Bayesian grounding outputs
│   ├── grounding_*.pkl    # Per-response grounding scores
│   └── aggregated.pkl     # g_BMA, g_std per question
└── bayesian_metrics.csv   # c_final = c_UQ × g_BMA × (1 - g_std)
```

## Three-Factor Uncertainty Model

```python
c_final = c_UQ × g_BMA × (1 - g_std)
```

- **c_UQ**: Self-consistency (aleatoric uncertainty)
- **g_BMA**: Mean grounding score (Bayesian model averaging)
- **(1 - g_std)**: Epistemic confidence

## Key Parameters

- **M=10**: Bayesian samples per LLaVA response
- **N=20**: LLaVA responses per question
- **Total samples**: 10 × 20 = 200 grounding verifications per question

## Troubleshooting

### Environment Issues
```bash
# Check llava_test
conda activate llava_test
python -c "import transformers; print(transformers.__version__)"

# Check BayesAdapt .venv
source BayesAdapt/.venv/bin/activate
python -c "from bayesadapt.trainers import Trainer; print('OK')"
```

### Checkpoint Not Found
Verify: `BayesAdapt/logs2/Qwen/Qwen3-VL-8B-Instruct/16bit/scalabl/rank8/vlm/seed0/slake/state_dict.pt`

### CUDA Memory
Reduce batch size in configs/bayesian_slake.yaml

## Files Reference

- [run_bayesian_pipeline.sh](run_bayesian_pipeline.sh) - Complete automation
- [test_bayesian_grounding.sh](test_bayesian_grounding.sh) - Small-scale testing
- [src2/main_grounding_qwen_bayesian.py](src2/main_grounding_qwen_bayesian.py) - Bayesian grounding
- [configs/bayesian_slake.yaml](configs/bayesian_slake.yaml) - Configuration
- [BAYESIAN_GROUNDING_ARCHITECTURE.md](BAYESIAN_GROUNDING_ARCHITECTURE.md) - Full architecture

For detailed architecture, see [BAYESIAN_GROUNDING_ARCHITECTURE.md](BAYESIAN_GROUNDING_ARCHITECTURE.md).
