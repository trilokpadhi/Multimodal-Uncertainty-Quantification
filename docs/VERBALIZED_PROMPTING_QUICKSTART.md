# Quick Start: Verbalized Prompting for Confidence Estimation

## What is Verbalized Prompting?

Verbalized prompting is a technique where we explicitly ask the vision-language model to express its confidence level along with its answer. Instead of just getting "The image shows pneumonia", we get:

**JSON format:**
```json
{
    "answer": "The image shows pneumonia",
    "confidence": 0.85
}
```

**XML format:**
```xml
<response>
    <answer>The image shows pneumonia</answer>
    <confidence>0.85</confidence>
</response>
```

## Files Created

1. **Core Implementation**: [src2/inference_utils.py](src2/inference_utils.py)
   - `generate_explanations_MM_verbalized_json()` - JSON-based method
   - `generate_explanations_MM_verbalized_xml()` - XML-based method

2. **Test Script**: [src2/test_verbalized_prompting.py](src2/test_verbalized_prompting.py)
   - Standalone script to test both methods

3. **Comparison Tool**: [src2/compare_uncertainties.py](src2/compare_uncertainties.py)
   - Compare verbalized confidence with token-level probabilities

4. **Documentation**: [VERBALIZED_PROMPTING_README.md](VERBALIZED_PROMPTING_README.md)
   - Comprehensive documentation

5. **Config Example**: [configs/verbalized_prompting_config.yaml](configs/verbalized_prompting_config.yaml)
   - Example configuration file

## Quick Test

### Step 1: Test with a sample image

```bash
cd /staging/users/tpadhi1/Multimodal-Uncertainty-Quantification

# Test JSON method
python src2/test_verbalized_prompting.py \
    --config configs/verbalized_prompting_config.yaml \
    --method json \
    --image path/to/your/image.jpg \
    --question "What is shown in this medical image?"

# Test XML method
python src2/test_verbalized_prompting.py \
    --config configs/verbalized_prompting_config.yaml \
    --method xml \
    --image path/to/your/image.jpg \
    --question "What is shown in this medical image?"
```

### Step 2: Use in your pipeline

```python
from src2.inference_utils import (
    generate_explanations_MM_verbalized_json,
    generate_explanations_MM_verbalized_xml
)

# Your existing setup
model = ...  # LLaVA model
processor = ...  # LLaVA processor
sample = {
    'image_paths': ['path/to/image.jpg'],
    'question_ids': ['q001'],
    'promptified_questions': ['What is in this image?']
}

# Use JSON verbalized prompting
result_file = generate_explanations_MM_verbalized_json(
    model=model,
    processor=processor,
    sample=sample,
    rank=0,
    params={
        'temperature': 0.7,
        'top_p': 0.9,
        'num_beams': 1,
        'max_new_tokens': 512,
        'no_of_responses_sampled_per_image': 5
    },
    config_logging={
        'explanation_dir': './outputs'
    }
)

# Load results
import pickle
with open(f'./outputs/{result_file}', 'rb') as f:
    results = pickle.load(f)

# Access verbalized confidence
for key in results.keys():
    if key.startswith('response_'):
        print(f"Answer: {results[key]['parsed_answer']}")
        print(f"Confidence: {results[key]['verbalized_confidence']}")
```

### Step 3: Compare with baseline

```bash
# Generate baseline results first (using standard method)
# Then run comparison

python src2/compare_uncertainties.py \
    --verbalized_results ./outputs/explanations_json_q001.pkl \
    --output_dir ./comparison_results
```

This will generate:
- Distribution plots of verbalized confidence
- Scatter plots comparing with token probabilities
- Correlation statistics

## Key Features

✅ **Two Methods**: JSON and XML-based structured output  
✅ **Robust Parsing**: Handles malformed responses gracefully  
✅ **Easy Integration**: Drop-in replacement for existing inference functions  
✅ **Comprehensive Output**: Includes raw output, parsed values, and parsing status  
✅ **Comparison Tools**: Compare verbalized confidence with token-level metrics  

## Output Structure

Each response contains:
- `decoded_outputs`: Raw model output
- `parsed_answer`: Extracted answer text
- `verbalized_confidence`: Confidence score (0-1, or -1 if parsing failed)
- `parsing_successful`: Boolean indicating parsing success
- `prompting_method`: 'json' or 'xml'
- `transition_scores`: Token-level probabilities (for comparison)

## Next Steps

1. **Test on your dataset**: Try both methods on your medical imaging dataset
2. **Analyze calibration**: Check if verbalized confidence correlates with accuracy
3. **Compare methods**: See which format (JSON vs XML) works better with your model
4. **Integrate into pipeline**: Add to your main inference pipeline
5. **Evaluate**: Compare with your existing uncertainty quantification methods

## Notes

- **Token Budget**: Structured output requires more tokens. You may need to increase `max_new_tokens`
- **Calibration**: Verbalized confidence may not be well-calibrated initially. Consider temperature scaling
- **Prompt Engineering**: Experiment with different prompt phrasings for better results
- **Model-specific**: Some models may follow instructions better than others

## Support

For detailed documentation, see [VERBALIZED_PROMPTING_README.md](VERBALIZED_PROMPTING_README.md)

For questions or issues, check the main project documentation.

---

**Happy experimenting with verbalized prompting! 🚀**
