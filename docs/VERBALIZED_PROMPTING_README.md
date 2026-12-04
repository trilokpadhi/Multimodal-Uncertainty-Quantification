# Verbalized Prompting Methods for Confidence Estimation

This document describes the two new verbalized prompting methods implemented for explicit uncertainty quantification in vision-language models (LLaVA).

## Overview

**Verbalized prompting** is a technique where we explicitly ask the model to express its confidence level in addition to providing an answer. This allows us to capture the model's self-assessed uncertainty in a structured format.

Two methods have been implemented:
1. **JSON-based verbalized prompting** - Model outputs confidence in JSON format
2. **XML-based verbalized prompting** - Model outputs confidence in XML format

## Methods

### 1. JSON-based Verbalized Prompting

#### Function
```python
generate_explanations_MM_verbalized_json(model, processor, sample, rank, params, config_logging)
```

#### Prompt Format
The model is prompted to respond in the following JSON format:
```json
{
    "answer": "your answer here",
    "confidence": 0.XX
}
```

Where:
- `answer`: The model's response to the question
- `confidence`: A float between 0 and 1 representing confidence (0 = not confident, 1 = completely confident)

#### Example Prompt
```
Question: What medical condition is shown in this X-ray image?

Please provide your answer in the following JSON format:
{
    "answer": "your answer here",
    "confidence": 0.XX
}

Where 'confidence' is a number between 0 and 1 representing how confident you are in your answer.
```

#### Output Structure
Each response contains:
- `prompt`: The full prompt sent to the model
- `decoded_outputs`: Raw model output
- `parsed_answer`: Extracted answer from JSON
- `verbalized_confidence`: Extracted confidence score (0-1, or -1 if parsing failed)
- `parsing_successful`: Boolean indicating if JSON parsing succeeded
- `prompting_method`: 'json'
- `transition_scores`: Token-level transition scores
- `generated_token_ids`: Generated token IDs

### 2. XML-based Verbalized Prompting

#### Function
```python
generate_explanations_MM_verbalized_xml(model, processor, sample, rank, params, config_logging)
```

#### Prompt Format
The model is prompted to respond in the following XML format:
```xml
<response>
    <answer>your answer here</answer>
    <confidence>0.XX</confidence>
</response>
```

Where:
- `<answer>`: The model's response to the question
- `<confidence>`: A float between 0 and 1 representing confidence

#### Example Prompt
```
Question: What medical condition is shown in this X-ray image?

Please provide your answer in the following XML format:
<response>
    <answer>your answer here</answer>
    <confidence>0.XX</confidence>
</response>

Where 'confidence' is a number between 0 and 1 representing how confident you are in your answer.
```

#### Output Structure
Each response contains:
- `prompt`: The full prompt sent to the model
- `decoded_outputs`: Raw model output
- `parsed_answer`: Extracted answer from XML
- `verbalized_confidence`: Extracted confidence score (0-1, or -1 if parsing failed)
- `parsing_successful`: Boolean indicating if XML parsing succeeded
- `prompting_method`: 'xml'
- `transition_scores`: Token-level transition scores
- `generated_token_ids`: Generated token IDs

## Usage

### Basic Usage

```python
from inference_utils import (
    generate_explanations_MM_verbalized_json,
    generate_explanations_MM_verbalized_xml
)

# Setup
model = ...  # Load your LLaVA model
processor = ...  # Load processor
sample = {
    'image_paths': ['path/to/image.jpg'],
    'question_ids': ['q001'],
    'promptified_questions': ['What is shown in this image?']
}
rank = 0  # GPU rank
params = {
    'temperature': 0.7,
    'top_p': 0.9,
    'num_beams': 1,
    'max_new_tokens': 512,
    'no_of_responses_sampled_per_image': 5
}
config_logging = {
    'explanation_dir': './outputs'
}

# Generate with JSON method
result_file = generate_explanations_MM_verbalized_json(
    model, processor, sample, rank, params, config_logging
)

# Generate with XML method
result_file = generate_explanations_MM_verbalized_xml(
    model, processor, sample, rank, params, config_logging
)
```

### Using the Test Script

A test script is provided to try out both methods:

```bash
# Test JSON method
python src2/test_verbalized_prompting.py \
    --config configs/your_config.yaml \
    --method json \
    --image path/to/test_image.jpg \
    --question "What is in this image?"

# Test XML method
python src2/test_verbalized_prompting.py \
    --config configs/your_config.yaml \
    --method xml \
    --image path/to/test_image.jpg \
    --question "What is in this image?"

# Test both methods
python src2/test_verbalized_prompting.py \
    --config configs/your_config.yaml \
    --method both
```

### Loading and Analyzing Results

```python
import pickle
import numpy as np

# Load results
with open('outputs/explanations_json_q001.pkl', 'rb') as f:
    results = pickle.load(f)

# Analyze verbalized confidence
confidences = []
for key in results.keys():
    if key.startswith('response_'):
        response = results[key]
        if response['parsing_successful']:
            confidences.append(response['verbalized_confidence'])
            print(f"Answer: {response['parsed_answer']}")
            print(f"Confidence: {response['verbalized_confidence']:.3f}")

# Statistics
if confidences:
    print(f"\nMean confidence: {np.mean(confidences):.3f}")
    print(f"Std confidence: {np.std(confidences):.3f}")
    print(f"Min confidence: {np.min(confidences):.3f}")
    print(f"Max confidence: {np.max(confidences):.3f}")
```

## Advantages and Considerations

### Advantages
1. **Explicit Uncertainty**: The model directly expresses its uncertainty level
2. **Structured Output**: Easy to parse and analyze confidence scores
3. **Interpretable**: Direct confidence values are easier to interpret than token probabilities
4. **Flexible**: Can be adapted to different question types and domains

### Considerations
1. **Model Calibration**: The verbalized confidence may not be well-calibrated and should be validated
2. **Parsing Robustness**: Models may not always follow the exact format, so parsing can fail
3. **Token Budget**: Structured output requires more tokens, reducing the space for the actual answer
4. **Prompt Sensitivity**: Results may vary based on exact prompt wording

## Comparison: JSON vs XML

| Aspect | JSON | XML |
|--------|------|-----|
| **Compactness** | More compact | More verbose |
| **Human Readability** | Good | Good |
| **Parsing Robustness** | Good (handles malformed JSON better) | Moderate (strict tag matching) |
| **Model Familiarity** | High (JSON is common in training data) | Moderate |
| **Extensibility** | Easy to add fields | Easy to add tags |

## Integration with Existing Pipeline

To integrate verbalized prompting into your existing pipeline:

1. **Replace or augment existing inference functions** in your main pipeline scripts
2. **Update configuration files** to specify which prompting method to use
3. **Modify evaluation scripts** to use `verbalized_confidence` field
4. **Compare with existing uncertainty methods** (e.g., token probabilities, ensemble variance)

Example integration:
```python
# In your main pipeline
if config.get('use_verbalized_prompting', False):
    method = config.get('verbalized_method', 'json')
    
    if method == 'json':
        result = generate_explanations_MM_verbalized_json(...)
    elif method == 'xml':
        result = generate_explanations_MM_verbalized_xml(...)
else:
    result = generate_explanations_MM(...)  # Original method
```

## Future Enhancements

Possible extensions to this work:
1. **Multi-aspect confidence**: Ask for confidence on different aspects (e.g., detection, classification, reasoning)
2. **Explanation of uncertainty**: Ask the model to explain why it has low confidence
3. **Calibration post-processing**: Apply temperature scaling or Platt scaling to verbalized confidences
4. **Chain-of-thought prompting**: Combine with reasoning steps before confidence estimation
5. **LLaVA-Med specific version**: Adapt for medical domain with specialized prompts

## References

- LLaVA: Large Language and Vision Assistant
- Chain-of-Thought Prompting
- Self-Consistency Improves Chain of Thought Reasoning in Language Models
- Teaching Models to Express Their Uncertainty in Words

## Implementation Details

**Location**: `/src2/inference_utils.py`

**Functions**:
- `generate_explanations_MM_verbalized_json()` - Lines added after `generate_explanations_MM_med()`
- `generate_explanations_MM_verbalized_xml()` - Lines added after JSON method

**Dependencies**:
- `torch`
- `transformers`
- `PIL`
- `json` (for JSON parsing)
- `xml.etree.ElementTree` (for XML parsing)
- `re` (for regex-based extraction)

## Troubleshooting

### Issue: Parsing always fails
- **Solution**: Check if the model is actually generating the requested format. Print `decoded_outputs` to see what the model produces.
- **Alternative**: Adjust the prompt to be more explicit or provide few-shot examples

### Issue: Confidence values are always very high or very low
- **Solution**: The model may not be well-calibrated. Consider:
  - Using temperature scaling
  - Collecting more samples to compute statistics
  - Comparing verbalized confidence with token-level probabilities

### Issue: Model ignores the format instruction
- **Solution**: 
  - Try few-shot prompting with examples
  - Increase `max_new_tokens` to give the model more space
  - Experiment with different instruction phrasings

## Contact

For questions or issues related to verbalized prompting implementation, please refer to the main project documentation or open an issue.
