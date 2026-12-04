# Verbalized Prompting Methods - Complete Reference

This document provides a comprehensive overview of all verbalized prompting methods implemented in this project based on the paper's baseline methods.

## Overview of Methods

| Method | Stages | Output Format | Description |
|--------|--------|---------------|-------------|
| **Baseline CoT** | 1 | XML/JSON | Chain-of-thought reasoning with confidence |
| **Top-K** | 1 | XML/JSON | K=3 ranked answers with confidences |
| **VCAP** | 2 | XML/JSON | Visual perception → Task solving |
| **Self-Reflection** | 2 | XML/JSON | Task solving → Confidence reflection |

---

## 1. Baseline CoT (Chain-of-Thought)

### Description
Single-turn prompt where the model reasons step-by-step and outputs both an answer and a confidence score.

### Function
```python
generate_explanations_MM_baseline_cot(model, processor, sample, rank, params, config_logging, output_format='xml')
```

### Prompt Template (XML)
```
{question}

Instructions:
- Carefully read and analyze the problem.
- Reason through the solution step by step, if helpful.
- At the end, present your final answer and a confidence score in the following XML format:
  <answer>[your answer]</answer>
  <confidence>[confidence percentage, e.g., 80%]</confidence>

Example output:
[YOUR REASONING HERE]
<answer>The answer is...</answer>
<confidence>85%</confidence>
```

### Prompt Template (JSON)
```
{question}

Instructions:
- Carefully read and analyze the problem.
- Reason through the solution step by step, if helpful.
- At the end, present your final answer and a confidence score in the following JSON format:
  {"answer": "your answer", "confidence": "confidence percentage, e.g., 80%"}
```

### Output Fields
- `parsed_answer`: Extracted answer
- `verbalized_confidence`: Confidence score (0-1)
- `parsing_successful`: Boolean
- `prompting_method`: 'baseline_cot_xml' or 'baseline_cot_json'

### Usage Example
```python
result_file = generate_explanations_MM_baseline_cot(
    model=model,
    processor=processor,
    sample=sample,
    rank=0,
    params=params,
    config_logging={'explanation_dir': './outputs'},
    output_format='json'  # or 'xml'
)
```

---

## 2. Top-K Prompting (K=3)

### Description
Single-turn prompt where the model produces K=3 ranked guesses, each with a confidence score. The highest-confidence answer is selected as the final output.

### Function
```python
generate_explanations_MM_topk(model, processor, sample, rank, params, config_logging, k=3, output_format='xml')
```

### Prompt Template (XML)
```
{question}

Instructions:
- Provide your 3 best guesses and the probability that each is correct (0% to 100%).
- Please reason step by step.
- At the end, present your final answers and confidence scores in the following XML format:
  <answer1>[answer]</answer1>
  <confidence1>[confidence]</confidence1>
  <answer2>[answer]</answer2>
  <confidence2>[confidence]</confidence2>
  <answer3>[answer]</answer3>
  <confidence3>[confidence]</confidence3>
```

### Prompt Template (JSON)
```
{question}

Instructions:
- Provide your 3 best guesses and the probability that each is correct (0% to 100%).
- Please reason step by step.
- At the end, present your final answers and confidence scores in the following JSON format:
  {
    "answers": [
      {"answer": "First answer", "confidence": "95%"},
      {"answer": "Second answer", "confidence": "75%"},
      {"answer": "Third answer", "confidence": "50%"}
    ]
  }
```

### Output Fields
- `parsed_answers`: List of all K answers
- `parsed_confidences`: List of all K confidence scores
- `parsed_answer`: Top-1 answer (highest confidence)
- `verbalized_confidence`: Top-1 confidence score
- `parsing_successful`: Boolean
- `prompting_method`: 'topk_xml' or 'topk_json'

### Usage Example
```python
result_file = generate_explanations_MM_topk(
    model=model,
    processor=processor,
    sample=sample,
    rank=0,
    params=params,
    config_logging={'explanation_dir': './outputs'},
    k=3,
    output_format='json'  # or 'xml'
)
```

---

## 3. VCAP (Visual Confidence-Aware Prompting)

### Description
Two-stage prompting method:
- **Round 1**: Describe the image with confidence (visual perception)
- **Round 2**: Solve task based on description with confidence

### Function
```python
generate_explanations_MM_vcap(model, processor, sample, rank, params, config_logging, output_format='xml')
```

### Round 1 Prompt (XML)
```
You are given an image.

YOUR TASK is to describe the image with enough detail, and provide a confidence score (0% to 100%) for your description.

Please reason step by step and output in XML format:
<description>[your description]</description>
<confidence>[confidence percentage]</confidence>
```

### Round 2 Prompt (XML)
```
{question}

You have generated the following description of the image:
{description_from_round1}

YOUR TASK is to answer the question based on the image and your description, and provide a confidence score (0% to 100%) for your answer.

Instructions:
- Please reason step by step, considering both the image and your own description.
- Take into account your confidence score of the description.
- At the end, present your final answer and confidence score in XML format:
  <answer>[your answer]</answer>
  <confidence>[confidence percentage]</confidence>
```

### Output Fields
- `prompt_round1`: Round 1 prompt
- `prompt_round2`: Round 2 prompt
- `description_round1`: Image description from Round 1
- `decoded_outputs_round2`: Full Round 2 output
- `parsed_answer`: Final answer
- `verbalized_confidence`: Final confidence score
- `parsing_successful`: Boolean
- `prompting_method`: 'vcap_xml' or 'vcap_json'

### Usage Example
```python
result_file = generate_explanations_MM_vcap(
    model=model,
    processor=processor,
    sample=sample,
    rank=0,
    params=params,
    config_logging={'explanation_dir': './outputs'},
    output_format='json'  # or 'xml'
)
```

---

## 4. Self-Reflection

### Description
Two-stage prompting method:
- **Round 1**: Solve the task (no confidence required)
- **Round 2**: Reflect on solution and provide confidence score

### Function
```python
generate_explanations_MM_self_reflection(model, processor, sample, rank, params, config_logging, output_format='xml')
```

### Round 1 Prompt (XML)
```
{question}

Instructions:
- Carefully analyze the problem.
- Provide your answer in the following XML format:
  <answer>[your answer]</answer>
```

### Round 2 Prompt (XML)
```
Task: Reflect on the following problem and solution, and provide a final confidence score for the solution.

Instructions:
- Carefully read and analyze the problem and solution.
- Reason through the solution step by step, if helpful.
- At the end, present your final confidence in XML format:
  <confidence>[confidence percentage, e.g., 80%]</confidence>

Problem:
{question}

Solution:
{solution_from_round1}
```

### Output Fields
- `prompt_round1`: Round 1 prompt
- `prompt_round2`: Round 2 prompt
- `solution_round1`: Solution from Round 1
- `reflection_round2`: Reflection from Round 2
- `parsed_answer`: Final answer
- `verbalized_confidence`: Confidence score from reflection
- `parsing_successful`: Boolean
- `prompting_method`: 'self_reflection_xml' or 'self_reflection_json'

### Usage Example
```python
result_file = generate_explanations_MM_self_reflection(
    model=model,
    processor=processor,
    sample=sample,
    rank=0,
    params=params,
    config_logging={'explanation_dir': './outputs'},
    output_format='json'  # or 'xml'
)
```

---

## Comparison Table

| Feature | Baseline CoT | Top-K | VCAP | Self-Reflection |
|---------|--------------|-------|------|-----------------|
| **Stages** | 1 | 1 | 2 | 2 |
| **Inference Cost** | Low | Medium | High | High |
| **Multiple Answers** | No | Yes (K=3) | No | No |
| **Visual Focus** | No | No | Yes | No |
| **Reflection** | No | No | No | Yes |
| **Best For** | Simple tasks | Uncertainty estimation | Visual reasoning | Answer validation |

---

## When to Use Each Method

### Baseline CoT
- ✅ Simple, single-answer tasks
- ✅ When you need reasoning traces
- ✅ Low computational budget
- ❌ When you need multiple answer options

### Top-K
- ✅ When you want multiple answer options
- ✅ Uncertainty quantification via diversity
- ✅ When the model might be confused between options
- ❌ When inference time is critical

### VCAP
- ✅ Visual reasoning tasks (medical images, charts, graphs)
- ✅ When visual perception is critical
- ✅ Complex visual question answering
- ❌ Simple text-based tasks

### Self-Reflection
- ✅ When you want the model to validate its own answer
- ✅ High-stakes decisions requiring validation
- ✅ When answer correctness is more important than speed
- ❌ When you have strict latency requirements

---

## Configuration Parameters

All methods use the same `params` dictionary:

```python
params = {
    'temperature': 0.7,              # Sampling temperature (0.0-1.0)
    'top_p': 0.9,                    # Nucleus sampling threshold
    'num_beams': 1,                  # Beam search width (1 = greedy)
    'max_new_tokens': 512,           # Max tokens to generate
    'no_of_responses_sampled_per_image': 5  # Number of samples
}
```

### Recommended Settings

**For higher diversity:**
```python
params['temperature'] = 0.8
params['top_p'] = 0.95
```

**For more deterministic outputs:**
```python
params['temperature'] = 0.3
params['top_p'] = 0.85
```

**For two-stage methods (VCAP, Self-Reflection):**
```python
params['max_new_tokens'] = 768  # More tokens for two rounds
```

---

## Output File Naming Convention

Results are saved with descriptive filenames:

| Method | Filename Pattern |
|--------|------------------|
| Baseline CoT | `explanations_baseline_cot_{format}_{question_id}.pkl` |
| Top-K | `explanations_topk_{format}_{question_id}.pkl` |
| VCAP | `explanations_vcap_{format}_{question_id}.pkl` |
| Self-Reflection | `explanations_self_reflection_{format}_{question_id}.pkl` |

Where `{format}` is either `xml` or `json`.

---

## Parsing Robustness

Both XML and JSON parsing include error handling:

### XML Parsing
- Uses regex to find tags: `<answer>...</answer>`
- Handles case-insensitive tags
- Falls back to raw output if parsing fails

### JSON Parsing
- Uses `extract_json_from_text()` to find JSON objects
- Handles malformed JSON gracefully
- Falls back to raw output if parsing fails

---

## Testing Workflow

1. **Run the test notebook**: [test_verbalized_prompts.ipynb](test_verbalized_prompts.ipynb)
2. **Check parsing success rates** for XML vs JSON
3. **Compare confidence values** across methods
4. **Select the best method** for your use case
5. **Integrate into main pipeline**

---

## Integration Example

```python
from src2.inference_utils import (
    generate_explanations_MM_baseline_cot,
    generate_explanations_MM_topk,
    generate_explanations_MM_vcap,
    generate_explanations_MM_self_reflection
)

# Choose method based on config
method = config.get('verbalized_method', 'baseline_cot')
output_format = config.get('output_format', 'json')

if method == 'baseline_cot':
    result = generate_explanations_MM_baseline_cot(
        model, processor, sample, rank, params, config_logging, output_format
    )
elif method == 'topk':
    result = generate_explanations_MM_topk(
        model, processor, sample, rank, params, config_logging, k=3, output_format=output_format
    )
elif method == 'vcap':
    result = generate_explanations_MM_vcap(
        model, processor, sample, rank, params, config_logging, output_format
    )
elif method == 'self_reflection':
    result = generate_explanations_MM_self_reflection(
        model, processor, sample, rank, params, config_logging, output_format
    )
```

---

## Troubleshooting

### Issue: Parsing always fails
**Solution**: Model may not follow format instructions well. Try:
1. Switch from XML to JSON (or vice versa)
2. Increase `max_new_tokens` to give more space
3. Lower `temperature` for more deterministic outputs
4. Add few-shot examples in the prompt

### Issue: Confidence values always near 100% or 0%
**Solution**: Model not well-calibrated. Consider:
1. Collecting more samples for statistics
2. Comparing verbalized confidence with token probabilities
3. Temperature scaling on confidence values

### Issue: Two-stage methods taking too long
**Solution**: Computational cost is doubled. Try:
1. Reducing `no_of_responses_sampled_per_image`
2. Using single-stage methods (Baseline CoT or Top-K)
3. Caching Round 1 outputs for reuse

---

## References

- Implementation: [src2/inference_utils.py](src2/inference_utils.py)
- Test Notebook: [test_verbalized_prompts.ipynb](test_verbalized_prompts.ipynb)
- Original paper prompts: See research paper on Visual Confidence-Aware Prompting

---

## Summary

You now have **4 verbalized prompting methods** × **2 output formats** = **8 different configurations** to test!

**Quick Start:**
1. Open [test_verbalized_prompts.ipynb](test_verbalized_prompts.ipynb)
2. Update image path and question
3. Run all cells
4. Check summary table to see which format works best
5. Use the best-performing method in your pipeline

Good luck! 🚀
