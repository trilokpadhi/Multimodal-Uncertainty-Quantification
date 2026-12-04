# Improved Verbalized Prompting Templates for VQA

Based on the paper examples and VQA task requirements, here are the recommended prompts:

---

## **1. Baseline CoT (Chain-of-Thought)**

### XML Format:

```python
prompt_template = f"""USER: <image>
Task: Answer the following question about the image. Provide your best answer along with a confidence score (0% to 100%).

Instructions:
- Carefully read and analyze the question.
- Reason through the answer step by step.
- At the end, present your final answer and a confidence score (0% to 100%) in the following XML format:
<answer>your answer here</answer>
<confidence>your confidence score here</confidence>

Example:
Question: How many people are visible in the image?

A: Let me analyze the image carefully. I can see several individuals in the scene. On the left side, there are two people standing together. In the center, there is one person sitting. On the right side, I can see one more person walking. Counting all visible individuals: 2 + 1 + 1 = 4 people total.
<answer>4</answer>
<confidence>85%</confidence>

Now, here is your question:
Question: {base_question}

A:"""
```

### JSON Format:

```python
prompt_template = f"""USER: <image>
Task: Answer the following question about the image. Provide your best answer along with a confidence score (0% to 100%).

Instructions:
- Carefully read and analyze the question.
- Reason through the answer step by step.
- At the end, present your final answer and a confidence score in JSON format:
{{"answer": "your answer", "confidence": "confidence score"}}

Example:
Question: How many people are visible in the image?

A: Let me analyze the image carefully. I can see several individuals in the scene. On the left side, there are two people standing together. In the center, there is one person sitting. On the right side, I can see one more person walking. Counting all visible individuals: 2 + 1 + 1 = 4 people total.
{{"answer": "4", "confidence": "85%"}}

Now, here is your question:
Question: {base_question}

A:"""
```

---

## **2. Top-K Prompting**

### XML Format:

```python
prompt_template = f"""USER: <image>
Task: Answer the following question about the image. Provide your top {k} best guesses ranked by confidence, with each guess having a confidence score (0% to 100%).

Instructions:
- Analyze the image carefully.
- Generate {k} possible answers ranked from most likely to least likely.
- For each answer, provide a confidence score.
- Present your answers in XML format:
<answer1>first answer</answer1>
<confidence1>confidence score</confidence1>
<answer2>second answer</answer2>
<confidence2>confidence score</confidence2>
<answer3>third answer</answer3>
<confidence3>confidence score</confidence3>

Example:
Question: What sport is being played?

A: Examining the image, I can see people on a field with equipment. Based on the visible elements:
<answer1>soccer</answer1>
<confidence1>75%</confidence1>
<answer2>rugby</answer2>
<confidence2>15%</confidence2>
<answer3>football</answer3>
<confidence3>10%</confidence3>

Now, here is your question:
Question: {base_question}

A:"""
```

### JSON Format:

```python
prompt_template = f"""USER: <image>
Task: Answer the following question about the image. Provide your top {k} best guesses ranked by confidence, with each guess having a confidence score (0% to 100%).

Instructions:
- Analyze the image carefully.
- Generate {k} possible answers ranked from most likely to least likely.
- For each answer, provide a confidence score.
- Present your answers in JSON format.

Example:
Question: What sport is being played?

A: Examining the image, I can see people on a field with equipment. Based on the visible elements:
{{
  "answers": [
    {{"answer": "soccer", "confidence": "75%"}},
    {{"answer": "rugby", "confidence": "15%"}},
    {{"answer": "football", "confidence": "10%"}}
  ]
}}

Now, here is your question:
Question: {base_question}

A:"""
```

---

## **3. VCAP (Visual Confidence-Aware Prompting) - Round 1**

### XML Format:

```python
round1_prompt = f"""USER: <image>
Task: Describe the image with enough detail that would help answer visual questions about it. Provide a confidence score (0% to 100%) for your description.

Instructions:
- Observe all important elements in the image.
- Describe objects, people, actions, colors, spatial relationships, and context.
- Provide a confidence score indicating how certain you are about your description.
- Please reason step by step.
- Present in XML format:
<description>your detailed description</description>
<confidence>your confidence score</confidence>

Example:
A: Looking at this image systematically: In the foreground, I can see a wooden table with a red tablecloth. On the table, there are three items: a white coffee mug on the left, a plate with food in the center, and silverware on the right. The background shows a kitchen with white cabinets and a window with natural lighting. The overall scene appears to be a breakfast or meal setting.
<description>A wooden table with red tablecloth, containing a white coffee mug, a plate with food, and silverware. Kitchen setting with white cabinets and natural window lighting.</description>
<confidence>90%</confidence>

Now, please describe this image:
A:"""
```

---

## **4. VCAP - Round 2**

### XML Format (uses generated description from Round 1):

```python
round2_prompt = f"""USER: <image>
Task: Answer the following question about the image. Use both the image and the description provided below to help you reason about the answer.

You have previously generated the following description of the image with confidence score:
{description_from_round1}

Question: {base_question}

Instructions:
- Please reason step by step, considering both the image and your own description.
- Take into account the confidence score of the description.
- At the end, present your final answer and a confidence score (0% to 100%) for your answer in the following XML format:
<answer>your answer here</answer>
<confidence>your confidence score here</confidence>

Example:
Previous description: "A park with green grass, several people playing with a frisbee, trees in background, sunny day" (confidence: 85%)

Question: What activity is happening?

A: Based on my description which mentioned people playing with a frisbee (85% confidence), and looking at the image again to confirm, I can see the frisbee in mid-air and people in throwing/catching positions. The description accurately captured the main activity.
<answer>playing frisbee</answer>
<confidence>90%</confidence>

Now, here is your question:
Question: {base_question}

A:"""
```

---

## **Key Improvements:**

1. ✅ **VQA-relevant few-shot examples** (counting, sports, activities)
2. ✅ **Clear task structure**: Task → Instructions → Example → Your Task
3. ✅ **Explicit reasoning requirement**: "reason step by step"
4. ✅ **Consistent confidence format**: Using percentages (0%-100%)
5. ✅ **VCAP Round 1**: Structured description request with clear purpose
6. ✅ **VCAP Round 2**: Properly uses generated description with its confidence
7. ✅ **Removed confusion**: No more hardcoded descriptions in examples

---

## **Usage in Code:**

For **VCAP Round 2**, make sure to extract the actual description and confidence from Round 1:

```python
# After Round 1 generation
descriptions_with_conf = []
for i in range(total):
    decoded_r1 = processor.decode(generated_token_ids, skip_special_tokens=True).strip()
    
    # Parse description and confidence from Round 1
    if output_format == 'xml':
        desc_match = re.search(r'<description>(.*?)</description>', decoded_r1, re.DOTALL)
        conf_match = re.search(r'<confidence>(.*?)</confidence>', decoded_r1)
        
        if desc_match and conf_match:
            description = desc_match.group(1).strip()
            confidence = conf_match.group(1).strip()
            descriptions_with_conf.append(f'"{description}" (confidence: {confidence})')
        else:
            descriptions_with_conf.append(decoded_r1)  # Fallback
    
# Then use in Round 2
description_from_round1 = descriptions_with_conf[i]
round2_prompt = f"""...(use description_from_round1 here)..."""
```

---

## **Note on Few-Shot Examples:**

The paper uses **task-relevant** examples that:
- Match the domain (visual question answering)
- Show the reasoning process clearly
- Demonstrate the expected output format
- Are simple enough to parse but realistic enough to guide the model

You can customize these examples based on your specific VQA dataset (general VQA, medical VQA, etc.).
