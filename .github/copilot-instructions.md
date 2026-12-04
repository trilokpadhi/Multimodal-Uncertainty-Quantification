# Copilot Instructions

## Summary
This project implements the research pipeline for the paper *"Calibrating Uncertainty
Quantification of Multi-Modal LLMs using Grounding"* (Padhi et al., 2025). It proposes
a novel approach that calibrates self-consistency-based UQ confidence by cross-modal
grounding — associating textual LLM responses with visual evidence in the input image
— then applying temperature scaling to the grounding model's confidence. Evaluated on
VQAv2 (general VQA) and Slake (medical VQA) using LLaVA and LLaVA-Med.

## Terminology
- **UQ (Uncertainty Quantification)** - Estimating how confident a model is in its
  predictions; goal is to align confidence with actual accuracy.
- **ECE (Expected Calibration Error)** - Primary evaluation metric; measures the
  weighted average gap between predicted confidence and true accuracy across bins.
- **Reliability Diagram** - Plot of model confidence vs. expected accuracy; a
  perfectly calibrated model follows the diagonal.
- **Self-Consistency** - UQ strategy: generate N responses for the same input at high
  temperature, then measure agreement among responses as a proxy for confidence.
- **Grounding** - Linking a textual response back to visual evidence in the image
  (bounding boxes, segmentation masks, or CLIP similarity scores).
- **Temperature Scaling** - Post-processing calibration: divide logits/scores by a
  scalar T learned on a validation set to align confidence with accuracy.
- **LexSim (Lexical Similarity)** - Self-consistency baseline using RougeL similarity
  averaged over all response pairs.
- **PredEnt (Predictive Entropy)** - Baseline using entropy over per-token log-probs.
- **NumSets** - Baseline counting the number of distinct semantic clusters in the N
  responses.
- **SemEnt (Semantic Entropy)** - Baseline using entropy over semantically equivalent
  response clusters.
- **Verbalized Confidence** - Method where the LLM explicitly outputs a numeric
  confidence score alongside its answer.
- **MC Dropout (Monte Carlo Dropout)** - Bayesian inference technique: keep dropout
  active at inference time and run multiple forward passes to estimate epistemic
  uncertainty in the grounding model.
- **VCap (Visual Captioning)** - Prompting strategy that asks the model to caption the
  image before answering, used as an alternative response-generation mode.
- **CoT (Chain-of-Thought)** - Prompting strategy that asks the model to reason
  step-by-step before giving a final answer.
- **LLaVA / LLaVA-Med** - Multi-modal LLMs used as the primary inference models for
  general VQA and medical VQA respectively.
- **BiomedParse** - Medical image grounding model (detection + segmentation) used as
  a grounding model for Slake.
- **GroundingDINO + SAM** - Zero-shot object detector paired with the Segment
  Anything Model; used as the general-domain grounding model for VQAv2.
- **BiomedCLIP / CLIP** - Vision-language embedding models used as lightweight
  grounding models via image-text similarity scores.
- **VQAv2** - General Visual Question Answering benchmark dataset.
- **Slake** - Medical VQA dataset with radiology images.

## Architecture
The pipeline has three sequential stages. Outputs of each stage are persisted as `.pkl`
or `.csv` files so stages can be run independently (and distributed across GPUs).

Why this design: generating responses is the most expensive step (large LLMs), grounding
can be parallelised separately over saved outputs, and calibration/plotting is lightweight
and iterative. This separation also lets us swap grounding models without re-running
the LLM.

### Stage 1 — Response / Explanation Generation
A multi-modal LLM generates N responses for each question-image pair under diverse
settings (high temperature). Self-consistency baselines (LexSim, PredEnt, NumSets,
SemEnt) are computed from these responses. Also supports verbalized confidence and
CoT / VCap prompting strategies.

Key files:
- `src2/main.py` - Distributed entry point: response generation + grounding in one pass
- `src2/main_llava.py` - LLaVA-specific inference
- `src2/inference_llava.py` - Low-level LLaVA inference helpers
- `src2/inference_utils.py` - `generate_explanations_MM()` — core multi-response
  generation logic shared across models
- `run_all_verbalized_methods.py` / `run_all_verbalized_methods_distributed.py` -
  Verbalized confidence prompting pipeline
- `src2/main_gemini.py` - Gemini inference variant
- `configs/llava_vqa_random.yaml`, `configs/llava_slake.yaml`, etc. - Per-experiment
  configs (model paths, sampling params, output dirs)

### Stage 2 — Grounding Generation
For each saved response, a grounding model is run on the image to produce a confidence
score reflecting whether the response is visually evidenced. Multiple grounding backends
are supported. Bayesian MC Dropout can be applied to the GroundingDINO detector to
quantify grounding uncertainty.

Key files:
- `src2/main_grounding.py` - Distributed grounding over saved `.pkl` response files
  (GroundingDINO + SAM)
- `src2/main_grounding_bayesian_mc_dropout.py` - MC Dropout variant of grounding
- `src2/main_grounding_clip.py` - CLIP / BiomedCLIP similarity-based grounding
- `src2/main_grounding_gdsam.py` - GroundedSAM grounding
- `src2/main_grounding_llama32.py` - Llama 3.2V as a grounding judge
- `src2/main_grounding_qwen_VL.py` / `src2/main_grounding_qwen_bayesian.py` -
  QwenVL grounding (standard and Bayesian)
- `src2/inference_utils.py` - `generate_grounded_segmentation()`,
  `generate_grounded_segmentation_mc_dropout()`
- `configs/grounding_vcap_vqa.yaml`, `configs/bayesian_grounding_vqa.yaml`, etc.

### Stage 3 — Calibration and Plotting
Temperature scaling is fit on a validation split to calibrate the grounding model's
raw confidence. Final calibrated confidence = baseline confidence × temperature-scaled
grounding confidence. ECE is computed and reliability diagrams are generated for all
method combinations.

Key files:
- `src2/main_reliability_diagram_final_metric_march12.py` - Main calibration script:
  fits temperature, computes ECE, plots reliability diagrams
- `src2/compute_all_calibrated_confidences.py` - Combines all baseline × grounding
  confidence pairs into a single CSV
- `src2/generate_metrics.py` - Self-consistency metric computation and initial plots
- `src2/generate_metrics_vqa_bayesian.py` - Bayesian variant of metrics
- `compare_uncertainty_methods.py` - Cross-method ECE comparison
- `evaluate_verbalized_calibration.py` - Evaluation for verbalized confidence methods
- `src2/evaluate_verbalized_with_grounding.py` - Verbalized + grounding joint eval
- `src2/process_bayesian_mc_dropout.py` - Post-processing for MC Dropout results
- `docs/` - Detailed guides per method/component

## Development Environment

### Package Management
- Create environment: `conda env create -f environment_bayes_mm_uq.yml`
- Activate: `conda activate bayes_mm_uq`
- Add packages: `pip install package` (preferred; update `environment_bayes_mm_uq.yml`)
- LLaVA-Med requires its own env (`conda activate llava-med`) — see `readme.md` for
  setup steps and `fix_llava_med.sh` for the bitsandbytes fix

### Shell Scripts
- Scripts must be run with the correct conda environment **already active** in the
  caller's shell. Never source `conda.sh` or call `conda activate` inside a script
  that takes positional arguments — bash's `$@` leaks into conda's shell function
  and causes `ArgumentError`.
- Add a guard at the top of every shell script to fail fast if the wrong env is active:
  ```bash
  if [[ "$(basename "${CONDA_PREFIX:-}")" != "bayes_mm_uq" ]]; then
    echo "ERROR: activate the bayes_mm_uq conda environment first." >&2
    exit 1
  fi
  ```
- Never hardcode absolute Python interpreter paths (e.g. `/data/.../bin/python`) —
  use plain `python` after the env is active.

### Code Quality Tools
- **Formatting**: `black .`
- **Linting**: `ruff check . --fix`
- **Type checking**: `mypy src2/` (where applicable)
- **Testing**: `pytest` (unit tests for utility functions)

### Line Length and Formatting
- Maximum 88 characters per line (or adjust to your preference)
- Use parentheses for long strings:
  ```python
  message = (
      "This is a very long string that needs "
      "to be split across multiple lines"
  )
  ```
- Multi-line function calls with proper indentation
- Split long imports across multiple lines

## Task Planning and Problem-Solving

### Before Starting Any Task
Always complete these steps in order:

1. **Check for existing solutions**: Search `docs/error.md` for similar issues already
   solved
2. **State assumptions explicitly**: Before implementing, surface what you're assuming.
   If uncertain, ask rather than guessing.
3. **Surface tradeoffs**: If multiple valid interpretations or approaches exist, present
   them — don't pick silently.
4. **Provide a full plan** of your changes before writing any code
5. **List behaviors that will change** and components affected
6. **List test cases to add** or existing tests to update
7. **Search for reusable code**: Before adding any code, always check if you can reuse
   or reconfigure existing code

If something is unclear, stop. Name what's confusing. Ask before proceeding.

### Goal-Driven Execution
Transform vague tasks into verifiable goals before starting:

- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work")
require constant clarification.

### DRY Principle (Critical)
Always follow the DRY (Don't Repeat Yourself) principle:

- **Before creating any new function**: Search the entire codebase for similar
  functionality
- **Before duplicating logic**: Extract common code into a reusable helper function
  with clear parameters
- **Prefer parameterization**: Add optional parameters to existing functions rather
  than creating near-duplicate functions
- **If you copy-paste code**: Stop immediately, refactor into a shared function first,
  then use it in both places

### Code Reusability Workflow
1. **Search first**: Use grep/semantic search to find functions with similar names or
   purposes
2. **Evaluate extension**: Can the existing function be extended with a parameter
   instead of creating a new one?
3. **Extract common logic**: If >3 lines are duplicated, extract into a helper function

### Build Iteratively
- Start with minimal functionality and verify it works before adding complexity
- Test frequently with realistic inputs and validate outputs
- Create testing environments for components that are difficult to validate directly
- Push implementation details to the edges; keep core logic clean

## Coding Guidelines

### Simplicity and Readability (Philosophy)
- **Less Code = Less Debt**: Minimize code footprint
- **Simplicity over complexity**: When choosing between simple and complex solutions,
  always choose the simple one
- **Nothing speculative**: No features beyond what was asked. No abstractions for
  single-use code. No "flexibility" or "configurability" that wasn't requested.
- **Self-check**: Ask yourself — "Would a senior engineer say this is overcomplicated?"
  If yes, simplify. If you write 200 lines and it could be 50, rewrite it.
- **Early returns**: Use to avoid nested conditions
- Always prefer clear, straightforward code over clever or complex solutions
- Avoid nested conditionals deeper than 2 levels — extract into named helper functions
  instead
- Keep functions under 50 lines — if longer, split into smaller functions with
  descriptive names
- Keep functions focused and small — each should do one thing well

### Surgical Changes
**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting
- Don't refactor things that aren't broken
- Match existing style, even if you'd do it differently
- If you notice unrelated dead code, mention it — don't delete it

When your changes create orphans:
- Remove imports/variables/functions that **your** changes made unused
- Don't remove pre-existing dead code unless explicitly asked

The test: every changed line should trace directly to the user's request.

### Naming Conventions
- **Functions/variables**: `snake_case`
- **Classes**: `PascalCase`
- **Constants**: `UPPER_SNAKE_CASE`
- **Handlers**: Prefix with `handle_` (e.g., `handle_user_input`)
- Always use descriptive names — prefer `user_input_validator` over `uiv` or
  `validator`

### DRY and Code Reuse (Mandatory)
- Always follow the DRY principle — never duplicate code
- Before writing any new function, search for similar functions in the codebase
- Before duplicating logic across files, extract common code into appropriate shared
  module
- Always extract repeated code blocks (>3 lines) into reusable functions
- **Constants over functions**: Use constants where possible to reduce overhead
- Please use simple human readable code instead of clever code — if a simple solution
  works, prefer it over a complex one, even if it means writing more lines. The goal
  is to minimize cognitive load for future readers, not to minimize line count.

### Type Annotations and Documentation (Required)
- **Type hints required** for all function signatures
- Use explicit None checks for Optional types
- Add type narrowing for strings when needed
- Always include docstrings for classes and non-trivial functions:
  ```python
  def function_name(param: Type) -> ReturnType:
      """Brief description.

      Args:
          param: Description of parameter

      Returns:
          Description of return value
      """
  ```
- Public APIs must have docstrings
- Avoid redundant comments that just restate the code — only comment non-obvious logic
- Mark issues in existing code with `TODO:` prefix

### Code Style
- Use **f-strings** for formatting (not % or .format())
- Prefer **functional, immutable approaches** when not verbose
- Follow **existing patterns** in the codebase exactly
- **Minimal changes**: Only modify code related to the task at hand
- **Function ordering**: Define composing functions before their components

### File and Folder Structure
- **Source code**: Always place implementation code in appropriate directories
  (e.g., `src/`)
- **Test and scratch code**: Always place test files and experimental code in
  designated test directories — keep the root directory clean
- **Analysis and summary scripts**: Extract result analysis, statistics, and reporting
  code into standalone Python scripts (e.g., `summarize_*.py`). Never embed multi-line
  Python inside shell heredocs — call the separate script instead.
- **Generated documentation**: Always create in `docs/` folder (create if doesn't
  exist)
  - Naming format: `docs/{feature}.md` (e.g., `docs/api-design.md`)
  - Update `README.md` with brief usage examples; place detailed explanations in
    `docs/`
- **Configuration**: Always use config files for configurable parameters — never
  hardcode values that might change
- **File organization**: Balance with simplicity — use an appropriate number of files
  for the project scale

### Testing Requirements
- **New features require tests**
- **Bug fixes require regression tests**
- Test edge cases and error conditions
- Test thoroughly before claiming completion
<!-- Add your testing framework: pytest, unittest, etc. -->

## Documentation Standards

### Error Tracking
Always document errors in `docs/error.md` (create if doesn't exist) with this exact
structure:
```markdown
### [Error Category: Specific Error Name]
**Date Encountered**: YYYY-MM-DD

**What failed**:
- Exact error message or observable symptom
- Context: when it happens

**Why it failed**:
- Root cause analysis
- Related configuration or assumptions that broke

**How we fixed it**:
- Code changes with file references
- Configuration adjustments
- Testing steps to verify fix

**Prevention**:
- How to avoid this in future
```

### Feature Documentation
- **README.md**: Brief usage examples and high-level overview
- **docs/{feature}.md**: Detailed explanations, architecture decisions, examples
- **Inline comments**: Only for non-obvious logic

### Configuration Management
- Always use config files for parameters — never hardcode these values
- Place shared constants in a dedicated constants module or config, not scattered
  across files

## Error Handling and Resolution

### Before Fixing Any Issue
1. **Check error.md**: Search `docs/error.md` for the error message or similar
   symptoms
2. **Verify not already fixed**: Ensure the issue hasn't been addressed in recent
   commits
3. **Document if novel**: If this is a new error, prepare to document it in
   `docs/error.md`

### Common Type Errors
- Add explicit None checks for Optional types
- Use type narrowing for strings
- Verify function signatures match
- Get full line context when debugging
- Match existing patterns in codebase

## Git Workflow

### Branch Strategy
- **Never commit directly to `main`** — always use feature branches
- Branch naming: `fix/auth-timeout`, `feat/api-pagination`, `chore/ruff-fixes`
- Keep one logical change per branch for easier review and rollback

### Commit Practices
- Make **atomic commits** (one logical change per commit)
- Use conventional commit style: `type(scope): short description`
  - Examples: `feat(eval): add new metric`, `fix(cli): handle missing API key`
- Link issues in commits/PRs: `Fixes #123` for auto-linking
- Check `git status` before commits

### Pull Request Workflow
1. Create or reference an issue first
2. `git checkout -b feat/issue-123-description`
3. Commit in small, logical increments
4. Open **draft PR early** for visibility
5. Convert to ready when functionally complete and tests pass
6. Create detailed PR message:
   - Focus on high-level problem and solution
   - Explain "why", not just "what"
   - Don't go into code specifics unless it adds clarity
7. Merge after reviews and checks pass

## Automatic Verification

After adding or changing code, always verify by running:
1. `black .` - Format code
2. `ruff check . --fix` - Fix linting issues
3. `mypy src2/` - Type check (where applicable)
4. `pytest` - Run any available unit tests

Complete the task only after all checks pass. If any check fails, fix the issue before
claiming completion.

## General Principles

When working on this codebase, always follow these principles:

1. **Think before coding**: State assumptions, surface tradeoffs, and ask when
   uncertain — before writing a single line
2. **Plan before coding**: Provide a full plan, list behavior changes, and test cases
   before writing any code
3. **Define verifiable goals**: Transform tasks into checkable success criteria, not
   vague intentions
4. **DRY principle**: Before adding any function, search for existing functions that
   can be reused or extended
5. **Simplicity over complexity**: Choose simple solutions over complex ones; nothing
   speculative
6. **Surgical changes**: Touch only what the task requires; don't improve adjacent code
7. **Build iteratively**: Start minimal, verify, then extend
8. **Test thoroughly**: Edge cases, errors, and realistic inputs
9. **Document rigorously**: Every significant change should be documented
10. **Follow existing patterns**: Match the codebase style exactly
11. **Verify before completion**: Run all automatic verification steps

## Model-Specific Instructions

- Always focus on simplicity and precision, not comprehensiveness
- When debugging, change **one thing at a time** — avoid rewriting entire functions
- When writing tests, focus on the happy path and only the most critical edge cases
- Before adding a new helper function, always verify a similar function doesn't already
  exist
- Avoid over-engineering — if a simple solution works, prefer it over a complex one