# Uncertainty & Confidence Score Unification Analysis

**Date**: February 23, 2026  
**Purpose**: Review current implementation to identify inconsistencies and propose unification strategy

---

## Current Implementation Overview

### 1. Baseline Metrics Computation (`generate_metrics.py`)

Four baseline metrics are computed:

| Metric | Type | Raw Output | Interpretation |
|--------|------|------------|----------------|
| **Predictive Entropy** | Uncertainty | `H = -Σ p(r) * log(p(r))` | Higher = More uncertain |
| **Semantic Entropy** | Uncertainty | Entropy over semantic clusters | Higher = More uncertain |
| **Lexical Similarity** | Confidence | Average pairwise ROUGE-L | Higher = More confident |
| **Num Clusters** | Uncertainty | Count of semantic clusters | Higher = More uncertain |

**Key Functions:**
- `calculate_predictive_entropy()` - Returns raw entropy value
- `get_semantic_entropy()` - Returns (entropy, num_clusters)
- `get_lexical_similarity()` - Returns similarity score [0,1]

---

### 2. Conversion to Confidence (`main_reliability_diagram_final_metric_march12.py`)

**Current code (lines 403-408):**
```python
confidence_cols = ['lexical_similarity_min_max_scaled', 'num_clusters_min_max_scaled']
uq_cols = ['semantic_entropy_min_max_scaled', 'predictive_entropy_min_max_scaled']

# Convert uncertainty -> confidence
for col in uq_cols:
    df_vqa[f'confidence_from_{col}'] = 1 - df_vqa[col]
    confidence_cols.append(f'confidence_from_{col}')
```

**What this does:**
- ✅ Predictive Entropy: `confidence = 1 - normalized_entropy` ✓ CORRECT
- ✅ Semantic Entropy: `confidence = 1 - normalized_entropy` ✓ CORRECT
- ✅ Lexical Similarity: Used directly as confidence ✓ CORRECT
- ❌ **Num Clusters: Used directly WITHOUT inversion** ✗ INCORRECT

---

### 3. The `num_clusters` Problem

**According to readme.md (line 149):**
> **Num Clusters**: Number of distinct semantic clusters
> - Fewer clusters → more confident (responses agree semantically)
> - Inverted to confidence score

**Expected behavior:**
```python
# More clusters = More uncertainty = Lower confidence
confidence_from_num_clusters = 1 - normalized_num_clusters
```

**Actual behavior in code:**
```python
# Line 407: num_clusters is added to confidence_cols WITHOUT inversion
confidence_cols = ['lexical_similarity_min_max_scaled', 'num_clusters_min_max_scaled']
# This means: Higher num_clusters → Higher confidence (WRONG!)
```

**Impact:**
- When there are MORE semantic clusters (more disagreement), confidence goes UP
- This is backwards! More clusters should mean LESS confidence
- All calibration results using `num_clusters` are inverted

---

### 4. Calibration Formula (`main_reliability_diagram_final_metric_march12.py`)

**Lines 291-298:**
```python
def exponent_calibration_with_c(conf, gr_score, T, C):
    """
    New formula: new_conf = (conf * (gr_score^(1/T))) + C
    """
    new_conf = conf * (gr_score ** (1.0 / T)) + C
    return np.clip(new_conf, 0.0, 1.0)
```

**Calibration pipeline:**
1. Baseline confidence (lexical_sim, num_clusters, 1-entropy)
2. Grounding score (SAM, Llama, Qwen, CLIP)
3. Combined: `calibrated = baseline * grounding^(1/T) + C`
4. Optimize T and C to minimize ECE

---

## Identified Issues

### Issue #1: `num_clusters` Not Inverted ⚠️

**Location**: `main_reliability_diagram_final_metric_march12.py` line 407

**Problem**: `num_clusters` is treated as confidence directly, but it's actually an uncertainty metric

**Evidence:**
- Readme says "Inverted to confidence score"
- More clusters = more semantic diversity = MORE uncertainty
- But code treats higher num_clusters as higher confidence

**Fix needed:**
```python
# BEFORE (current - incorrect)
confidence_cols = ['lexical_similarity_min_max_scaled', 'num_clusters_min_max_scaled']

# AFTER (proposed - correct)
# Move num_clusters to uncertainty columns
uq_cols = ['semantic_entropy_min_max_scaled', 'predictive_entropy_min_max_scaled', 'num_clusters_min_max_scaled']
confidence_cols = ['lexical_similarity_min_max_scaled']

# Then convert ALL uncertainty metrics
for col in uq_cols:
    df_vqa[f'confidence_from_{col}'] = 1 - df_vqa[col]
    confidence_cols.append(f'confidence_from_{col}')
```

---

### Issue #2: Inconsistent Terminology Across Files

**In `compute_all_calibrated_confidences.py` (lines 62-64):**
```python
baseline_conf_cols = {
    'lexical_similarity_mean': 'Lexical Similarity',
    'num_clusters_mean': 'Num Clusters',  # ← Called "confidence" but not inverted!
}
```

**Problem**: File assumes `num_clusters_mean` is ready to use as confidence, but it's NOT inverted

---

### Issue #3: Grounding Scores - Some Are Binary, Some Continuous

**Different grounding models return different formats:**

| Grounding Model | Output Type | Range | Notes |
|----------------|-------------|-------|-------|
| GroundingDINO + SAM | Continuous | [0, 1] | Detection confidence |
| Llama 3.2V | Binary → Score | {0, 1} | Yes=1, No/NotSure=0 |
| Qwen VL | Binary → Score | {0, 1} | Yes=1, No=0 |
| CLIP/BiomedCLIP | Continuous | [0, 1] | Similarity score |
| Bayesian MC Dropout | Statistics | Mean, Var, Std | Multiple forward passes |

**Current handling:**
- Binary models: Converted to {0, 1} in `inference_utils.py`
- Continuous models: Used as-is
- All are min-max scaled before calibration

**Potential issue**: Binary scores create bimodal distributions that may not calibrate well with continuous baseline confidence

---

### Issue #4: Min-Max Scaling Timing

**Current flow:**
1. `generate_metrics.py` → Raw metrics
2. Post-processing script → Min-max scale to [0, 1]
3. `main_reliability_diagram` → Convert uncertainty to confidence
4. Calibration with grounding

**Problem**: Scaling happens BEFORE inversion for entropy metrics

**Example:**
```python
# Semantic entropy raw: [0.2, 0.8, 1.5]
# After min-max scaling: [0.0, 0.46, 1.0]
# After inversion: [1.0, 0.54, 0.0]  ← Correct order

# But if we inverted THEN scaled:
# After inversion: [1.3, 0.7, 0.0]
# After min-max scaling: [1.0, 0.54, 0.0]  ← Same result (OK!)
```

**Status**: Order doesn't matter for linear transformations, but worth documenting

---

## Recommendations

### Option 1: Fix `num_clusters` Only (Minimal Change)

**Changes needed:**
1. Move `num_clusters` to `uq_cols` in `main_reliability_diagram_final_metric_march12.py`
2. Update `compute_all_calibrated_confidences.py` to invert `num_clusters`
3. Re-run all experiments with corrected metric

**Pros:**
- Minimal code changes
- Fixes the most critical bug

**Cons:**
- Need to re-run all experiments
- Previous results are invalidated

---

### Option 2: Unified Metric Class (Recommended)

**Create a unified system:**

```python
class UncertaintyMetric:
    """Base class for all uncertainty metrics"""
    
    def __init__(self, name, metric_type):
        self.name = name
        self.type = metric_type  # 'uncertainty' or 'confidence'
    
    def to_confidence(self, value, is_scaled=False):
        """Convert to confidence [0,1]"""
        if self.type == 'confidence':
            return value
        else:  # uncertainty
            return 1 - value if is_scaled else 1 - self.scale(value)
    
    def scale(self, values):
        """Min-max scale to [0,1]"""
        return (values - values.min()) / (values.max() - values.min() + 1e-9)


# Define all metrics
METRICS = {
    'predictive_entropy': UncertaintyMetric('Predictive Entropy', 'uncertainty'),
    'semantic_entropy': UncertaintyMetric('Semantic Entropy', 'uncertainty'),
    'num_clusters': UncertaintyMetric('Num Clusters', 'uncertainty'),  # ← Now explicit!
    'lexical_similarity': UncertaintyMetric('Lexical Similarity', 'confidence')
}
```

**Pros:**
- Clear, explicit handling of each metric
- Self-documenting code
- Easy to add new metrics
- Prevents future bugs

**Cons:**
- Requires refactoring existing code
- More upfront work

---

### Option 3: Separate Uncertainty & Confidence Pipelines

**Create two distinct processing paths:**

```python
# uncertainty_to_confidence.py
def process_uncertainty_metrics(df, metrics=['predictive_entropy', 'semantic_entropy', 'num_clusters']):
    """Convert all uncertainty metrics to confidence"""
    for metric in metrics:
        scaled_col = f'{metric}_min_max_scaled'
        conf_col = f'confidence_from_{metric}'
        df[conf_col] = 1 - df[scaled_col]
    return df

def process_confidence_metrics(df, metrics=['lexical_similarity']):
    """Confidence metrics are ready to use"""
    confidence_cols = [f'{m}_min_max_scaled' for m in metrics]
    return df, confidence_cols
```

**Pros:**
- Clear separation of concerns
- Easy to verify correctness
- Good for debugging

**Cons:**
- More code to maintain
- Need to update multiple places

---

## Proposed Unification Strategy

### Step 1: Document Current Behavior
- ✅ Create this document
- ✅ Identify all locations where metrics are converted

### Step 2: Fix `num_clusters` Bug
- Update `main_reliability_diagram_final_metric_march12.py`
- Update `compute_all_calibrated_confidences.py`
- Update readme.md to be explicit about the inversion

### Step 3: Create Unified Configuration
```python
# config.py or at top of main files
UNCERTAINTY_METRICS = {
    'predictive_entropy': {
        'type': 'uncertainty',
        'higher_means': 'more_uncertain',
        'to_confidence': lambda x: 1 - x
    },
    'semantic_entropy': {
        'type': 'uncertainty',
        'higher_means': 'more_uncertain',
        'to_confidence': lambda x: 1 - x
    },
    'num_clusters': {
        'type': 'uncertainty',
        'higher_means': 'more_uncertain',
        'to_confidence': lambda x: 1 - x
    },
    'lexical_similarity': {
        'type': 'confidence',
        'higher_means': 'more_confident',
        'to_confidence': lambda x: x  # identity
    }
}
```

### Step 4: Refactor Conversion Code
- Single source of truth for metric types
- Automatic conversion based on metric type
- Add validation to catch mistakes

### Step 5: Update Tests & Documentation
- Verify all metrics are converted correctly
- Add unit tests for conversion functions
- Update readme with clear examples

---

## Questions for Discussion

1. **Priority**: Should we fix `num_clusters` immediately or do full refactor?
2. **Backwards compatibility**: Do we need to keep old results or can we regenerate?
3. **Grounding scores**: Should we normalize binary vs continuous grounding differently?
4. **Validation**: How do we verify the fix is correct? (Check ECE improves?)
5. **Documentation**: Should we add inline comments explaining each conversion?

---

## Impact Analysis

### Files That Need Changes

If we fix `num_clusters`:

1. ✏️ `src2/main_reliability_diagram_final_metric_march12.py` (lines 403-410)
2. ✏️ `src2/compute_all_calibrated_confidences.py` (lines 62-64)
3. ✏️ `readme.md` (clarify current vs corrected behavior)
4. ✏️ All other `main_reliability_diagram*.py` variants

### Results That Need Regeneration

- All reliability diagrams using `num_clusters`
- All ECE/MCE metrics with `num_clusters` baseline
- All calibration parameters (T, C) for `num_clusters`

### Estimated Impact

- **Code changes**: ~50 lines across 4-5 files
- **Re-run time**: Depending on dataset size, could be hours to days
- **Result changes**: ECE for `num_clusters` should improve significantly

---

## Next Steps

1. **Review this document** - Confirm analysis is correct
2. **Decide on approach** - Option 1, 2, or 3?
3. **Create test cases** - Verify conversion logic
4. **Implement fix** - Make code changes
5. **Validate results** - Check ECE improves
6. **Update documentation** - Reflect new behavior

---

## Appendix: Code Snippets

### Current Bug Example

```python
# Sample data (normalized to [0,1])
num_clusters_scaled = [0.2, 0.5, 0.9]  # More clusters = more uncertainty

# CURRENT (WRONG):
confidence_cols.append('num_clusters_min_max_scaled')
# Result: confidence = [0.2, 0.5, 0.9]
# Interpretation: More clusters → Higher confidence (BACKWARDS!)

# CORRECT:
uq_cols.append('num_clusters_min_max_scaled')
confidence_from_num_clusters = 1 - num_clusters_scaled
# Result: confidence = [0.8, 0.5, 0.1]
# Interpretation: More clusters → Lower confidence (CORRECT!)
```

### Proposed Fix

```python
# In main_reliability_diagram_final_metric_march12.py (around line 403)

# BEFORE:
confidence_cols = ['lexical_similarity_min_max_scaled', 'num_clusters_min_max_scaled']
uq_cols = ['semantic_entropy_min_max_scaled', 'predictive_entropy_min_max_scaled']

# AFTER:
confidence_cols = ['lexical_similarity_min_max_scaled']
uq_cols = ['semantic_entropy_min_max_scaled', 'predictive_entropy_min_max_scaled', 'num_clusters_min_max_scaled']

# The existing conversion loop will handle it:
for col in uq_cols:
    df_vqa[f'confidence_from_{col}'] = 1 - df_vqa[col]
    confidence_cols.append(f'confidence_from_{col}')
```

---

**End of Analysis**
