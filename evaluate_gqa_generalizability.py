#!/usr/bin/env python3
"""
Generalizability experiment: Apply VQA-fitted T/C parameters to GQA.

T and C were fitted by minimising ECE on the VQA validation split. Here we
apply them directly to GQA without any re-fitting to test cross-dataset
calibration transfer.

Usage (from project root, with llava_test env active):
    python evaluate_gqa_generalizability.py
"""

import itertools
import math
import os
import pickle

import numpy as np
import pandas as pd
import torch
from rouge_score import rouge_scorer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE = "/staging/users/tpadhi1/Multimodal-Uncertainty-Quantification"

EXP_DIR   = f"{BASE}/runs_gqa/llava_gqa_hf_100/explanations"
GR_GDSAM  = f"{BASE}/runs_gqa/llava_gqa_hf_100/grounding_with_gdsam"
GR_QWEN   = f"{BASE}/runs_gqa/llava_gqa_hf_100/grounding_with_qwen_vl_25_7b"
GR_LLAMA  = f"{BASE}/runs_gqa/llava_gqa_hf_100/grounding_with_llama32_11b"
GR_CLIP   = f"{BASE}/runs_gqa/llava_gqa_hf_100/grounding_with_clip"

CV_RESULTS  = f"{BASE}/my_outputs/colm_results_final/vqa_random/VQA_cv_results.pkl"
OUT_DIR     = f"{BASE}/runs_gqa/llava_gqa_hf_100/eval_results"
METRICS_CSV = f"{OUT_DIR}/gqa_metrics.csv"

DEBERTA    = "microsoft/deberta-base-mnli"
N_RESPONSE = 20

# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def min_max_scale(arr: np.ndarray) -> np.ndarray:
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1e-9:
        return np.ones_like(arr, dtype=float)
    return (arr - mn) / (mx - mn)


def compute_ece(confidences: np.ndarray, accuracies: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences >= bins[i]) & (confidences < bins[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / len(confidences)) * abs(
                accuracies[mask].mean() - confidences[mask].mean()
            )
    return float(ece)


def compute_brier_score(confidences: np.ndarray, accuracies: np.ndarray) -> float:
    """Mean squared error between confidence and correctness."""
    return float(np.mean((confidences - accuracies) ** 2))


def compute_smooth_ece(
    confidences: np.ndarray, accuracies: np.ndarray, bandwidth: float = 0.1, n_eval: int = 100
) -> float:
    """Gaussian-kernel ECE: avoids hard bin-boundary artifacts."""
    eval_pts = np.linspace(0.0, 1.0, n_eval)
    weighted_gap = 0.0
    total_weight = 0.0
    for e in eval_pts:
        weights = np.exp(-0.5 * ((confidences - e) / bandwidth) ** 2)
        w_sum = weights.sum()
        if w_sum > 1e-9:
            acc_hat = (weights * accuracies).sum() / w_sum
            weighted_gap += w_sum * abs(acc_hat - e)
            total_weight += w_sum
    return float(weighted_gap / total_weight) if total_weight > 1e-9 else 0.0


def exponent_calibration_with_c(
    conf: np.ndarray, gr_score: np.ndarray, T: float, C: float
) -> np.ndarray:
    """new_conf = conf * (gr_score ^ (1/T)) + C, clipped to [0,1]."""
    return np.clip(conf * (gr_score ** (1.0 / T)) + C, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Self-consistency metrics
# ---------------------------------------------------------------------------

def _lexical_similarity(responses: list, rouge_obj) -> float:
    if len(responses) < 2:
        return 1.0
    scores = [
        rouge_obj.score(r1, r2)["rougeL"].fmeasure
        for r1, r2 in itertools.combinations(responses, 2)
    ]
    return float(np.mean(scores)) if scores else 0.0


def _predictive_entropy(log_probs: list) -> float:
    arr = np.array(log_probs, dtype=float)
    probs = np.exp(arr)
    probs /= probs.sum() + 1e-9
    return float(-np.sum(probs * np.log(probs + 1e-9)))


def _run_nli_batched(tokenizer, model, device: str, premises: list, hyps: list, chunk: int = 32) -> list:
    preds = []
    for start in range(0, len(premises), chunk):
        enc = tokenizer(
            premises[start : start + chunk],
            hyps[start : start + chunk],
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=256,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
        preds.extend(torch.argmax(logits, dim=1).tolist())
    return preds


def _semantic_entropy_and_clusters(
    question: str,
    resp_to_logp: dict,
    tokenizer,
    model,
    device: str,
) -> tuple:
    """Return (semantic_entropy, num_clusters) using DeBERTa mutual-entailment."""
    exps = list(resp_to_logp.keys())
    logps = np.array(list(resp_to_logp.values()), dtype=float)
    pvals = np.exp(logps)
    pvals /= pvals.sum() + 1e-9
    n = len(exps)

    if n < 2:
        return 0.0, n

    pairs = list(itertools.combinations(range(n), 2))

    fwd_prem = [f"{question} {exps[i]}" for i, _ in pairs]
    fwd_hyp  = [f"{question} {exps[j]}" for _, j in pairs]
    bwd_prem = [f"{question} {exps[j]}" for _, j in pairs]
    bwd_hyp  = [f"{question} {exps[i]}" for i, _ in pairs]

    fwd_preds = _run_nli_batched(tokenizer, model, device, fwd_prem, fwd_hyp)
    bwd_preds = _run_nli_batched(tokenizer, model, device, bwd_prem, bwd_hyp)

    mutual = [[False] * n for _ in range(n)]
    for idx, (i, j) in enumerate(pairs):
        if fwd_preds[idx] == 2 and bwd_preds[idx] == 2:  # label 2 = entailment
            mutual[i][j] = True
            mutual[j][i] = True

    visited = [False] * n
    clusters = []
    for i in range(n):
        if visited[i]:
            continue
        stack, cluster = [i], []
        visited[i] = True
        while stack:
            node = stack.pop()
            cluster.append(node)
            for nb in range(n):
                if mutual[node][nb] and not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        clusters.append(cluster)

    cluster_probs = np.array([pvals[c].mean() for c in clusters])
    cluster_probs /= cluster_probs.sum() + 1e-9
    sem_ent = -float(np.sum(cluster_probs * np.log(cluster_probs + 1e-9)))
    return sem_ent, len(clusters)


def _accuracy_nli(question: str, responses: list, gt_answer: str, tokenizer, model, device: str) -> float:
    """Fraction of responses that entail the GT answer (DeBERTa NLI, same as VQA pipeline)."""
    premises = [f"{question} {r}" for r in responses]
    hyps     = [f"{question} {gt_answer}"] * len(responses)
    preds    = _run_nli_batched(tokenizer, model, device, premises, hyps)
    correct  = sum(1 for p in preds if p == 2)
    return correct / len(responses) if responses else 0.0


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

def _qid_from_filename(fname: str) -> str:
    """Extract question-id string from grounding pkl filename.

    Works for both 'grounding_12345.pkl' and 'clipscore_12345.pkl'.
    """
    stem = fname.replace(".pkl", "")
    return stem.split("_")[-1]


def load_grounding_mean_scores(gr_dir: str, score_key: str, is_binary: bool) -> dict:
    """Return {qid_str: mean_score} for all grounding pkl files in gr_dir."""
    result = {}
    for fname in os.listdir(gr_dir):
        if not fname.endswith(".pkl"):
            continue
        qid = _qid_from_filename(fname)
        data = pickle.load(open(os.path.join(gr_dir, fname), "rb"))
        scores = []
        for k in range(N_RESPONSE):
            resp = data.get(f"response_{k}", {})
            val  = resp.get(score_key, "")
            if is_binary:
                scores.append(1.0 if isinstance(val, str) and "yes" in val.lower() else 0.0)
            else:
                scores.append(float(val) if isinstance(val, (int, float)) else 0.0)
        result[qid] = float(np.mean(scores)) if scores else 0.0
    return result


def compute_gqa_metrics(exp_dir: str, tokenizer, model, device: str) -> pd.DataFrame:
    """Process all GQA explanation pkl files → per-question self-consistency metrics + accuracy."""
    rouge_obj = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    records = []
    pkl_files = sorted(f for f in os.listdir(exp_dir) if f.endswith(".pkl"))
    total = len(pkl_files)
    print(f"[INFO] Computing metrics for {total} GQA questions ...")

    for idx, fname in enumerate(pkl_files, 1):
        data      = pickle.load(open(os.path.join(exp_dir, fname), "rb"))
        qid       = str(data["question_ids"][0])
        question  = data["questions"][0]
        gt_answer = data["answers"][0]

        responses    = []
        log_probs    = []
        resp_to_logp = {}

        for k in range(N_RESPONSE):
            rd   = data.get(f"response_{k}", {})
            text = rd.get("decoded_outputs", "")
            ts   = rd.get("transition_scores", [])
            valid = [float(t) for t in ts if np.isfinite(t)]
            lp    = float(np.sum(valid)) if valid else float("nan")
            responses.append(text)
            log_probs.append(lp)
            resp_to_logp[text] = lp if not math.isnan(lp) else 0.0

        valid_lps = [lp for lp in log_probs if not math.isnan(lp)]

        acc      = _accuracy_nli(question, responses, gt_answer, tokenizer, model, device)
        lex_sim  = _lexical_similarity(responses, rouge_obj)
        pred_ent = _predictive_entropy(valid_lps) if valid_lps else 0.0
        sem_ent, n_clus = _semantic_entropy_and_clusters(
            question, resp_to_logp, tokenizer, model, device
        )

        records.append(
            {
                "question_id": qid,
                "accuracy": acc,
                "lexical_similarity": lex_sim,
                "predictive_entropy": pred_ent,
                "semantic_entropy": sem_ent,
                "num_clusters": n_clus,
            }
        )

        if idx % 10 == 0 or idx == total:
            print(f"  [{idx}/{total}] processed")

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---- Step 1: self-consistency metrics (cached) -------------------------
    if os.path.isfile(METRICS_CSV):
        print(f"[INFO] Loading cached GQA metrics from {METRICS_CSV}")
        df = pd.read_csv(METRICS_CSV)
    else:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f"[INFO] Loading DeBERTa on {device} ...")
        tokenizer = AutoTokenizer.from_pretrained(DEBERTA)
        model     = AutoModelForSequenceClassification.from_pretrained(DEBERTA).to(device)
        model.eval()

        df = compute_gqa_metrics(EXP_DIR, tokenizer, model, device)
        df.to_csv(METRICS_CSV, index=False)
        print(f"[INFO] Saved metrics → {METRICS_CSV}")

    # ---- Step 2: grounding scores ------------------------------------------
    print("[INFO] Loading grounding scores ...")
    gr_gdsam = load_grounding_mean_scores(GR_GDSAM, "grounding_with_gd_sam_score", is_binary=False)
    gr_qwen  = load_grounding_mean_scores(GR_QWEN,  "qwen_vl_response",            is_binary=True)
    gr_llama = load_grounding_mean_scores(GR_LLAMA, "llama_32_response",            is_binary=True)
    gr_clip  = load_grounding_mean_scores(GR_CLIP,  "clip_score",                  is_binary=False)

    df["grounding_grounding_sam_mean"]  = df["question_id"].astype(str).map(gr_gdsam)
    df["grounding_qwen_vl_mean"]        = df["question_id"].astype(str).map(gr_qwen)
    df["grounding_llama32_11b_mean"]    = df["question_id"].astype(str).map(gr_llama)
    df["grounding_clip_mean"]           = df["question_id"].astype(str).map(gr_clip)
    df = df.dropna().reset_index(drop=True)
    print(f"[INFO] {len(df)} questions after dropping rows with missing grounding scores")

    # ---- Step 3: min-max scaling -------------------------------------------
    scale_map = {
        "lexical_similarity_min_max_scaled":                       "lexical_similarity",
        "num_clusters_min_max_scaled":                             "num_clusters",
        "confidence_from_semantic_entropy_min_max_scaled":         None,   # 1 - entropy
        "confidence_from_predictive_entropy_min_max_scaled":       None,
        "grounding_grounding_sam_mean_min_max_scaled":             "grounding_grounding_sam_mean",
        "grounding_qwen_vl_mean_min_max_scaled":                   "grounding_qwen_vl_mean",
        "grounding_llama32_11b_mean_min_max_scaled":               "grounding_llama32_11b_mean",
        "grounding_clip_mean_min_max_scaled":                      "grounding_clip_mean",
    }

    df["confidence_from_semantic_entropy"]   = 1.0 - df["semantic_entropy"]
    df["confidence_from_predictive_entropy"] = 1.0 - df["predictive_entropy"]
    scale_map["confidence_from_semantic_entropy_min_max_scaled"]   = "confidence_from_semantic_entropy"
    scale_map["confidence_from_predictive_entropy_min_max_scaled"] = "confidence_from_predictive_entropy"

    for scaled_col, src_col in scale_map.items():
        df[scaled_col] = min_max_scale(df[src_col].values)

    acc = df["accuracy"].values

    # ---- Step 4: load VQA T/C ---------------------------------------------
    cv_data   = pickle.load(open(CV_RESULTS, "rb"))
    fold_data = cv_data[0]   # only one fold in this cv_results file

    # ---- Step 5: evaluate --------------------------------------------------
    rows = []
    for conf_col, gr_dict in fold_data.items():
        if conf_col not in df.columns:
            print(f"[WARN] conf column '{conf_col}' not found in GQA data, skipping")
            continue

        conf_vals              = df[conf_col].values
        gqa_baseline_ece       = compute_ece(conf_vals, acc)
        gqa_baseline_smooth_ece = compute_smooth_ece(conf_vals, acc)
        gqa_baseline_brier     = compute_brier_score(conf_vals, acc)

        for gr_col, entry in gr_dict.items():
            if gr_col == "baseline_ece":
                continue
            if gr_col not in df.columns:
                print(f"[WARN] grounding column '{gr_col}' not found in GQA data, skipping")
                continue

            T   = float(entry["best_T"])
            C   = min(float(entry["best_C"]), 0.5)  # C clipped to [0, 0.5]

            gr_vals              = df[gr_col].values
            calib_conf           = exponent_calibration_with_c(conf_vals, gr_vals, T, C)
            gqa_calib_ece        = compute_ece(calib_conf, acc)
            gqa_calib_smooth_ece = compute_smooth_ece(calib_conf, acc)
            gqa_calib_brier      = compute_brier_score(calib_conf, acc)

            rows.append(
                {
                    "conf_method": conf_col.replace("_min_max_scaled", ""),
                    "grounding_model": gr_col.replace("_mean_min_max_scaled", "").replace("grounding_", ""),
                    "T": round(T, 3),
                    "C": round(C, 3),
                    "GQA_baseline_ECE": round(gqa_baseline_ece, 4),
                    "GQA_baseline_SmoothECE": round(gqa_baseline_smooth_ece, 4),
                    "GQA_baseline_Brier": round(gqa_baseline_brier, 4),
                    "GQA_calib_ECE": round(gqa_calib_ece, 4),
                    "GQA_calib_SmoothECE": round(gqa_calib_smooth_ece, 4),
                    "GQA_calib_Brier": round(gqa_calib_brier, 4),
                    "ECE_improvement": round(gqa_baseline_ece - gqa_calib_ece, 4),
                }
            )

    results_df = pd.DataFrame(rows)

    print("\n" + "=" * 90)
    print("GQA GENERALIZABILITY RESULTS")
    print("T and C fitted on VQA, applied directly to GQA (no re-fitting)")
    print("=" * 90)
    pd.set_option("display.max_colwidth", 40)
    pd.set_option("display.width", 120)
    print(results_df.to_string(index=False))

    out_csv = f"{OUT_DIR}/gqa_generalizability_results.csv"
    results_df.to_csv(out_csv, index=False)
    print(f"\n[INFO] Results saved → {out_csv}")


if __name__ == "__main__":
    main()
