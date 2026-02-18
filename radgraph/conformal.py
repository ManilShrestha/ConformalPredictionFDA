"""Conformal prediction for RadGraph entity extractions.

Uses entity match/no-match labels (from evaluator) instead of factscore.
Mirrors the logic in scripts/conformal.py but adapted for RadGraph's
binary correctness labels derived from physician annotations.

Nonconformity score follows the paper formulation:
  - Span confidence: p_hat = geometric mean of token probs (prob_avg)
  - Nonconformity: s = -logit(p_hat) = -log(p_hat / (1 - p_hat))
"""

from datetime import datetime

import numpy as np


def _neg_logit(p: float, eps: float = 1e-10) -> float:
    """Compute -logit(p) = -log(p / (1 - p)), clipped for numerical stability."""
    p = np.clip(p, eps, 1.0 - eps)
    return -np.log(p / (1.0 - p))


def extract_scores(
    entity_results: list[dict],
    score_key: str = "prob_avg",
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Extract nonconformity scores and correctness labels.

    Args:
        entity_results: List of dicts from evaluator.build_confidence_labels(),
            each with {prob_min, prob_avg, joint_prob, is_correct}
        score_key: Confidence key to use ("prob_min", "prob_avg", "joint_prob")

    Returns:
        nonconformity: array of -logit(confidence_score)
        labels: array of 0/1 (1 = matched gold entity)
        valid_indices: indices of entities with both confidence and label
    """
    nonconformity = []
    labels = []
    valid_indices = []

    for i, ent in enumerate(entity_results):
        score = ent.get(score_key)
        correct = ent.get("is_correct")

        if score is None or correct is None:
            continue

        nonconformity.append(_neg_logit(score))
        labels.append(correct)
        valid_indices.append(i)

    return np.array(nonconformity), np.array(labels), valid_indices


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute conformal prediction quantile.

    Standard split conformal: q = ceil((1 - alpha)(1 + 1/n)) quantile.

    Args:
        scores: Nonconformity scores from calibration set
        alpha: Target miscoverage rate (e.g., 0.1 for 90% coverage)

    Returns:
        Threshold value
    """
    n = len(scores)
    if n == 0:
        return float("inf")

    level = np.ceil((1 - alpha) * (n + 1)) / n
    level = min(level, 1.0)
    return float(np.quantile(scores, level))


def compute_metrics(
    labels: np.ndarray,
    nonconformity: np.ndarray,
    threshold: float,
) -> dict:
    """Compute coverage and efficiency metrics.

    Args:
        labels: Binary correctness labels (1 = correct)
        nonconformity: Nonconformity scores (1 - confidence)
        threshold: Conformal threshold

    Returns:
        Dict with coverage, acceptance_rate, precision, false_omission_rate, etc.
    """
    accepted = nonconformity <= threshold
    n = len(labels)

    if n == 0:
        return {"n_total": 0}

    correct_mask = labels == 1
    n_correct = int(correct_mask.sum())
    n_incorrect = int((labels == 0).sum())

    # Coverage: P(accepted | correct)
    coverage = float((accepted & correct_mask).sum() / n_correct) if n_correct > 0 else 0.0

    # Acceptance rate: P(accepted)
    n_accepted = int(accepted.sum())
    acceptance_rate = float(n_accepted / n)

    # Precision: P(correct | accepted)
    precision = float((accepted & correct_mask).sum() / n_accepted) if n_accepted > 0 else 0.0

    # False omission: P(correct | rejected)
    rejected = ~accepted
    n_rejected = int(rejected.sum())
    false_omission = float((rejected & correct_mask).sum() / n_rejected) if n_rejected > 0 else 0.0

    # Convert nonconformity threshold back to probability: p = sigmoid(-threshold)
    conf_threshold = 1.0 / (1.0 + np.exp(threshold))

    return {
        "n_total": n,
        "n_correct": n_correct,
        "n_incorrect": n_incorrect,
        "threshold": float(threshold),
        "confidence_threshold": round(float(conf_threshold), 6),
        "coverage": round(coverage, 4),
        "acceptance_rate": round(acceptance_rate, 4),
        "precision": round(precision, 4),
        "false_omission_rate": round(false_omission, 4),
        "n_accepted": n_accepted,
        "n_rejected": n_rejected,
    }


def run_conformal(
    entity_results: list[dict],
    alpha: float = 0.1,
    score_key: str = "prob_min",
    cal_fraction: float = 0.5,
    seed: int = 42,
    sweep: bool = True,
) -> dict:
    """Run full conformal analysis.

    Splits data into calibration/test, computes thresholds, evaluates metrics,
    and optionally sweeps alpha values.

    Args:
        entity_results: List of dicts from evaluator.build_confidence_labels()
        alpha: Target miscoverage rate
        score_key: Confidence key ("prob_min", "prob_avg", "joint_prob")
        cal_fraction: Fraction of data for calibration
        seed: Random seed for reproducibility
        sweep: Whether to sweep alpha values

    Returns:
        Dict with threshold, metrics, sweep results, per-label breakdown
    """
    nonconformity, labels, valid_indices = extract_scores(entity_results, score_key)

    n_valid = len(valid_indices)
    if n_valid < 10:
        return {
            "error": f"Too few valid entities ({n_valid}) for conformal prediction",
            "n_valid": n_valid,
        }

    # Cal/test split
    rng = np.random.default_rng(seed)
    n = len(valid_indices)
    perm = rng.permutation(n)
    n_cal = int(n * cal_fraction)

    cal_idx = perm[:n_cal]
    test_idx = perm[n_cal:]

    cal_scores = nonconformity[cal_idx]
    cal_labels = labels[cal_idx]
    test_scores = nonconformity[test_idx]
    test_labels = labels[test_idx]

    # Main threshold
    threshold = conformal_quantile(cal_scores, alpha)
    test_metrics = compute_metrics(test_labels, test_scores, threshold)
    cal_metrics = compute_metrics(cal_labels, cal_scores, threshold)

    # Nonconformity distribution stats
    nc_stats = {
        "mean": round(float(nonconformity.mean()), 6),
        "std": round(float(nonconformity.std()), 6),
        "min": round(float(nonconformity.min()), 6),
        "max": round(float(nonconformity.max()), 6),
        "median": round(float(np.median(nonconformity)), 6),
        "quantiles": {
            str(q): round(float(np.quantile(nonconformity, q)), 6)
            for q in [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
        },
    }

    # Alpha sweep
    sweep_results = []
    if sweep:
        for a in [0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
            t = conformal_quantile(cal_scores, a)
            m = compute_metrics(test_labels, test_scores, t)
            sweep_results.append({"alpha": a, **m})

    # Per-label conformal
    per_label = _per_label_conformal(
        entity_results, valid_indices, nonconformity, labels, alpha, seed, cal_fraction
    )

    # Tag entities with conformal_accepted
    for j, idx in enumerate(valid_indices):
        nc = nonconformity[j]
        entity_results[idx]["nonconformity_score"] = round(float(nc), 6)
        entity_results[idx]["conformal_accepted"] = bool(nc <= threshold)

    # Convert threshold back to probability space: p = sigmoid(-threshold)
    conf_threshold = 1.0 / (1.0 + np.exp(threshold))

    return {
        "alpha": alpha,
        "score_key": score_key,
        "threshold": round(threshold, 6),
        "confidence_threshold": round(float(conf_threshold), 6),
        "n_valid": n_valid,
        "n_calibration": int(len(cal_idx)),
        "n_test": int(len(test_idx)),
        "test_metrics": test_metrics,
        "cal_metrics": cal_metrics,
        "nonconformity_distribution": nc_stats,
        "label_distribution": {
            "correct": int(labels.sum()),
            "incorrect": int((labels == 0).sum()),
            "accuracy": round(float(labels.mean()), 4),
        },
        "sweep_results": sweep_results if sweep_results else None,
        "per_label": per_label,
        "seed": seed,
        "cal_fraction": cal_fraction,
        "timestamp": datetime.now().isoformat(),
    }


def _per_label_conformal(
    entity_results: list[dict],
    valid_indices: list[int],
    nonconformity: np.ndarray,
    labels: np.ndarray,
    alpha: float,
    seed: int,
    cal_fraction: float,
) -> dict:
    """Run conformal prediction separately for each entity label.

    Returns dict mapping label -> {threshold, coverage, precision, ...}
    """
    # Group by label
    label_groups = {}
    for j, idx in enumerate(valid_indices):
        ent_label = entity_results[idx].get("label", "UNKNOWN")
        if ent_label not in label_groups:
            label_groups[ent_label] = {"nc": [], "labels": []}
        label_groups[ent_label]["nc"].append(nonconformity[j])
        label_groups[ent_label]["labels"].append(labels[j])

    per_label = {}
    rng = np.random.default_rng(seed)
    for ent_label, group in sorted(label_groups.items()):
        nc_arr = np.array(group["nc"])
        lab_arr = np.array(group["labels"])
        n = len(nc_arr)

        if n < 6:
            per_label[ent_label] = {"n": n, "error": "too few samples"}
            continue

        perm = rng.permutation(n)
        n_cal = int(n * cal_fraction)
        cal_nc = nc_arr[perm[:n_cal]]
        test_nc = nc_arr[perm[n_cal:]]
        test_lab = lab_arr[perm[n_cal:]]

        t = conformal_quantile(cal_nc, alpha)
        m = compute_metrics(test_lab, test_nc, t)
        per_label[ent_label] = {
            "n": n,
            "n_correct": int(lab_arr.sum()),
            "threshold": round(t, 6),
            **m,
        }

    return per_label
