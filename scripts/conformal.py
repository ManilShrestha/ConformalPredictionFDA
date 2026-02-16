#!/usr/bin/env python3
"""Conformal prediction thresholding for FDA drug extractions.

Uses token-level logprobs (confidence) and fact scores to calibrate
a threshold that guarantees a target coverage rate on the calibration set.

Approach:
1. Load extraction results with both confidence and fact scores
2. Define nonconformity score = 1 - prob_min (lower prob → higher nonconformity)
3. Split into calibration / test (or use all as calibration for threshold finding)
4. Compute conformal quantile at level (1 - alpha)(1 + 1/n)
5. Entities with nonconformity ≤ threshold → "accepted"
6. Report coverage, precision, set sizes

Usage:
    python scripts/conformal.py \
        --input checkpoints/extraction_results_with_factscore.json \
        --alpha 0.1 \
        --score-key prob_min
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


def load_scored_results(filepath: str) -> list[dict]:
    """Load extraction results with factscores and confidence."""
    with open(filepath) as f:
        data = json.load(f)
    return data.get("results", [])


def flatten_entities(results: list[dict]) -> list[dict]:
    """Flatten extraction results into per-entity rows with metadata."""
    rows = []
    for result in results:
        drug_id = result.get("drug_id", "")
        drug_name = result.get("drug_name", "Unknown")
        section = result.get("section", "")
        for entity in result.get("entities", []):
            row = {
                "drug_id": drug_id,
                "drug_name": drug_name,
                "section": section,
                **entity,
            }
            rows.append(row)
    return rows


def extract_scores(entities: list[dict], score_key: str = "prob_min",
                   factscore_threshold: int = 3) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Extract nonconformity scores and ground truth labels.

    Args:
        entities: Flattened entity list
        score_key: Key in confidence dict to use (prob_min, prob_avg, joint_prob)
        factscore_threshold: Minimum factscore to count as "correct" (default: 3 = FULLY VERIFIED)

    Returns:
        nonconformity: array of 1 - confidence_score
        labels: array of 0/1 (1 = correct per factscore)
        valid_indices: indices of entities that have both confidence and factscore
    """
    nonconformity = []
    labels = []
    valid_indices = []

    for i, entity in enumerate(entities):
        conf = entity.get("confidence")
        fs = entity.get("factscore")

        if conf is None or fs is None:
            continue

        # Get the confidence score
        if isinstance(conf, dict):
            score = conf.get(score_key)
        elif isinstance(conf, (int, float)):
            score = conf
        else:
            continue

        if score is None:
            continue

        nonconformity.append(1.0 - score)
        labels.append(1 if fs >= factscore_threshold else 0)
        valid_indices.append(i)

    return np.array(nonconformity), np.array(labels), valid_indices


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute conformal prediction quantile.

    Uses the standard split conformal approach:
    q = ceil((1 - alpha)(1 + 1/n)) quantile of calibration scores.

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


def apply_threshold(entities: list[dict], valid_indices: list[int],
                    nonconformity: np.ndarray, threshold: float) -> list[dict]:
    """Apply conformal threshold to entities.

    Entities with nonconformity ≤ threshold are accepted into the prediction set.
    """
    for j, idx in enumerate(valid_indices):
        nc = nonconformity[j]
        entities[idx]["conformal_accepted"] = bool(nc <= threshold)
        entities[idx]["nonconformity_score"] = float(nc)

    return entities


def compute_metrics(labels: np.ndarray, nonconformity: np.ndarray,
                    threshold: float) -> dict:
    """Compute coverage and efficiency metrics."""
    accepted = nonconformity <= threshold
    n = len(labels)

    if n == 0:
        return {"n": 0}

    # Coverage: fraction of correct entities that are accepted
    correct_mask = labels == 1
    incorrect_mask = labels == 0

    n_correct = correct_mask.sum()
    n_incorrect = incorrect_mask.sum()

    # Marginal coverage: P(accepted | correct)
    coverage = (accepted & correct_mask).sum() / n_correct if n_correct > 0 else 0

    # Overall acceptance rate (prediction set size)
    acceptance_rate = accepted.sum() / n

    # Precision among accepted
    n_accepted = accepted.sum()
    precision = (accepted & correct_mask).sum() / n_accepted if n_accepted > 0 else 0

    # False omission: fraction of rejected that are correct
    rejected = ~accepted
    n_rejected = rejected.sum()
    false_omission = (rejected & correct_mask).sum() / n_rejected if n_rejected > 0 else 0

    return {
        "n_total": int(n),
        "n_correct": int(n_correct),
        "n_incorrect": int(n_incorrect),
        "threshold": float(threshold),
        "coverage": float(coverage),
        "acceptance_rate": float(acceptance_rate),
        "precision": float(precision),
        "false_omission_rate": float(false_omission),
        "n_accepted": int(n_accepted),
        "n_rejected": int(n_rejected),
    }


def main():
    parser = argparse.ArgumentParser(description="Conformal thresholding for extraction results")
    parser.add_argument("--input", type=str, required=True,
                        help="Extraction results with factscores and confidence (JSON)")
    parser.add_argument("--alpha", type=float, default=0.1,
                        help="Target miscoverage rate (default: 0.1 → 90%% coverage)")
    parser.add_argument("--score-key", type=str, default="prob_min",
                        choices=["prob_min", "prob_avg", "joint_prob"],
                        help="Confidence key to use (default: prob_min)")
    parser.add_argument("--factscore-threshold", type=int, default=3,
                        choices=[1, 2, 3],
                        help="Minimum factscore to count as correct (default: 3)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output file for thresholded results")
    parser.add_argument("--cal-fraction", type=float, default=0.5,
                        help="Fraction of data for calibration (default: 0.5)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for cal/test split")
    parser.add_argument("--sweep", action="store_true",
                        help="Sweep alpha values from 0.01 to 0.30")
    args = parser.parse_args()

    print("=" * 70)
    print("Conformal Prediction Thresholding")
    print("=" * 70)

    # Load data
    results = load_scored_results(args.input)
    entities = flatten_entities(results)
    print(f"Loaded {len(entities)} entities from {len(results)} result rows")

    # Extract scores
    nonconformity, labels, valid_indices = extract_scores(
        entities, score_key=args.score_key,
        factscore_threshold=args.factscore_threshold
    )
    print(f"Valid entities (have both confidence + factscore): {len(valid_indices)}")
    print(f"Correct (factscore >= {args.factscore_threshold}): {labels.sum()}/{len(labels)}")
    print()

    if len(valid_indices) < 10:
        print("ERROR: Too few valid entities for conformal prediction.")
        return 1

    # Split into calibration and test
    rng = np.random.default_rng(args.seed)
    n = len(valid_indices)
    perm = rng.permutation(n)
    n_cal = int(n * args.cal_fraction)

    cal_idx = perm[:n_cal]
    test_idx = perm[n_cal:]

    cal_scores = nonconformity[cal_idx]
    cal_labels = labels[cal_idx]
    test_scores = nonconformity[test_idx]
    test_labels = labels[test_idx]

    print(f"Calibration set: {len(cal_idx)} entities")
    print(f"Test set:        {len(test_idx)} entities")
    print()

    sweep_results = []
    if args.sweep:
        # Sweep alpha values
        print(f"{'Alpha':>6} {'Threshold':>10} {'Coverage':>10} {'Accept%':>10} {'Precision':>10} {'FalseOmit':>10}")
        print("-" * 66)
        for alpha in [0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
            thresh = conformal_quantile(cal_scores, alpha)
            metrics = compute_metrics(test_labels, test_scores, thresh)
            sweep_results.append({"alpha": alpha, "threshold": thresh, **metrics})
            print(f"{alpha:>6.2f} {thresh:>10.4f} {metrics['coverage']:>10.3f} "
                  f"{metrics['acceptance_rate']:>10.3f} {metrics['precision']:>10.3f} "
                  f"{metrics['false_omission_rate']:>10.3f}")
        print()

    # Main threshold at requested alpha
    threshold = conformal_quantile(cal_scores, args.alpha)

    print(f"Alpha = {args.alpha}")
    print(f"Conformal threshold (on nonconformity = 1 - {args.score_key}): {threshold:.4f}")
    print(f"Equivalent confidence threshold: {1 - threshold:.4f}")
    print()

    # Evaluate on test set
    test_metrics = compute_metrics(test_labels, test_scores, threshold)
    print("Test-set metrics:")
    for k, v in test_metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    # Apply to all entities
    if args.output:
        entities = apply_threshold(entities, valid_indices, nonconformity, threshold)

        # Calibration-set metrics for completeness
        cal_metrics = compute_metrics(cal_labels, cal_scores, threshold)

        # Nonconformity distribution stats
        nc_stats = {
            "mean": float(nonconformity.mean()),
            "std": float(nonconformity.std()),
            "min": float(nonconformity.min()),
            "max": float(nonconformity.max()),
            "median": float(np.median(nonconformity)),
            "quantiles": {
                str(q): float(np.quantile(nonconformity, q))
                for q in [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
            },
        }

        output_data = {
            "results": results,  # keep original grouped structure
            "conformal_metadata": {
                "alpha": args.alpha,
                "score_key": args.score_key,
                "factscore_threshold": args.factscore_threshold,
                "threshold": threshold,
                "confidence_threshold": 1 - threshold,
                "n_calibration": int(len(cal_idx)),
                "n_test": int(len(test_idx)),
                "n_total_valid": int(len(valid_indices)),
                "n_total_entities": len(entities),
                "seed": args.seed,
                "cal_fraction": args.cal_fraction,
                "test_metrics": test_metrics,
                "cal_metrics": cal_metrics,
                "nonconformity_distribution": nc_stats,
                "label_distribution": {
                    "correct": int(labels.sum()),
                    "incorrect": int((labels == 0).sum()),
                },
                "sweep_results": sweep_results if sweep_results else None,
                "input_file": args.input,
                "timestamp": datetime.now().isoformat(),
            },
        }

        with open(args.output, "w") as f:
            json.dump(output_data, f, indent=2)
        print(f"\nSaved thresholded results to {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
