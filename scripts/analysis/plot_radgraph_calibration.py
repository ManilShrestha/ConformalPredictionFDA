#!/usr/bin/env python3
"""Plot calibration curves per entity label for RadGraph extraction results.

For each entity label (ANAT-DP, OBS-DP, OBS-DA, OBS-U), plots predicted
confidence (prob_avg = geometric mean of token probs) vs actual accuracy
(entity matched gold annotation).

Usage:
    python scripts/analysis/plot_radgraph_calibration.py \
        --inputs checkpoints/radgraph-v8-test/extraction_results.json \
                 checkpoints/radgraph-v8-llama4-maverick-test/extraction_results.json \
        --labels "GPT-4.1-mini" "Llama-4-Maverick" \
        --gold-file data/radgraph/physionet.org/files/radgraph/1.0.0/test.json \
        --output plots/radgraph_calibration_by_label.png
"""

import argparse
import json
import sys
import os

import matplotlib.pyplot as plt
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from radgraph.data_loader import load_radgraph_split
from radgraph.evaluator import evaluate_entities


def load_and_evaluate(extraction_path: str, gold_reports: dict, score_key: str = "prob_avg") -> list[dict]:
    """Load extraction results and evaluate each entity against gold.

    Returns a flat list of dicts with: label, confidence, is_correct.
    """
    with open(extraction_path) as f:
        data = json.load(f)

    all_entities = []
    for result in data.get("results", []):
        if result.get("error"):
            continue

        report_id = result["report_id"]
        if report_id not in gold_reports:
            continue

        gold_entities = gold_reports[report_id]
        pred_entities = result["entities"]

        # Evaluate to get matches
        eval_result = evaluate_entities(pred_entities, gold_entities, match_mode="exact")
        matched_pred_indices = {m["pred_idx"] for m in eval_result["matches"]}

        for i, ent in enumerate(pred_entities):
            conf = ent.get("confidence") or {}
            score = conf.get(score_key) if isinstance(conf, dict) else None
            if score is None:
                continue

            all_entities.append({
                "label": ent.get("label", ""),
                "confidence": score,
                "is_correct": 1 if i in matched_pred_indices else 0,
            })

    return all_entities


def compute_calibration(entities: list[dict], bins: list[float]) -> tuple:
    """Compute calibration curve from entity list.

    Returns (midpoints, accuracies, counts) for bins with >= 2 entities.
    """
    midpoints = []
    accuracies = []
    counts = []

    for i in range(len(bins) - 1):
        low, high = bins[i], bins[i + 1]
        bin_ents = [e for e in entities if low <= e["confidence"] < high]
        if len(bin_ents) < 2:
            continue

        correct = sum(e["is_correct"] for e in bin_ents)
        total = len(bin_ents)

        midpoints.append((low + high) / 2)
        accuracies.append(correct / total)
        counts.append(total)

    return midpoints, accuracies, counts


def compute_ece(entities: list[dict], bins: list[float]) -> float:
    """Compute Expected Calibration Error."""
    ece = 0.0
    total = 0
    for i in range(len(bins) - 1):
        low, high = bins[i], bins[i + 1]
        bin_ents = [e for e in entities if low <= e["confidence"] < high]
        if not bin_ents:
            continue
        correct = sum(e["is_correct"] for e in bin_ents)
        n = len(bin_ents)
        accuracy = correct / n
        midpoint = (low + high) / 2
        ece += abs(accuracy - midpoint) * n
        total += n
    return ece / total if total > 0 else 0.0


def main():
    parser = argparse.ArgumentParser(description="Plot RadGraph calibration curves per entity label")
    parser.add_argument("--inputs", type=str, nargs="+", required=True,
                        help="Extraction result JSON files (one per model)")
    parser.add_argument("--labels", type=str, nargs="+", required=True,
                        help="Model labels for legend (one per input)")
    parser.add_argument("--gold-file", type=str, required=True,
                        help="Path to RadGraph gold JSON (e.g., test.json)")
    parser.add_argument("--output", type=str, default="plots/radgraph_calibration_by_label.png",
                        help="Output plot path")
    parser.add_argument("--score-key", type=str, default="prob_avg",
                        choices=["prob_min", "prob_avg", "joint_prob"],
                        help="Confidence metric to plot (default: prob_avg)")
    parser.add_argument("--title", type=str, default=None,
                        help="Plot title (auto-generated if not provided)")
    args = parser.parse_args()

    assert len(args.inputs) == len(args.labels), "Must have same number of inputs and labels"

    # Load gold annotations
    print("Loading gold annotations...")
    gold_reports_list = load_radgraph_split(args.gold_file)
    gold_reports = {r["report_id"]: r["entities"] for r in gold_reports_list}
    print(f"  {len(gold_reports)} gold reports loaded")

    # Load and evaluate each model
    model_entities = {}
    for path, label in zip(args.inputs, args.labels):
        print(f"Evaluating {label} (score_key={args.score_key})...")
        entities = load_and_evaluate(path, gold_reports, score_key=args.score_key)
        model_entities[label] = entities
        n_correct = sum(e["is_correct"] for e in entities)
        print(f"  {len(entities)} entities, {n_correct} correct ({n_correct/len(entities):.1%})")

    # Entity labels and styling
    entity_labels = ["ANAT-DP", "OBS-DP", "OBS-DA", "OBS-U"]
    label_titles = {
        "ANAT-DP": "ANAT-DP\n(Anatomy Present)",
        "OBS-DP": "OBS-DP\n(Observation Present)",
        "OBS-DA": "OBS-DA\n(Observation Absent)",
        "OBS-U": "OBS-U\n(Observation Uncertain)",
    }

    model_colors = ["#2E86AB", "#A23B72", "#F18F01", "#059669"]
    model_markers = ["o", "s", "D", "^"]

    bins = [0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99, 0.995, 1.001]

    score_xlabel = {"prob_avg": "\u0070\u0302 (geometric mean)", "prob_min": "prob_min", "joint_prob": "joint_prob"}.get(args.score_key, args.score_key)

    n_models = len(args.labels)
    n_labels = len(entity_labels)

    # Create grid: one row per model, one column per entity label
    fig, axes = plt.subplots(n_models, n_labels, figsize=(22, 5.5 * n_models))
    if n_models == 1:
        axes = axes.reshape(1, -1)

    for midx, (model_label, entities) in enumerate(model_entities.items()):
        color = model_colors[midx % len(model_colors)]
        marker = model_markers[midx % len(model_markers)]

        for col, elabel in enumerate(entity_labels):
            ax = axes[midx, col]

            label_ents = [e for e in entities if e["label"] == elabel]

            # Perfect calibration diagonal
            ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, alpha=0.3, label="Perfect")

            if len(label_ents) >= 5:
                midpoints, accuracies, counts = compute_calibration(label_ents, bins)
                ece = compute_ece(label_ents, bins)
                n_correct = sum(e["is_correct"] for e in label_ents)
                accuracy = n_correct / len(label_ents)

                if midpoints:
                    ax.plot(midpoints, accuracies, f"{marker}-", linewidth=2.5, markersize=8,
                            color=color, label=model_label,
                            markeredgecolor="white", markeredgewidth=1)

                # Stats box
                stats = f"n={len(label_ents)}  acc={accuracy:.1%}\nECE={ece:.3f}"
                ax.text(0.03, 0.95, stats, fontsize=9, verticalalignment="top",
                        transform=ax.transAxes,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85,
                                  edgecolor=color, linewidth=1.5))

            ax.set_xlabel(f"Predicted Confidence ({score_xlabel})", fontsize=10)
            if col == 0:
                ax.set_ylabel(f"{model_label}\nActual Accuracy", fontsize=11, fontweight="bold")
            else:
                ax.set_ylabel("Actual Accuracy", fontsize=10)
            if midx == 0:
                ax.set_title(label_titles.get(elabel, elabel), fontsize=12, fontweight="bold", pad=8)
            ax.legend(fontsize=8, loc="lower right")
            ax.grid(True, alpha=0.3, linestyle="--")
            ax.set_xlim(-0.05, 1.05)
            ax.set_ylim(-0.05, 1.05)
            ax.set_aspect("equal")

    # Title
    title = args.title or "RadGraph Calibration: Predicted Confidence vs Actual Accuracy"
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)

    plt.tight_layout()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    plt.savefig(args.output, dpi=300, bbox_inches="tight")
    print(f"\nSaved: {args.output}")
    plt.close()


if __name__ == "__main__":
    main()
