#!/usr/bin/env python3
"""
Plot calibration curves in a grid, one per section.
Shows predicted confidence (prob_min) vs actual accuracy (factscore >= 3).

Usage:
    python scripts/analysis/plot_calibration_grid.py [--input FILE] [--title TITLE] [--output FILE]
"""

import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=str, nargs="+",
                    default=["checkpoints/gpt-4.1-1000/extraction_results_20260217_035159_with_factscore.json"],
                    help="Input factscore JSON file(s)")
parser.add_argument("--title", type=str, default="GPT-4.1: Calibration Curves per FDA Label Section (n=1000 drugs)")
parser.add_argument("--output", type=str, default="plots/calibration_curves_grid_1000.png")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Load results from all input files
# ---------------------------------------------------------------------------
all_results = []
for path in args.input:
    with open(path) as f:
        data = json.load(f)
    all_results.extend(data.get("results", []))

# ---------------------------------------------------------------------------
# Flatten: results -> entities, grouped by section
# ---------------------------------------------------------------------------
by_section = defaultdict(list)

for result in all_results:
    section = result.get("section", "")
    drug_name = result.get("drug_name", "Unknown")
    for entity in result.get("entities", []):
        conf = entity.get("confidence")
        fs = entity.get("factscore")

        # Get prob_min and prob_avg
        prob_min = None
        prob_avg = None
        if isinstance(conf, dict):
            prob_min = conf.get("prob_min")
            prob_avg = conf.get("prob_avg")
        elif isinstance(conf, (int, float)):
            prob_min = conf
            prob_avg = conf

        by_section[section].append({
            "prob_min": prob_min,
            "prob_avg": prob_avg,
            "factscore": fs,
        })

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
bins = [0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99, 0.995, 1.001]

section_labels = {
    "indications_and_usage": "Indications & Usage",
    "adverse_reactions": "Adverse Reactions",
    "drug_interactions": "Drug Interactions",
    "contraindications": "Contraindications",
    "pregnancy": "Pregnancy",
    "pediatric_use": "Pediatric Use",
}

section_colors = {
    "indications_and_usage": "#2E86AB",
    "adverse_reactions": "#A23B72",
    "drug_interactions": "#F18F01",
    "contraindications": "#C73E1D",
    "pregnancy": "#8B5CF6",
    "pediatric_use": "#059669",
}

# Only plot sections that have enough data
sections_to_plot = [s for s in section_labels if len(by_section.get(s, [])) >= 10]
# Sort by entity count descending
sections_to_plot.sort(key=lambda s: -len(by_section[s]))

n_sections = len(sections_to_plot)
ncols = 3
nrows = 2

fig, axes = plt.subplots(nrows, ncols, figsize=(18, 10))
if nrows == 1:
    axes = axes.reshape(1, -1)
axes_flat = axes.flatten()

for idx, section in enumerate(sections_to_plot):
    ax = axes_flat[idx]
    entities = by_section[section]
    color = section_colors.get(section, "#333333")

    # Filter entities with both confidence and factscore
    valid = [e for e in entities if e["prob_min"] is not None and e["factscore"] is not None]

    if len(valid) < 5:
        ax.text(0.5, 0.5, f"Too few valid entities ({len(valid)})",
                ha="center", va="center", fontsize=12)
        ax.set_title(section_labels.get(section, section), fontsize=13, fontweight="bold")
        continue

    # Compute calibration curve using prob_min
    predicted_conf = []
    actual_accuracy = []
    bin_counts = []

    for i in range(len(bins) - 1):
        low, high = bins[i], bins[i + 1]

        bin_entities = [e for e in valid if low <= e["prob_min"] < high]

        if len(bin_entities) < 2:
            continue

        correct = sum(1 for e in bin_entities if e["factscore"] >= 3)
        total = len(bin_entities)
        accuracy = correct / total
        midpoint = (low + high) / 2

        predicted_conf.append(midpoint)
        actual_accuracy.append(accuracy)
        bin_counts.append(total)

    # Plot diagonal (perfect calibration)
    ax.plot([0, 1], [0, 1], "k--", linewidth=2, alpha=0.3, label="Perfect Calibration")

    # Plot calibration curve
    if predicted_conf:
        ax.plot(predicted_conf, actual_accuracy, "o-", linewidth=3, markersize=10,
                color=color, label="GPT-4.1", markeredgecolor="white", markeredgewidth=1.5)

        # (removed shaded density circles for cleaner plot)

    # Styling
    ax.set_xlabel("Predicted Confidence (prob_min)", fontsize=11)
    ax.set_ylabel("Actual Accuracy (factscore >= 3)", fontsize=11)
    ax.set_title(section_labels.get(section, section), fontsize=13, fontweight="bold", pad=10)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal")

    # Compute ECE
    ece = 0.0
    total_count = 0
    for i in range(len(bins) - 1):
        low, high = bins[i], bins[i + 1]
        bin_entities = [e for e in valid if low <= e["prob_min"] < high]
        if not bin_entities:
            continue
        correct = sum(1 for e in bin_entities if e["factscore"] >= 3)
        total = len(bin_entities)
        bin_accuracy = correct / total
        midpoint = (low + high) / 2
        error = abs(bin_accuracy - midpoint)
        ece += error * total
        total_count += total
    if total_count > 0:
        ece = ece / total_count

    # Stats box
    total_entities = len(valid)
    n_correct = sum(1 for e in valid if e["factscore"] >= 3)
    accuracy = n_correct / total_entities if total_entities > 0 else 0

    stats_text = f"n = {total_entities}\n"
    stats_text += f"Accuracy = {accuracy:.1%}\n"
    stats_text += f"ECE = {ece:.3f}"

    ax.text(0.05, 0.05, stats_text,
            fontsize=9, verticalalignment="bottom",
            transform=ax.transAxes,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9,
                      edgecolor=color, linewidth=2))

# Hide unused axes
for idx in range(len(sections_to_plot), len(axes_flat)):
    axes_flat[idx].set_visible(False)

fig.suptitle(args.title, fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(args.output, dpi=300, bbox_inches="tight")
print(f"Saved: {args.output}")
plt.close()
