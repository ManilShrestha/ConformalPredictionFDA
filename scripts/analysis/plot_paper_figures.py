#!/usr/bin/env python3
"""Generate additional paper figures from factscore results.

Produces:
1. Score distribution histogram (per-section stacked)
2. Nonconformity distribution: correct vs incorrect entities
3. Conformal set size / acceptance rate vs alpha

Usage:
    python scripts/analysis/plot_paper_figures.py [--input FILE ...] [--output-prefix PREFIX]
"""

import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=str, nargs="+",
                    default=["checkpoints/gpt-4.1-1000/extraction_results_20260217_035159_with_factscore.json"])
parser.add_argument("--output-prefix", type=str, default="plots/gpt41_1000")
parser.add_argument("--model-label", type=str, default="GPT-4.1")
args = parser.parse_args()

# Load
all_results = []
for path in args.input:
    with open(path) as f:
        data = json.load(f)
    all_results.extend(data.get("results", []))

by_section = defaultdict(list)
for result in all_results:
    section = result.get("section", "")
    for entity in result.get("entities", []):
        conf = entity.get("confidence")
        fs = entity.get("factscore")
        prob_min = None
        if isinstance(conf, dict):
            prob_min = conf.get("prob_min")
        elif isinstance(conf, (int, float)):
            prob_min = conf
        by_section[section].append({
            "prob_min": prob_min,
            "factscore": fs,
            "correct": 1 if (fs is not None and fs >= 3) else 0,
        })

nice = {
    "adverse_reactions": "Adverse Reactions",
    "contraindications": "Contraindications",
    "drug_interactions": "Drug Interactions",
    "geriatric_use": "Geriatric Use",
    "indications_and_usage": "Indications & Usage",
    "pediatric_use": "Pediatric Use",
    "pregnancy": "Pregnancy",
    "warnings": "Warnings",
}

section_colors = {
    "indications_and_usage": "#2E86AB",
    "adverse_reactions": "#A23B72",
    "drug_interactions": "#F18F01",
    "contraindications": "#C73E1D",
    "pregnancy": "#8B5CF6",
    "pediatric_use": "#059669",
}

# Sections with data (exclude warnings/geriatric for consistency)
plot_sections = ["adverse_reactions", "indications_and_usage", "drug_interactions",
                 "contraindications", "pregnancy", "pediatric_use"]
plot_sections = [s for s in plot_sections if len(by_section.get(s, [])) >= 10]

# ============================================================
# Figure 1: Score Distribution per Section (grouped bar)
# ============================================================
fig, ax = plt.subplots(figsize=(10, 5))

section_names = [nice.get(s, s) for s in plot_sections]
score_labels = ["0 - Not Verified", "1 - Inferred", "2 - Partially Verified", "3 - Fully Verified"]
score_colors = ["#DC2626", "#F59E0B", "#60A5FA", "#059669"]

x = np.arange(len(plot_sections))
width = 0.18
score_data = {score: [] for score in range(4)}

for section in plot_sections:
    valid = [e for e in by_section[section] if e["factscore"] is not None]
    total = len(valid)
    for score in range(4):
        count = sum(1 for e in valid if e["factscore"] == score)
        score_data[score].append(count / total * 100 if total > 0 else 0)

for i, score in enumerate(range(4)):
    offset = (i - 1.5) * width
    bars = ax.bar(x + offset, score_data[score], width, label=score_labels[i],
                  color=score_colors[i], edgecolor="white", linewidth=0.5)

ax.set_xticks(x)
ax.set_xticklabels(section_names, rotation=30, ha="right")
ax.set_ylabel("Percentage of Entities (%)")
ax.set_title(f"{args.model_label}: FactScore Distribution per Section", fontweight="bold")
ax.legend(fontsize=8, loc="upper right")
ax.grid(True, alpha=0.3, axis="y")
ax.set_ylim(0, 105)

plt.tight_layout()
out1 = f"{args.output_prefix}_score_distribution.png"
plt.savefig(out1, dpi=300, bbox_inches="tight")
print(f"Saved: {out1}")
plt.close()

# ============================================================
# Figure 2: Nonconformity Distribution (correct vs incorrect)
# ============================================================
fig, ax = plt.subplots(figsize=(8, 5))

all_valid = []
for section in plot_sections:
    for e in by_section[section]:
        if e["prob_min"] is not None and e["factscore"] is not None:
            all_valid.append(e)

nc_correct = [1 - e["prob_min"] for e in all_valid if e["correct"]]
nc_incorrect = [1 - e["prob_min"] for e in all_valid if not e["correct"]]

bins_nc = np.linspace(0, 1, 50)
ax.hist(nc_correct, bins=bins_nc, alpha=0.7, color="#059669", label=f"Correct (n={len(nc_correct):,})", density=True)
ax.hist(nc_incorrect, bins=bins_nc, alpha=0.7, color="#DC2626", label=f"Incorrect (n={len(nc_incorrect):,})", density=True)

ax.set_xlabel("Nonconformity Score (1 - prob_min)")
ax.set_ylabel("Density")
ax.set_title(f"{args.model_label}: Nonconformity Distribution", fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(-0.02, 1.02)

plt.tight_layout()
out2 = f"{args.output_prefix}_nonconformity_dist.png"
plt.savefig(out2, dpi=300, bbox_inches="tight")
print(f"Saved: {out2}")
plt.close()

# ============================================================
# Figure 3: Acceptance Rate + Precision vs Alpha (single plot)
# ============================================================
sweep_alphas = np.arange(0.01, 0.31, 0.01)

all_nc = np.array([1.0 - e["prob_min"] for e in all_valid])
all_labels = np.array([e["correct"] for e in all_valid])

rng = np.random.default_rng(42)
n = len(all_valid)
perm = rng.permutation(n)
n_cal = n // 2
cal_nc = all_nc[perm[:n_cal]]
test_nc = all_nc[perm[n_cal:]]
test_labels = all_labels[perm[n_cal:]]

coverages = []
precisions = []
acc_rates = []

for a in sweep_alphas:
    lev = min(np.ceil((1 - a) * (n_cal + 1)) / n_cal, 1.0)
    thr = float(np.quantile(cal_nc, lev))
    acc = test_nc <= thr
    cor = test_labels == 1
    n_cor = cor.sum()
    cov = float((acc & cor).sum() / n_cor) if n_cor > 0 else 0
    ar = float(acc.sum() / len(test_labels))
    na = int(acc.sum())
    pr = float((acc & cor).sum() / na) if na > 0 else 0
    coverages.append(cov)
    precisions.append(pr)
    acc_rates.append(ar)

fig, ax1 = plt.subplots(figsize=(8, 5))

color1 = "#2E86AB"
color2 = "#A23B72"
color3 = "#666666"

ax1.plot(sweep_alphas, coverages, "o-", color=color1, label="Coverage", markersize=4, linewidth=2)
ax1.plot(sweep_alphas, precisions, "s-", color=color2, label="Precision", markersize=4, linewidth=2)
ax1.plot(sweep_alphas, [1 - a for a in sweep_alphas], "k--", alpha=0.4, label="Target (1-α)", linewidth=1)

ax1.set_xlabel("Alpha (miscoverage rate)", fontsize=12)
ax1.set_ylabel("Rate", fontsize=12)
ax1.set_title(f"{args.model_label}: Conformal Coverage & Precision vs Alpha", fontweight="bold")
ax1.legend(fontsize=10, loc="lower left")
ax1.grid(True, alpha=0.3)
ax1.set_ylim(0.65, 1.01)
ax1.set_xlim(0, 0.31)

# Add secondary y-axis for acceptance rate
ax2 = ax1.twinx()
ax2.plot(sweep_alphas, acc_rates, "^--", color=color3, label="Acceptance Rate", markersize=3, linewidth=1, alpha=0.6)
ax2.set_ylabel("Acceptance Rate", fontsize=11, color=color3)
ax2.tick_params(axis="y", labelcolor=color3)
ax2.set_ylim(0.65, 1.01)
ax2.legend(fontsize=9, loc="upper right")

plt.tight_layout()
out3 = f"{args.output_prefix}_conformal_sweep.png"
plt.savefig(out3, dpi=300, bbox_inches="tight")
print(f"Saved: {out3}")
plt.close()
