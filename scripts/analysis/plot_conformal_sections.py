#!/usr/bin/env python3
"""Plot per-section conformal analysis.

Usage:
    python scripts/analysis/plot_conformal_sections.py [--input FILE ...] [--title TITLE] [--output-prefix PREFIX]
"""

import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=str, nargs="+",
                    default=["checkpoints/gpt-4.1-1000/extraction_results_20260217_035159_with_factscore.json"],
                    help="Input factscore JSON file(s)")
parser.add_argument("--title", type=str, default="GPT-4.1: Conformal Prediction per FDA Label Section (n=1000 drugs)")
parser.add_argument("--output-prefix", type=str, default="plots/gpt41_1000")
args = parser.parse_args()

# Load results
all_results = []
for path in args.input:
    with open(path) as f:
        data = json.load(f)
    all_results.extend(data.get("results", []))

# Group entities by section
by_section = defaultdict(list)
for result in all_results:
    section = result.get("section", "")
    for entity in result.get("entities", []):
        conf = entity.get("confidence")
        fs = entity.get("factscore")
        score = None
        if isinstance(conf, dict):
            score = conf.get("prob_min")
        elif isinstance(conf, (int, float)):
            score = conf
        by_section[section].append({
            "prob_min": score,
            "factscore": fs,
            "correct": 1 if (fs is not None and fs >= 3) else 0,
        })

sweep_alphas = [0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

# Compute sweep data per section
sweep_data = {}
for section in sorted(by_section.keys()):
    entities = by_section[section]
    valid = [e for e in entities if e["prob_min"] is not None and e["factscore"] is not None]
    if len(valid) < 10:
        continue

    nc = np.array([1.0 - e["prob_min"] for e in valid])
    labels = np.array([e["correct"] for e in valid])

    rng = np.random.default_rng(42)
    n = len(valid)
    perm = rng.permutation(n)
    n_cal = n // 2

    cal_nc = nc[perm[:n_cal]]
    test_nc = nc[perm[n_cal:]]
    test_labels = labels[perm[n_cal:]]

    section_sweep = {"nc": nc, "labels": labels, "valid": valid, "rows": []}
    for a in sweep_alphas:
        lev = min(np.ceil((1 - a) * (n_cal + 1)) / n_cal, 1.0)
        thr = float(np.quantile(cal_nc, lev))
        acc = test_nc <= thr
        cor = test_labels == 1
        nc_t = cor.sum()
        cov = float((acc & cor).sum() / nc_t) if nc_t > 0 else 0
        ar = float(acc.sum() / len(test_labels))
        na = int(acc.sum())
        pr = float((acc & cor).sum() / na) if na > 0 else 0
        section_sweep["rows"].append({
            "alpha": a, "threshold": thr, "coverage": cov,
            "acceptance_rate": ar, "precision": pr
        })
    sweep_data[section] = section_sweep

sections = sorted(sweep_data.keys())
# Nice labels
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

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(args.title, fontsize=14, fontweight="bold")

# --- Plot 1: Coverage vs Alpha ---
ax = axes[0, 0]
for section in sections:
    rows = sweep_data[section]["rows"]
    alphas = [r["alpha"] for r in rows]
    coverages = [r["coverage"] for r in rows]
    ax.plot(alphas, coverages, "o-", label=nice.get(section, section), markersize=4)
ax.plot(sweep_alphas, [1 - a for a in sweep_alphas], "k--", alpha=0.5, label="Target (1-α)")
ax.set_xlabel("Alpha (miscoverage rate)")
ax.set_ylabel("Coverage")
ax.set_title("Coverage vs Alpha")
ax.legend(fontsize=7, loc="lower left")
ax.set_ylim(0.6, 1.02)
ax.grid(True, alpha=0.3)

# --- Plot 2: Precision vs Alpha ---
ax = axes[0, 1]
for section in sections:
    rows = sweep_data[section]["rows"]
    alphas = [r["alpha"] for r in rows]
    precs = [r["precision"] for r in rows]
    ax.plot(alphas, precs, "o-", label=nice.get(section, section), markersize=4)
ax.set_xlabel("Alpha (miscoverage rate)")
ax.set_ylabel("Precision")
ax.set_title("Precision vs Alpha")
ax.legend(fontsize=7, loc="lower left")
ax.set_ylim(0.5, 1.02)
ax.grid(True, alpha=0.3)

# --- Plot 3: Nonconformity distributions ---
ax = axes[1, 0]
nc_data = []
nc_labels = []
for section in sections:
    nc_data.append(sweep_data[section]["nc"])
    nc_labels.append(nice.get(section, section))
bp = ax.boxplot(nc_data, labels=nc_labels, vert=True, patch_artist=True)
colors = plt.cm.Set2(np.linspace(0, 1, len(sections)))
for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color)
ax.set_ylabel("Nonconformity (1 - prob_min)")
ax.set_title("Nonconformity Distribution by Section")
ax.tick_params(axis="x", rotation=45)
ax.grid(True, alpha=0.3, axis="y")

# --- Plot 4: Entity counts + verification rate ---
ax = axes[1, 1]
section_names = [nice.get(s, s) for s in sections]
totals = [len([e for e in by_section[s] if e["prob_min"] is not None and e["factscore"] is not None]) for s in sections]
corrects = [sum(1 for e in by_section[s] if e["prob_min"] is not None and e["factscore"] is not None and e["correct"]) for s in sections]
incorrects = [t - c for t, c in zip(totals, corrects)]

x = np.arange(len(sections))
width = 0.6
bars1 = ax.bar(x, corrects, width, label="Verified (FS=3)", color="steelblue")
bars2 = ax.bar(x, incorrects, width, bottom=corrects, label="Not Verified (FS<3)", color="salmon")
ax.set_xticks(x)
ax.set_xticklabels(section_names, rotation=45, ha="right")
ax.set_ylabel("Entity Count")
ax.set_title("Entities by Section (with Verification)")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3, axis="y")

# Add % labels
for i, (t, c) in enumerate(zip(totals, corrects)):
    if t > 0:
        pct = c / t * 100
        ax.text(i, t + 20, f"{pct:.0f}%", ha="center", fontsize=8)

plt.tight_layout()
out1 = f"{args.output_prefix}_conformal_per_section.png"
plt.savefig(out1, dpi=150, bbox_inches="tight")
print(f"Saved: {out1}")
plt.close()

# --- Additional plot: Coverage-Precision tradeoff at alpha=0.10 ---
fig, ax = plt.subplots(figsize=(10, 6))
for section in sections:
    rows = sweep_data[section]["rows"]
    coverages = [r["coverage"] for r in rows]
    precs = [r["precision"] for r in rows]
    ax.plot(coverages, precs, "o-", label=nice.get(section, section), markersize=5)
    # Mark alpha=0.10
    for r in rows:
        if r["alpha"] == 0.10:
            ax.annotate(f'α=0.1', (r["coverage"], r["precision"]),
                       textcoords="offset points", xytext=(5, 5), fontsize=7)

ax.set_xlabel("Coverage (fraction of correct entities accepted)")
ax.set_ylabel("Precision (fraction of accepted that are correct)")
ax.set_title(f"{args.title.split(':')[0]}: Coverage vs Precision Tradeoff per Section")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
ax.set_xlim(0.6, 1.02)
ax.set_ylim(0.5, 1.02)
plt.tight_layout()
out2 = f"{args.output_prefix}_coverage_precision_tradeoff.png"
plt.savefig(out2, dpi=150, bbox_inches="tight")
print(f"Saved: {out2}")
plt.close()
