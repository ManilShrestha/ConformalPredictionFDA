#!/usr/bin/env python3
"""Per-section conformal analysis for GPT-4.1-mini."""

import json
import numpy as np
from collections import defaultdict

# Load both files
with open("checkpoints/gpt-4.1-mini/extraction_results_20260216_082646_with_factscore.json") as f:
    indications = json.load(f)
with open("checkpoints/gpt-4.1-mini-sections2/extraction_results_20260216_085227_with_factscore.json") as f:
    sections2 = json.load(f)

# Combine all results
all_results = indications.get("results", []) + sections2.get("results", [])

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
            "has_confidence": score is not None,
            "has_factscore": fs is not None,
            "prob_min": score,
            "factscore": fs,
            "correct": 1 if (fs is not None and fs >= 3) else 0,
        })

# Print per-section entity stats
header = f"{'Section':<25s} {'Total':>6s} {'w/Conf':>6s} {'w/FS':>6s} {'Valid':>6s} {'Correct':>8s} {'%Verif':>8s}"
print(header)
print("-" * len(header))

for section in sorted(by_section.keys()):
    entities = by_section[section]
    total = len(entities)
    w_conf = sum(1 for e in entities if e["has_confidence"])
    w_fs = sum(1 for e in entities if e["has_factscore"])
    valid = [e for e in entities if e["has_confidence"] and e["has_factscore"]]
    n_valid = len(valid)
    n_correct = sum(e["correct"] for e in valid)
    pct = f"{n_correct/n_valid*100:.1f}%" if n_valid > 0 else "N/A"
    print(f"{section:<25s} {total:>6d} {w_conf:>6d} {w_fs:>6d} {n_valid:>6d} {n_correct:>8d} {pct:>8s}")

# Run conformal per section
print()
print("=" * 90)
print("CONFORMAL PREDICTION PER SECTION (alpha=0.10)")
print("=" * 90)
header2 = f"{'Section':<25s} {'n_cal':>6s} {'Thresh':>8s} {'ConfThr':>8s} {'Cover':>7s} {'Accept':>7s} {'Prec':>7s}"
print(header2)
print("-" * len(header2))

sweep_alphas = [0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
sweep_data = {}

for section in sorted(by_section.keys()):
    entities = by_section[section]
    valid = [e for e in entities if e["has_confidence"] and e["has_factscore"]]
    if len(valid) < 10:
        print(f"{section:<25s} {len(valid):>6d}   (too few for conformal)")
        continue

    nc = np.array([1.0 - e["prob_min"] for e in valid])
    labels = np.array([e["correct"] for e in valid])

    # Split
    rng = np.random.default_rng(42)
    n = len(valid)
    perm = rng.permutation(n)
    n_cal = n // 2

    cal_nc = nc[perm[:n_cal]]
    test_nc = nc[perm[n_cal:]]
    test_labels = labels[perm[n_cal:]]

    # Conformal quantile at alpha=0.1
    alpha = 0.1
    level = min(np.ceil((1 - alpha) * (n_cal + 1)) / n_cal, 1.0)
    threshold = float(np.quantile(cal_nc, level))

    # Test metrics
    accepted = test_nc <= threshold
    correct_mask = test_labels == 1
    n_correct = correct_mask.sum()

    coverage = float((accepted & correct_mask).sum() / n_correct) if n_correct > 0 else 0
    accept_rate = float(accepted.sum() / len(test_labels))
    n_accepted = int(accepted.sum())
    precision = float((accepted & correct_mask).sum() / n_accepted) if n_accepted > 0 else 0

    print(f"{section:<25s} {n_cal:>6d} {threshold:>8.4f} {1-threshold:>8.4f} {coverage:>7.3f} {accept_rate:>7.3f} {precision:>7.3f}")

    # Sweep
    sweep_data[section] = []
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
        sweep_data[section].append({
            "alpha": a, "threshold": thr, "coverage": cov,
            "acceptance_rate": ar, "precision": pr
        })

# Print sweep table per section
print()
print("=" * 90)
print("ALPHA SWEEP PER SECTION")
print("=" * 90)

for section in sorted(sweep_data.keys()):
    print(f"\n--- {section} ---")
    print(f"  {'Alpha':>6s} {'Thresh':>8s} {'ConfThr':>8s} {'Cover':>8s} {'Accept%':>8s} {'Prec':>8s}")
    for row in sweep_data[section]:
        print(f"  {row['alpha']:>6.2f} {row['threshold']:>8.4f} {1-row['threshold']:>8.4f} "
              f"{row['coverage']:>8.3f} {row['acceptance_rate']:>8.3f} {row['precision']:>8.3f}")

# Nonconformity distribution per section
print()
print("=" * 90)
print("NONCONFORMITY DISTRIBUTION PER SECTION")
print("=" * 90)
header3 = f"{'Section':<25s} {'Mean':>8s} {'Median':>8s} {'Std':>8s} {'Min':>8s} {'Max':>8s} {'P10':>8s} {'P90':>8s}"
print(header3)
print("-" * len(header3))

for section in sorted(by_section.keys()):
    entities = by_section[section]
    valid = [e for e in entities if e["has_confidence"] and e["has_factscore"]]
    if len(valid) < 10:
        continue
    nc = np.array([1.0 - e["prob_min"] for e in valid])
    print(f"{section:<25s} {nc.mean():>8.4f} {np.median(nc):>8.4f} {nc.std():>8.4f} "
          f"{nc.min():>8.4f} {nc.max():>8.4f} {np.quantile(nc, 0.1):>8.4f} {np.quantile(nc, 0.9):>8.4f}")
