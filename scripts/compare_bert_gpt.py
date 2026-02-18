#!/usr/bin/env python3
"""Compare BERT NER vs GPT-4.1-mini entity extraction results.

Computes entity-level precision/recall, confidence calibration comparison,
and generates side-by-side plots.

Usage:
    python scripts/compare_bert_gpt.py \
        --gpt-files checkpoints/gpt-4.1-mini/extraction_results_*_with_factscore.json \
                    checkpoints/gpt-4.1-mini-sections2/extraction_results_*_with_factscore.json \
        --bert-file checkpoints/bert-ner-biomedical/extraction_results_*_with_factscore.json \
        --sections indications_and_usage adverse_reactions
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


def normalize(text: str) -> str:
    """Normalize entity text for matching."""
    return text.lower().strip().strip('"').strip("'")


def jaccard_tokens(a: str, b: str) -> float:
    """Token-level Jaccard similarity."""
    a_tokens = set(normalize(a).split())
    b_tokens = set(normalize(b).split())
    if not a_tokens or not b_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)


def is_submatch(a: str, b: str) -> bool:
    """Check if one string contains the other."""
    na, nb = normalize(a), normalize(b)
    return na in nb or nb in na


def match_entities(gpt_names: list, bert_names: list, threshold: float = 0.5):
    """Match BERT entities to GPT entities using fuzzy matching.

    Returns:
        matched_pairs: list of (gpt_name, bert_name)
        gpt_only: list of unmatched GPT entities
        bert_only: list of unmatched BERT entities
    """
    matched_pairs = []
    used_gpt = set()
    used_bert = set()

    # First pass: exact or substring matches
    for bi, bn in enumerate(bert_names):
        for gi, gn in enumerate(gpt_names):
            if gi in used_gpt:
                continue
            if normalize(bn) == normalize(gn) or is_submatch(bn, gn):
                matched_pairs.append((gn, bn))
                used_gpt.add(gi)
                used_bert.add(bi)
                break

    # Second pass: Jaccard similarity
    for bi, bn in enumerate(bert_names):
        if bi in used_bert:
            continue
        best_score = 0
        best_gi = -1
        for gi, gn in enumerate(gpt_names):
            if gi in used_gpt:
                continue
            score = jaccard_tokens(bn, gn)
            if score > best_score:
                best_score = score
                best_gi = gi
        if best_score >= threshold and best_gi >= 0:
            matched_pairs.append((gpt_names[best_gi], bn))
            used_gpt.add(best_gi)
            used_bert.add(bi)

    gpt_only = [gpt_names[i] for i in range(len(gpt_names)) if i not in used_gpt]
    bert_only = [bert_names[i] for i in range(len(bert_names)) if i not in used_bert]

    return matched_pairs, gpt_only, bert_only


def load_results(paths: list) -> list:
    """Load and merge results from one or more JSON files."""
    all_results = []
    for path in paths:
        with open(path) as f:
            data = json.load(f)
        results = data.get("results", [])
        all_results.extend(results)
    return all_results


def get_entity_name(entity: dict, section: str) -> str:
    """Get entity name based on section type."""
    if section == "indications_and_usage":
        return entity.get("condition", "")
    elif section == "adverse_reactions":
        return entity.get("event", "")
    return ""


def get_prob_min(entity: dict) -> float:
    """Get prob_min from confidence dict."""
    conf = entity.get("confidence")
    if isinstance(conf, dict):
        return conf.get("prob_min")
    elif isinstance(conf, (int, float)):
        return conf
    return None


def main():
    parser = argparse.ArgumentParser(description="Compare BERT vs GPT extraction")
    parser.add_argument("--gpt-files", nargs="+", required=True, help="GPT result file(s)")
    parser.add_argument("--bert-file", required=True, help="BERT result file")
    parser.add_argument("--sections", nargs="+",
                        default=["indications_and_usage", "adverse_reactions"])
    parser.add_argument("--output-dir", default="plots/bert_vs_gpt")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load results
    gpt_results = load_results(args.gpt_files)
    bert_results = load_results([args.bert_file])

    print("=" * 80)
    print("BERT NER vs GPT-4.1-mini: Entity Extraction Comparison")
    print("=" * 80)

    # Group by (drug_id, section)
    gpt_by_key = defaultdict(list)
    bert_by_key = defaultdict(list)

    for r in gpt_results:
        sec = r.get("section", "")
        if sec in args.sections:
            key = (r.get("drug_id", ""), sec)
            gpt_by_key[key].extend(r.get("entities", []))

    for r in bert_results:
        sec = r.get("section", "")
        if sec in args.sections:
            key = (r.get("drug_id", ""), sec)
            bert_by_key[key].extend(r.get("entities", []))

    # Per-section comparison
    for section in args.sections:
        print(f"\n{'='*60}")
        print(f"Section: {section}")
        print(f"{'='*60}")

        total_gpt = 0
        total_bert = 0
        total_matched = 0
        total_gpt_only = 0
        total_bert_only = 0

        # Collect all entities for calibration
        all_gpt_entities = []
        all_bert_entities = []

        drug_ids = set()
        for key in list(gpt_by_key.keys()) + list(bert_by_key.keys()):
            if key[1] == section:
                drug_ids.add(key[0])

        for drug_id in drug_ids:
            key = (drug_id, section)
            gpt_ents = gpt_by_key.get(key, [])
            bert_ents = bert_by_key.get(key, [])

            gpt_names = [get_entity_name(e, section) for e in gpt_ents if get_entity_name(e, section)]
            bert_names = [get_entity_name(e, section) for e in bert_ents if get_entity_name(e, section)]

            matched, gpt_only, bert_only = match_entities(gpt_names, bert_names)

            total_gpt += len(gpt_names)
            total_bert += len(bert_names)
            total_matched += len(matched)
            total_gpt_only += len(gpt_only)
            total_bert_only += len(bert_only)

            all_gpt_entities.extend(gpt_ents)
            all_bert_entities.extend(bert_ents)

        # Precision/Recall
        precision = total_matched / total_bert if total_bert > 0 else 0
        recall = total_matched / total_gpt if total_gpt > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        print(f"GPT entities:     {total_gpt}")
        print(f"BERT entities:    {total_bert}")
        print(f"Matched:          {total_matched}")
        print(f"GPT-only:         {total_gpt_only}")
        print(f"BERT-only:        {total_bert_only}")
        print(f"Precision (BERT): {precision:.3f}")
        print(f"Recall (vs GPT):  {recall:.3f}")
        print(f"F1:               {f1:.3f}")

        # FactScore comparison (if available)
        gpt_fs = [e.get("factscore") for e in all_gpt_entities if e.get("factscore") is not None]
        bert_fs = [e.get("factscore") for e in all_bert_entities if e.get("factscore") is not None]

        if gpt_fs:
            gpt_verified = sum(1 for s in gpt_fs if s >= 3) / len(gpt_fs)
            print(f"\nGPT FactScore:    {gpt_verified:.1%} verified (n={len(gpt_fs)})")
            gpt_dist = {0: 0, 1: 0, 2: 0, 3: 0}
            for s in gpt_fs:
                gpt_dist[s] = gpt_dist.get(s, 0) + 1
            print(f"  Distribution:   {gpt_dist}")

        if bert_fs:
            bert_verified = sum(1 for s in bert_fs if s >= 3) / len(bert_fs)
            print(f"BERT FactScore:   {bert_verified:.1%} verified (n={len(bert_fs)})")
            bert_dist = {0: 0, 1: 0, 2: 0, 3: 0}
            for s in bert_fs:
                bert_dist[s] = bert_dist.get(s, 0) + 1
            print(f"  Distribution:   {bert_dist}")

        # Confidence distribution
        gpt_confs = [get_prob_min(e) for e in all_gpt_entities if get_prob_min(e) is not None]
        bert_confs = [get_prob_min(e) for e in all_bert_entities if get_prob_min(e) is not None]

        if gpt_confs:
            print(f"\nGPT confidence:   mean={np.mean(gpt_confs):.4f}, "
                  f"median={np.median(gpt_confs):.4f}, "
                  f"min={np.min(gpt_confs):.4f}")
        if bert_confs:
            print(f"BERT confidence:  mean={np.mean(bert_confs):.4f}, "
                  f"median={np.median(bert_confs):.4f}, "
                  f"min={np.min(bert_confs):.4f}")

    # === PLOTS ===
    print(f"\n{'='*60}")
    print("Generating plots...")
    print(f"{'='*60}")

    # Plot 1: Side-by-side calibration curves
    bins = [0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99, 0.995, 1.001]

    fig, axes = plt.subplots(1, len(args.sections), figsize=(7 * len(args.sections), 6))
    if len(args.sections) == 1:
        axes = [axes]

    for ax, section in zip(axes, args.sections):
        for model_name, results, color in [
            ("GPT-4.1-mini", gpt_results, "#2E86AB"),
            ("BERT NER", bert_results, "#C73E1D"),
        ]:
            ents = []
            for r in results:
                if r.get("section") != section:
                    continue
                for e in r.get("entities", []):
                    pm = get_prob_min(e)
                    fs = e.get("factscore")
                    if pm is not None and fs is not None:
                        ents.append({"prob_min": pm, "factscore": fs})

            if not ents:
                continue

            predicted = []
            actual = []
            counts = []
            for i in range(len(bins) - 1):
                low, high = bins[i], bins[i + 1]
                bin_ents = [e for e in ents if low <= e["prob_min"] < high]
                if len(bin_ents) < 2:
                    continue
                correct = sum(1 for e in bin_ents if e["factscore"] >= 3)
                predicted.append((low + high) / 2)
                actual.append(correct / len(bin_ents))
                counts.append(len(bin_ents))

            n_total = len(ents)
            n_correct = sum(1 for e in ents if e["factscore"] >= 3)
            accuracy = n_correct / n_total if n_total else 0

            # ECE
            ece = 0.0
            total_count = 0
            for i in range(len(bins) - 1):
                low, high = bins[i], bins[i + 1]
                bin_ents = [e for e in ents if low <= e["prob_min"] < high]
                if not bin_ents:
                    continue
                correct = sum(1 for e in bin_ents if e["factscore"] >= 3)
                bin_acc = correct / len(bin_ents)
                midpoint = (low + high) / 2
                ece += abs(bin_acc - midpoint) * len(bin_ents)
                total_count += len(bin_ents)
            if total_count > 0:
                ece /= total_count

            label = f"{model_name} (n={n_total}, acc={accuracy:.1%}, ECE={ece:.3f})"
            if predicted:
                ax.plot(predicted, actual, "o-", color=color, label=label,
                        linewidth=2, markersize=8, markeredgecolor="white", markeredgewidth=1)

        ax.plot([0, 1], [0, 1], "k--", linewidth=2, alpha=0.3, label="Perfect")
        ax.set_xlabel("Predicted Confidence (prob_min)", fontsize=11)
        ax.set_ylabel("Actual Accuracy (factscore >= 3)", fontsize=11)
        nice_name = section.replace("_", " ").title()
        ax.set_title(nice_name, fontsize=13, fontweight="bold")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.set_aspect("equal")

    fig.suptitle("Calibration: BERT NER vs GPT-4.1-mini", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    outpath = os.path.join(args.output_dir, "calibration_comparison.png")
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    print(f"Saved: {outpath}")
    plt.close()

    # Plot 2: Entity count + verification comparison (bar chart)
    fig, axes = plt.subplots(1, len(args.sections), figsize=(7 * len(args.sections), 5))
    if len(args.sections) == 1:
        axes = [axes]

    for ax, section in zip(axes, args.sections):
        models = []
        verified_counts = []
        unverified_counts = []
        total_counts = []

        for model_name, results in [("GPT-4.1-mini", gpt_results), ("BERT NER", bert_results)]:
            ents = []
            for r in results:
                if r.get("section") != section:
                    continue
                ents.extend(r.get("entities", []))

            scored = [e for e in ents if e.get("factscore") is not None]
            verified = sum(1 for e in scored if e["factscore"] >= 3)
            unverified = len(scored) - verified

            models.append(model_name)
            verified_counts.append(verified)
            unverified_counts.append(unverified)
            total_counts.append(len(scored))

        x = np.arange(len(models))
        width = 0.5
        bars1 = ax.bar(x, verified_counts, width, label="Verified (FS>=3)", color="steelblue")
        bars2 = ax.bar(x, unverified_counts, width, bottom=verified_counts,
                       label="Not Verified (FS<3)", color="salmon")

        for i, (v, t) in enumerate(zip(verified_counts, total_counts)):
            if t > 0:
                pct = v / t * 100
                ax.text(i, t + 50, f"{pct:.0f}%\n(n={t})", ha="center", fontsize=9)

        ax.set_xticks(x)
        ax.set_xticklabels(models)
        nice_name = section.replace("_", " ").title()
        ax.set_title(nice_name, fontsize=13, fontweight="bold")
        ax.set_ylabel("Entity Count")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis="y")

    fig.suptitle("Entity Extraction: BERT NER vs GPT-4.1-mini", fontsize=14, fontweight="bold")
    plt.tight_layout()
    outpath = os.path.join(args.output_dir, "entity_comparison.png")
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    print(f"Saved: {outpath}")
    plt.close()

    # Plot 3: Confidence distribution comparison (histogram)
    fig, axes = plt.subplots(1, len(args.sections), figsize=(7 * len(args.sections), 5))
    if len(args.sections) == 1:
        axes = [axes]

    for ax, section in zip(axes, args.sections):
        for model_name, results, color in [
            ("GPT-4.1-mini", gpt_results, "#2E86AB"),
            ("BERT NER", bert_results, "#C73E1D"),
        ]:
            confs = []
            for r in results:
                if r.get("section") != section:
                    continue
                for e in r.get("entities", []):
                    pm = get_prob_min(e)
                    if pm is not None:
                        confs.append(pm)

            if confs:
                ax.hist(confs, bins=50, alpha=0.5, color=color,
                        label=f"{model_name} (n={len(confs)})", density=True)

        nice_name = section.replace("_", " ").title()
        ax.set_title(nice_name, fontsize=13, fontweight="bold")
        ax.set_xlabel("prob_min")
        ax.set_ylabel("Density")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Confidence Distribution: BERT NER vs GPT-4.1-mini",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    outpath = os.path.join(args.output_dir, "confidence_distribution.png")
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    print(f"Saved: {outpath}")
    plt.close()

    print(f"\nAll plots saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
