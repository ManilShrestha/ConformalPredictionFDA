#!/usr/bin/env python3
"""RadGraph extraction pipeline: load -> extract -> evaluate -> conformal.

End-to-end pipeline that extracts entities and relations from radiology
reports using an LLM with logprobs, evaluates against physician annotations,
and runs conformal prediction for calibrated uncertainty.

Usage:
    # Full pipeline on dev split (75 reports)
    python -m radgraph.run_pipeline \
        --provider openai --model gpt-4.1-mini \
        --split dev --alpha 0.1

    # Limit to 10 reports for testing
    python -m radgraph.run_pipeline \
        --provider openai --model gpt-4.1-mini \
        --split dev --num-reports 10

    # Skip extraction, evaluate existing results
    python -m radgraph.run_pipeline \
        --skip-extraction --results-file checkpoints/radgraph/extraction_results.json \
        --split dev --alpha 0.1

    # Use together AI provider
    python -m radgraph.run_pipeline \
        --provider together --model meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8 \
        --split dev
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

from .data_loader import load_radgraph_split, get_split_stats
from .extractor import RadGraphExtractor
from .evaluator import evaluate_entities, evaluate_relations, build_confidence_labels
from .conformal import run_conformal


DEFAULT_DATA_DIR = "data/radgraph/physionet.org/files/radgraph/1.0.0"


def main():
    parser = argparse.ArgumentParser(
        description="RadGraph entity-relation extraction with conformal prediction"
    )

    # Provider / model
    parser.add_argument("--provider", type=str, default="openai",
                        choices=["openai", "together"],
                        help="LLM provider (default: openai)")
    parser.add_argument("--model", type=str, default="gpt-4.1-mini",
                        help="Model name (default: gpt-4.1-mini)")
    parser.add_argument("--api-key", type=str, default=None,
                        help="API key (defaults to OPENAI_API_KEY or TOGETHER_API_KEY env var)")

    # Data
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR,
                        help="Path to RadGraph data directory")
    parser.add_argument("--split", type=str, default="dev",
                        choices=["train", "dev", "test"],
                        help="Dataset split (default: dev)")
    parser.add_argument("--num-reports", type=int, default=None,
                        help="Limit number of reports (default: all)")
    parser.add_argument("--labeler", type=str, default="labeler_1",
                        choices=["labeler_1", "labeler_2"],
                        help="Ground truth labeler for test split (default: labeler_1)")

    # Conformal
    parser.add_argument("--alpha", type=float, default=0.1,
                        help="Target miscoverage rate (default: 0.1 = 90%% coverage)")
    parser.add_argument("--score-key", type=str, default="prob_avg",
                        choices=["prob_min", "prob_avg", "joint_prob"],
                        help="Confidence metric for conformal (default: prob_avg)")
    parser.add_argument("--match-mode", type=str, default="exact",
                        choices=["exact", "relaxed_label", "token_overlap"],
                        help="Entity matching mode (default: exact)")
    parser.add_argument("--sweep", action="store_true", default=True,
                        help="Sweep alpha values (default: True)")
    parser.add_argument("--no-sweep", action="store_false", dest="sweep")

    # Output
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (default: checkpoints/radgraph-{model}-{split})")

    # Prompt
    parser.add_argument("--n-shot", type=int, default=5,
                        help="Number of few-shot examples (0 for zero-shot, default: 5)")

    # Pipeline control
    parser.add_argument("--skip-extraction", action="store_true",
                        help="Skip extraction, load from --results-file")
    parser.add_argument("--only-extraction", action="store_true",
                        help="Run extraction only, skip evaluation and conformal")
    parser.add_argument("--results-file", type=str, default=None,
                        help="Path to existing extraction results JSON")

    args = parser.parse_args()

    # Setup output directory
    if args.output_dir is None:
        model_short = args.model.replace("/", "-").replace(".", "")
        args.output_dir = f"checkpoints/radgraph-{model_short}-{args.split}"
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 70)
    print("RadGraph Extraction Pipeline")
    print("=" * 70)
    print(f"Provider:    {args.provider}")
    print(f"Model:       {args.model}")
    print(f"Split:       {args.split}")
    print(f"Match mode:  {args.match_mode}")
    print(f"Alpha:       {args.alpha}")
    print(f"Score key:   {args.score_key}")
    print(f"N-shot:      {args.n_shot}")
    print(f"Output:      {args.output_dir}")
    print()

    pipeline_start = time.time()

    # ── Stage 1: Load data ──────────────────────────────────────────────
    print("─" * 70)
    print("Stage 1: Loading RadGraph data")
    print("─" * 70)

    filepath = os.path.join(args.data_dir, f"{args.split}.json")
    reports = load_radgraph_split(filepath, labeler=args.labeler)

    if args.num_reports:
        reports = reports[: args.num_reports]

    stats = get_split_stats(reports)
    print(f"Loaded {stats['n_reports']} reports with {stats['total_entities']} entities")
    print(f"Avg entities/report: {stats['avg_entities_per_report']}")
    print(f"Label distribution: {stats['label_counts']}")
    print(f"Relation types: {stats['relation_type_counts']}")
    print()

    # ── Stage 2: Extract ────────────────────────────────────────────────
    extraction_file = os.path.join(args.output_dir, "extraction_results.json")

    if args.skip_extraction:
        print("─" * 70)
        print("Stage 2: Loading existing extraction results")
        print("─" * 70)
        load_path = args.results_file or extraction_file
        with open(load_path) as f:
            extraction_data = json.load(f)
        extractions = extraction_data.get("results", extraction_data)
        if isinstance(extractions, dict):
            extractions = [extractions]
        print(f"Loaded {len(extractions)} extraction results from {load_path}")
        print()
    else:
        print("─" * 70)
        print("Stage 2: Extracting entities and relations")
        print("─" * 70)
        t0 = time.time()

        extractor = RadGraphExtractor(
            provider_name=args.provider,
            model=args.model,
            api_key=args.api_key,
            n_shot=args.n_shot,
        )

        checkpoint_file = os.path.join(args.output_dir, "extraction_checkpoint.json")
        extractions = extractor.extract_all(
            reports, checkpoint_file=checkpoint_file, checkpoint_interval=25
        )

        extraction_time = time.time() - t0
        n_success = sum(1 for e in extractions if not e.get("error"))
        n_errors = sum(1 for e in extractions if e.get("error"))
        total_entities = sum(len(e.get("entities", [])) for e in extractions)
        total_relations = sum(len(e.get("relations", [])) for e in extractions)

        print(f"\nExtraction complete in {extraction_time:.1f}s")
        print(f"  Success: {n_success}, Errors: {n_errors}")
        print(f"  Total entities: {total_entities}, Total relations: {total_relations}")

        # Save extraction results
        with open(extraction_file, "w") as f:
            json.dump({
                "results": extractions,
                "config": {
                    "provider": args.provider,
                    "model": args.model,
                    "split": args.split,
                    "num_reports": len(reports),
                    "match_mode": args.match_mode,
                },
                "timestamp": datetime.now().isoformat(),
                "extraction_time_s": round(extraction_time, 1),
            }, f, indent=2)
        print(f"Saved extraction results to {extraction_file}")
        print()

    if args.only_extraction:
        print("Extraction only mode — skipping evaluation and conformal.")
        return 0

    # ── Stage 3: Evaluate against ground truth ──────────────────────────
    print("─" * 70)
    print("Stage 3: Evaluating against ground truth")
    print("─" * 70)

    # Build report_id -> gold_entities lookup
    gold_lookup = {r["report_id"]: r["entities"] for r in reports}

    all_entity_results = []
    report_metrics = []

    agg_entity = {"tp": 0, "fp": 0, "fn": 0}
    agg_relation = {"tp": 0, "n_pred": 0, "n_gold": 0}

    for extraction in extractions:
        report_id = extraction["report_id"]
        if extraction.get("error"):
            continue

        gold_ents = gold_lookup.get(report_id, {})
        if not gold_ents:
            continue

        pred_ents = extraction.get("entities", [])
        pred_rels = extraction.get("relations", [])

        # Entity evaluation
        ent_metrics = evaluate_entities(pred_ents, gold_ents, match_mode=args.match_mode)

        # Relation evaluation
        rel_metrics = evaluate_relations(
            pred_rels, pred_ents, gold_ents, ent_metrics["matches"]
        )

        # Build confidence labels
        conf_labels = build_confidence_labels(pred_ents, ent_metrics["matches"])
        all_entity_results.extend(conf_labels)

        # Aggregate
        agg_entity["tp"] += ent_metrics["tp"]
        agg_entity["fp"] += ent_metrics["fp"]
        agg_entity["fn"] += ent_metrics["fn"]
        agg_relation["tp"] += rel_metrics["tp"]
        agg_relation["n_pred"] += rel_metrics["n_pred"]
        agg_relation["n_gold"] += rel_metrics["n_gold"]

        report_metrics.append({
            "report_id": report_id,
            "entity_metrics": ent_metrics,
            "relation_metrics": rel_metrics,
        })

    # Compute aggregate metrics
    tp, fp, fn = agg_entity["tp"], agg_entity["fp"], agg_entity["fn"]
    micro_p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    micro_r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0

    rtp, rn_pred, rn_gold = agg_relation["tp"], agg_relation["n_pred"], agg_relation["n_gold"]
    rel_p = rtp / rn_pred if rn_pred > 0 else 0.0
    rel_r = rtp / rn_gold if rn_gold > 0 else 0.0
    rel_f1 = 2 * rel_p * rel_r / (rel_p + rel_r) if (rel_p + rel_r) > 0 else 0.0

    print(f"\nEntity Evaluation (micro, match_mode={args.match_mode}):")
    print(f"  Precision: {micro_p:.4f}")
    print(f"  Recall:    {micro_r:.4f}")
    print(f"  F1:        {micro_f1:.4f}")
    print(f"  TP={tp}  FP={fp}  FN={fn}")

    print(f"\nRelation Evaluation (micro):")
    print(f"  Precision: {rel_p:.4f}")
    print(f"  Recall:    {rel_r:.4f}")
    print(f"  F1:        {rel_f1:.4f}")
    print(f"  TP={rtp}  Pred={rn_pred}  Gold={rn_gold}")

    n_with_confidence = sum(1 for e in all_entity_results if e.get("prob_min") is not None)
    print(f"\nEntities with confidence scores: {n_with_confidence}/{len(all_entity_results)}")

    # Save evaluation results
    eval_file = os.path.join(args.output_dir, "evaluation_results.json")
    eval_summary = {
        "entity_metrics": {
            "precision": round(micro_p, 4),
            "recall": round(micro_r, 4),
            "f1": round(micro_f1, 4),
            "tp": tp, "fp": fp, "fn": fn,
        },
        "relation_metrics": {
            "precision": round(rel_p, 4),
            "recall": round(rel_r, 4),
            "f1": round(rel_f1, 4),
            "tp": rtp, "n_pred": rn_pred, "n_gold": rn_gold,
        },
        "match_mode": args.match_mode,
        "n_reports_evaluated": len(report_metrics),
        "n_entities_total": len(all_entity_results),
        "n_entities_with_confidence": n_with_confidence,
    }
    with open(eval_file, "w") as f:
        json.dump({
            "summary": eval_summary,
            "per_report": report_metrics,
            "entity_confidence_labels": all_entity_results,
            "timestamp": datetime.now().isoformat(),
        }, f, indent=2)
    print(f"\nSaved evaluation results to {eval_file}")
    print()

    # ── Stage 4: Conformal prediction ───────────────────────────────────
    print("─" * 70)
    print("Stage 4: Conformal prediction")
    print("─" * 70)

    if n_with_confidence < 10:
        print(f"Too few entities with confidence ({n_with_confidence}). Skipping conformal.")
        return 0

    conformal_results = run_conformal(
        all_entity_results,
        alpha=args.alpha,
        score_key=args.score_key,
        sweep=args.sweep,
    )

    if "error" in conformal_results:
        print(f"Conformal error: {conformal_results['error']}")
        return 1

    print(f"\nAlpha = {args.alpha}")
    print(f"Threshold (nonconformity): {conformal_results['threshold']:.4f}")
    print(f"Confidence threshold:      {conformal_results['confidence_threshold']:.4f}")

    test_m = conformal_results["test_metrics"]
    print(f"\nTest-set metrics:")
    print(f"  Coverage:        {test_m['coverage']:.4f}")
    print(f"  Acceptance rate: {test_m['acceptance_rate']:.4f}")
    print(f"  Precision:       {test_m['precision']:.4f}")
    print(f"  False omission:  {test_m['false_omission_rate']:.4f}")

    if conformal_results.get("sweep_results"):
        print(f"\n{'Alpha':>6} {'Threshold':>10} {'Coverage':>10} {'Accept%':>10} {'Precision':>10} {'FalseOmit':>10}")
        print("-" * 66)
        for sr in conformal_results["sweep_results"]:
            print(f"{sr['alpha']:>6.2f} {sr['threshold']:>10.4f} {sr['coverage']:>10.4f} "
                  f"{sr['acceptance_rate']:>10.4f} {sr['precision']:>10.4f} "
                  f"{sr['false_omission_rate']:>10.4f}")

    if conformal_results.get("per_label"):
        print(f"\nPer-label conformal (alpha={args.alpha}):")
        for label, lm in conformal_results["per_label"].items():
            if "error" in lm:
                print(f"  {label}: n={lm['n']} ({lm['error']})")
            else:
                print(f"  {label}: n={lm['n']} threshold={lm['threshold']:.4f} "
                      f"coverage={lm['coverage']:.4f} precision={lm['precision']:.4f}")

    # Save conformal results
    conformal_file = os.path.join(args.output_dir, "conformal_results.json")
    with open(conformal_file, "w") as f:
        json.dump({
            "conformal_metadata": conformal_results,
            "entity_results": all_entity_results,
            "evaluation_summary": eval_summary,
            "config": {
                "provider": args.provider,
                "model": args.model,
                "split": args.split,
                "alpha": args.alpha,
                "score_key": args.score_key,
                "match_mode": args.match_mode,
            },
            "timestamp": datetime.now().isoformat(),
        }, f, indent=2)
    print(f"\nSaved conformal results to {conformal_file}")

    # Pipeline summary
    total_time = time.time() - pipeline_start
    print()
    print("=" * 70)
    print(f"Pipeline complete in {total_time:.1f}s")
    print(f"Output directory: {args.output_dir}")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
