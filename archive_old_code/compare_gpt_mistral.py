#!/usr/bin/env python3
"""
Compare GPT-5.1 vs Mistral-Small extraction results.
Analyzes JSON quality, entity counts, grounding rates, and confidence scores.
"""

import json
import sys
from collections import defaultdict

def load_results(filepath):
    """Load extraction results from JSON file."""
    with open(filepath) as f:
        data = json.load(f)
    return data.get('results', [])

def analyze_results(results, model_name):
    """Compute statistics for extraction results."""
    print(f"\n{'=' * 80}")
    print(f"{model_name} Analysis")
    print('=' * 80)

    # Overall stats
    total = len(results)
    grounded = sum(1 for r in results if r.get('grounded'))
    grounding_rate = 100 * grounded / total if total > 0 else 0

    print(f"\nTotal entities: {total}")
    print(f"Grounded: {grounded} ({grounding_rate:.1f}%)")

    # Confidence stats
    confidences = [r['confidence']['prob_avg'] for r in results if r.get('confidence')]
    if confidences:
        print(f"\nConfidence (prob_avg):")
        print(f"  Mean: {sum(confidences)/len(confidences):.4f}")
        print(f"  Min:  {min(confidences):.4f}")
        print(f"  Max:  {max(confidences):.4f}")

    # Per-section breakdown
    print(f"\nBy Section:")
    print(f"{'Section':<35s} {'Entities':>10s} {'Grounded':>10s} {'Rate':>8s} {'Avg Conf':>10s}")
    print('-' * 80)

    sections = ['indications_and_usage', 'adverse_reactions', 'drug_interactions',
                'contraindications', 'dosage_and_administration', 'warnings_and_precautions']

    section_stats = {}
    for section in sections:
        section_results = [r for r in results if r.get('section') == section]
        if not section_results:
            continue

        section_grounded = sum(1 for r in section_results if r['grounded'])
        section_rate = 100 * section_grounded / len(section_results) if section_results else 0

        section_confs = [r['confidence']['prob_avg'] for r in section_results if r.get('confidence')]
        avg_conf = sum(section_confs) / len(section_confs) if section_confs else 0

        print(f"{section:<35s} {len(section_results):>10d} {section_grounded:>10d} {section_rate:>7.1f}% {avg_conf:>10.4f}")

        section_stats[section] = {
            'count': len(section_results),
            'grounded': section_grounded,
            'rate': section_rate,
            'avg_conf': avg_conf
        }

    return {
        'total': total,
        'grounded': grounded,
        'grounding_rate': grounding_rate,
        'confidences': confidences,
        'section_stats': section_stats
    }

def compare_json_quality(gpt_results, mistral_results):
    """Compare JSON structure quality between models."""
    print(f"\n{'=' * 80}")
    print("JSON Quality Comparison")
    print('=' * 80)

    # Check for entities with missing fields
    gpt_missing = sum(1 for r in gpt_results if not r.get('name') or not r.get('type'))
    mistral_missing = sum(1 for r in mistral_results if not r.get('name') or not r.get('type'))

    print(f"\nEntities with missing fields:")
    print(f"  GPT-5.1:       {gpt_missing} / {len(gpt_results)} ({100*gpt_missing/len(gpt_results) if gpt_results else 0:.2f}%)")
    print(f"  Mistral-Small: {mistral_missing} / {len(mistral_results)} ({100*mistral_missing/len(mistral_results) if mistral_results else 0:.2f}%)")

    # Check for entities with confidence scores
    gpt_with_conf = sum(1 for r in gpt_results if r.get('confidence'))
    mistral_with_conf = sum(1 for r in mistral_results if r.get('confidence'))

    print(f"\nEntities with confidence scores:")
    print(f"  GPT-5.1:       {gpt_with_conf} / {len(gpt_results)} ({100*gpt_with_conf/len(gpt_results) if gpt_results else 0:.1f}%)")
    print(f"  Mistral-Small: {mistral_with_conf} / {len(mistral_results)} ({100*mistral_with_conf/len(mistral_results) if mistral_results else 0:.1f}%)")

    # Check entity types
    print(f"\nEntity Type Distribution:")

    gpt_types = defaultdict(int)
    for r in gpt_results:
        gpt_types[r.get('type', 'unknown')] += 1

    mistral_types = defaultdict(int)
    for r in mistral_results:
        mistral_types[r.get('type', 'unknown')] += 1

    all_types = sorted(set(list(gpt_types.keys()) + list(mistral_types.keys())))

    print(f"\n{'Type':<30s} {'GPT-5.1':>15s} {'Mistral-Small':>15s}")
    print('-' * 65)
    for typ in all_types:
        print(f"{typ:<30s} {gpt_types[typ]:>15d} {mistral_types[typ]:>15d}")

def compare_overlap(gpt_results, mistral_results):
    """Compare entity overlap between models."""
    print(f"\n{'=' * 80}")
    print("Entity Overlap Analysis")
    print('=' * 80)

    # Group by drug and section
    def group_entities(results):
        grouped = defaultdict(lambda: defaultdict(set))
        for r in results:
            drug = r.get('drug_id', 'unknown')
            section = r.get('section', 'unknown')
            name = r.get('name', '').lower().strip()
            if name:
                grouped[drug][section].add(name)
        return grouped

    gpt_grouped = group_entities(gpt_results)
    mistral_grouped = group_entities(mistral_results)

    # Compute overlap statistics
    all_drugs = sorted(set(list(gpt_grouped.keys()) + list(mistral_grouped.keys())))

    overlaps = []
    gpt_only_counts = []
    mistral_only_counts = []

    for drug in all_drugs:
        for section in ['adverse_reactions', 'indications_and_usage', 'drug_interactions', 'contraindications']:
            gpt_set = gpt_grouped[drug].get(section, set())
            mistral_set = mistral_grouped[drug].get(section, set())

            if not gpt_set and not mistral_set:
                continue

            overlap = len(gpt_set & mistral_set)
            gpt_only = len(gpt_set - mistral_set)
            mistral_only = len(mistral_set - gpt_set)
            total = len(gpt_set | mistral_set)

            if total > 0:
                overlaps.append(overlap / total)
                gpt_only_counts.append(gpt_only)
                mistral_only_counts.append(mistral_only)

    if overlaps:
        print(f"\nEntity Name Overlap (Jaccard similarity):")
        print(f"  Mean overlap: {100*sum(overlaps)/len(overlaps):.1f}%")
        print(f"  Median overlap: {100*sorted(overlaps)[len(overlaps)//2]:.1f}%")

        print(f"\nUnique entities per model:")
        print(f"  GPT-5.1 only:       {sum(gpt_only_counts)} entities (avg {sum(gpt_only_counts)/len(gpt_only_counts):.1f} per section)")
        print(f"  Mistral-Small only: {sum(mistral_only_counts)} entities (avg {sum(mistral_only_counts)/len(mistral_only_counts):.1f} per section)")

def main():
    if len(sys.argv) < 3:
        print("Usage: python compare_gpt_mistral.py <gpt_results.json> <mistral_results.json>")
        sys.exit(1)

    gpt_file = sys.argv[1]
    mistral_file = sys.argv[2]

    print("Loading results...")
    gpt_results = load_results(gpt_file)
    mistral_results = load_results(mistral_file)

    print(f"\nLoaded:")
    print(f"  GPT-5.1:       {len(gpt_results)} entities from {gpt_file}")
    print(f"  Mistral-Small: {len(mistral_results)} entities from {mistral_file}")

    # Analyze each model
    gpt_stats = analyze_results(gpt_results, "GPT-5.1 (gpt-5.1-preview via OpenAI Batch)")
    mistral_stats = analyze_results(mistral_results, "Mistral-Small-24B (via Together AI)")

    # Compare JSON quality
    compare_json_quality(gpt_results, mistral_results)

    # Compare overlap
    compare_overlap(gpt_results, mistral_results)

    # Summary
    print(f"\n{'=' * 80}")
    print("SUMMARY")
    print('=' * 80)

    print(f"\nEntity Counts:")
    print(f"  GPT-5.1:       {gpt_stats['total']:>6d} entities")
    print(f"  Mistral-Small: {mistral_stats['total']:>6d} entities")
    print(f"  Difference:    {mistral_stats['total'] - gpt_stats['total']:>6d} ({100*(mistral_stats['total'] - gpt_stats['total'])/gpt_stats['total']:+.1f}%)")

    print(f"\nGrounding Rates:")
    print(f"  GPT-5.1:       {gpt_stats['grounding_rate']:.1f}%")
    print(f"  Mistral-Small: {mistral_stats['grounding_rate']:.1f}%")

    if gpt_stats['confidences'] and mistral_stats['confidences']:
        gpt_conf = sum(gpt_stats['confidences']) / len(gpt_stats['confidences'])
        mistral_conf = sum(mistral_stats['confidences']) / len(mistral_stats['confidences'])
        print(f"\nAverage Confidence:")
        print(f"  GPT-5.1:       {gpt_conf:.4f}")
        print(f"  Mistral-Small: {mistral_conf:.4f}")

    print(f"\n{'=' * 80}")
    print("✅ Comparison complete!")

if __name__ == "__main__":
    main()
