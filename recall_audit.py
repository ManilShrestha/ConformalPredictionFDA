"""
Recall Audit Tool: Measure extraction recall on a sample of drugs

This script helps manually audit recall by:
1. Showing source text for a drug
2. Showing extracted entities
3. Prompting user to count entities in source
4. Calculating recall statistics

Usage:
    python recall_audit.py --num-samples 5
"""

import argparse
import json
import random
from pathlib import Path


def load_data():
    """Load source data and extraction results."""
    with open('asthma_indicated.json') as f:
        source_data = json.load(f)

    with open('checkpoints/extraction_results_with_factscore.json') as f:
        extracted_data = json.load(f)

    with open('checkpoints/drug_metadata.json') as f:
        drug_meta = json.load(f)

    return source_data, extracted_data, drug_meta


def find_drug_in_source(source_data, drug_id):
    """Find a drug by ID in source data."""
    # Source results can be list or dict
    results = source_data.get('results', [])

    if isinstance(results, list):
        for drug in results:
            # Check various ID fields
            if (drug.get('set_id') == drug_id or
                drug.get('id') == drug_id or
                str(drug.get('set_id', '')).startswith(drug_id[:20])):
                return drug
    elif isinstance(results, dict):
        return results.get(drug_id)

    return None


def extract_section_text(drug_data, section):
    """Extract text from a section."""
    text = drug_data.get(section, [])
    if isinstance(text, list):
        return '\n\n'.join(text)
    return text


def get_extracted_entities(extracted_data, drug_id, section):
    """Get all entities extracted for a drug/section."""
    return [
        e for e in extracted_data['results']
        if e['drug_id'] == drug_id and e['section'] == section
    ]


def audit_drug_section(drug_id, drug_name, section, source_data, extracted_data):
    """Audit recall for one drug/section."""
    print("\n" + "="*80)
    print(f"DRUG: {drug_name}")
    print(f"SECTION: {section}")
    print("="*80)

    # Get source text
    drug_data = find_drug_in_source(source_data, drug_id)
    if not drug_data:
        print(f"❌ Could not find drug {drug_id} in source data")
        return None

    section_text = extract_section_text(drug_data, section)
    if not section_text:
        print(f"⚠️  No {section} section found")
        return None

    # Get extracted entities
    extracted = get_extracted_entities(extracted_data, drug_id, section)

    # Show source text
    print(f"\n--- SOURCE TEXT ({len(section_text)} characters) ---")
    print(section_text[:2000])
    if len(section_text) > 2000:
        print(f"\n... [{len(section_text) - 2000} more characters] ...")

    # Show extracted entities
    print(f"\n--- EXTRACTED ENTITIES ({len(extracted)} total) ---")
    for e in sorted(extracted, key=lambda x: x['name']):
        conf = e['confidence']['joint_prob']
        fs = e.get('factscore', '?')
        print(f"  • {e['name']:40s} [conf: {conf:.4f}, FS: {fs}]")

    # Manual count prompt
    print("\n" + "-"*80)
    print("MANUAL AUDIT:")
    print("Please count ALL entities of this type in the source text above.")
    print(f"(For {section}, count: ", end="")

    section_descriptions = {
        'indications_and_usage': 'medical conditions treated',
        'adverse_reactions': 'adverse events/side effects',
        'drug_interactions': 'interacting drugs or drug classes',
        'contraindications': 'conditions/situations contraindicated',
    }
    print(section_descriptions.get(section, 'relevant entities') + ")")

    try:
        manual_count = int(input("\nHow many entities did you count in the source? "))
    except (ValueError, KeyboardInterrupt):
        print("\n⏭️  Skipping this drug/section")
        return None

    # Calculate recall
    recall = len(extracted) / manual_count if manual_count > 0 else 0

    result = {
        'drug_id': drug_id,
        'drug_name': drug_name,
        'section': section,
        'manual_count': manual_count,
        'extracted_count': len(extracted),
        'recall': recall,
    }

    print(f"\n📊 RECALL: {len(extracted)}/{manual_count} = {100*recall:.1f}%")

    if recall < 0.8:
        print(f"⚠️  LOW RECALL - potential gleaning candidate")
    elif recall >= 1.0:
        print(f"✅ PERFECT RECALL")
    else:
        print(f"✅ GOOD RECALL")

    return result


def main():
    parser = argparse.ArgumentParser(description='Manual recall audit tool')
    parser.add_argument('--num-samples', type=int, default=5,
                        help='Number of drug/section pairs to audit')
    parser.add_argument('--section', type=str, default=None,
                        help='Specific section to audit (default: all)')
    parser.add_argument('--output', type=str, default='recall_audit_results.json',
                        help='Output file for results')

    args = parser.parse_args()

    # Load data
    print("Loading data...")
    source_data, extracted_data, drug_meta = load_data()

    # Get list of processed drugs
    drug_ids = list(drug_meta.keys())
    print(f"Found {len(drug_ids)} processed drugs")

    # Sections to audit
    sections = ['indications_and_usage', 'adverse_reactions',
                'drug_interactions', 'contraindications']
    if args.section:
        sections = [args.section]

    # Sample drugs and sections
    samples = []
    for _ in range(args.num_samples):
        drug_id = random.choice(drug_ids)
        section = random.choice(sections)
        samples.append((drug_id, section))

    # Perform audits
    results = []
    for drug_id, section in samples:
        drug_name = drug_meta[drug_id]['drug_name']
        result = audit_drug_section(drug_id, drug_name, section,
                                    source_data, extracted_data)
        if result:
            results.append(result)

    # Summary
    if results:
        print("\n" + "="*80)
        print("SUMMARY")
        print("="*80)

        avg_recall = sum(r['recall'] for r in results) / len(results)
        print(f"\nAudited {len(results)} drug/section pairs")
        print(f"Average recall: {100*avg_recall:.1f}%")

        by_section = {}
        for r in results:
            sec = r['section']
            if sec not in by_section:
                by_section[sec] = []
            by_section[sec].append(r['recall'])

        print("\nRecall by section:")
        for sec, recalls in by_section.items():
            avg = sum(recalls) / len(recalls)
            print(f"  {sec}: {100*avg:.1f}% (n={len(recalls)})")

        # Save results
        with open(args.output, 'w') as f:
            json.dump({
                'audits': results,
                'summary': {
                    'total_audits': len(results),
                    'average_recall': avg_recall,
                    'by_section': {
                        sec: sum(recalls) / len(recalls)
                        for sec, recalls in by_section.items()
                    }
                }
            }, f, indent=2)

        print(f"\n💾 Results saved to: {args.output}")

        # Recommendation
        print("\n" + "="*80)
        print("RECOMMENDATION")
        print("="*80)
        if avg_recall >= 0.9:
            print("✅ Recall is excellent (≥90%). Gleaning is likely NOT needed.")
        elif avg_recall >= 0.8:
            print("⚠️  Recall is good (80-90%). Consider targeted gleaning for complex drugs.")
        else:
            print("❌ Recall is low (<80%). Implement gleaning or improve prompts.")
    else:
        print("\n⚠️  No audits completed")


if __name__ == '__main__':
    main()
