"""
Automated Recall Estimation using LLM-as-a-Judge

This script uses an LLM to:
1. Count total entities in source text (exhaustive extraction)
2. Compare to actual extracted entities
3. Estimate recall without manual counting

Usage:
    python estimate_recall.py --num-drugs 5
"""

import argparse
import json
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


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
    results = source_data.get('results', [])

    if isinstance(results, list):
        for drug in results:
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


EXHAUSTIVE_EXTRACTION_PROMPTS = {
    'indications_and_usage': """
Read the following FDA drug label section and count EVERY medical condition mentioned.

Count:
- Primary indications
- Secondary indications
- Related conditions mentioned
- Conditions in phrases like "associated with X"

Return JSON:
{
  "total_count": <number>,
  "entities": ["condition1", "condition2", ...]
}
""",

    'adverse_reactions': """
Read the following FDA drug label section and count EVERY adverse event/side effect mentioned.

Count:
- Events in tables (with or without frequencies)
- Events in narrative text
- Rare events
- Events mentioned in any context

Return JSON:
{
  "total_count": <number>,
  "entities": ["event1", "event2", ...]
}
""",

    'drug_interactions': """
Read the following FDA drug label section and count EVERY drug or drug class mentioned.

Count:
- Specific drug names
- Drug classes
- Both contraindicated and cautioned interactions

Return JSON:
{
  "total_count": <number>,
  "entities": ["drug1", "drug2", ...]
}
""",

    'contraindications': """
Read the following FDA drug label section and count EVERY contraindication mentioned.

Count:
- Medical conditions
- Patient situations
- Both absolute and relative contraindications

Return JSON:
{
  "total_count": <number>,
  "entities": ["contraindication1", "contraindication2", ...]
}
""",
}


def exhaustive_extraction(client, section, text):
    """Use LLM to exhaustively extract all entities from source text."""
    prompt = EXHAUSTIVE_EXTRACTION_PROMPTS.get(section, "")
    if not prompt:
        return None

    messages = [
        {"role": "system", "content": "You are a medical information extraction system. Return valid JSON only."},
        {"role": "user", "content": f"{prompt}\n\n---\n\nSource text:\n{text}"}
    ]

    response = client.chat.completions.create(
        model="gpt-4o-mini",  # Cheaper model for counting
        messages=messages,
        response_format={"type": "json_object"},
        temperature=0,
    )

    result = json.loads(response.choices[0].message.content)
    return result


def estimate_recall_for_drug(client, drug_id, drug_name, section, source_data, extracted_data):
    """Estimate recall for one drug/section using LLM-as-a-judge."""
    # Get source text
    drug_data = find_drug_in_source(source_data, drug_id)
    if not drug_data:
        return None

    section_text = extract_section_text(drug_data, section)
    if not section_text or len(section_text) < 50:
        return None

    # Get what was actually extracted
    extracted = get_extracted_entities(extracted_data, drug_id, section)
    extracted_names = [e['name'] for e in extracted]

    # Use LLM to count all entities in source
    print(f"\n🔍 {drug_name} - {section}")
    print(f"   Performing exhaustive extraction...")

    exhaustive_result = exhaustive_extraction(client, section, section_text)
    if not exhaustive_result:
        return None

    total_in_source = exhaustive_result['total_count']
    source_entities = exhaustive_result['entities']

    # Calculate recall
    recall = len(extracted) / total_in_source if total_in_source > 0 else 0

    print(f"   Source entities (LLM count): {total_in_source}")
    print(f"   Extracted entities: {len(extracted)}")
    print(f"   Estimated recall: {100*recall:.1f}%")

    # Check for missed entities
    extracted_set = set(e.lower() for e in extracted_names)
    source_set = set(e.lower() for e in source_entities)
    missed = source_set - extracted_set

    if missed and len(missed) <= 5:
        print(f"   Potentially missed: {', '.join(list(missed)[:5])}")

    return {
        'drug_id': drug_id,
        'drug_name': drug_name,
        'section': section,
        'source_count_llm': total_in_source,
        'extracted_count': len(extracted),
        'recall_estimate': recall,
        'source_entities': source_entities,
        'extracted_entities': extracted_names,
        'potentially_missed': list(missed)[:10],
    }


def main():
    parser = argparse.ArgumentParser(description='Automated recall estimation')
    parser.add_argument('--num-drugs', type=int, default=5,
                        help='Number of drugs to analyze (from the 10 processed)')
    parser.add_argument('--section', type=str, default=None,
                        help='Specific section to analyze')
    parser.add_argument('--output', type=str, default='recall_estimates.json',
                        help='Output file for results')

    args = parser.parse_args()

    # Initialize OpenAI client
    client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

    # Load data
    print("Loading data...")
    source_data, extracted_data, drug_meta = load_data()

    # Get list of processed drugs
    drug_ids = list(drug_meta.keys())[:args.num_drugs]
    print(f"Analyzing {len(drug_ids)} drugs")

    # Sections to analyze
    sections = ['indications_and_usage', 'adverse_reactions',
                'drug_interactions', 'contraindications']
    if args.section:
        sections = [args.section]

    # Estimate recall for each drug/section
    results = []
    for drug_id in drug_ids:
        drug_name = drug_meta[drug_id]['drug_name']
        for section in sections:
            result = estimate_recall_for_drug(
                client, drug_id, drug_name, section,
                source_data, extracted_data
            )
            if result:
                results.append(result)

    # Summary
    if results:
        print("\n" + "="*80)
        print("SUMMARY")
        print("="*80)

        avg_recall = sum(r['recall_estimate'] for r in results) / len(results)
        print(f"\nAnalyzed {len(results)} drug/section pairs")
        print(f"Average estimated recall: {100*avg_recall:.1f}%")

        # By section
        by_section = {}
        for r in results:
            sec = r['section']
            if sec not in by_section:
                by_section[sec] = []
            by_section[sec].append(r['recall_estimate'])

        print("\nRecall by section:")
        for sec, recalls in sorted(by_section.items()):
            avg = sum(recalls) / len(recalls)
            print(f"  {sec:30s}: {100*avg:.1f}% (n={len(recalls)})")

        # Save results
        with open(args.output, 'w') as f:
            json.dump({
                'estimates': results,
                'summary': {
                    'total_analyses': len(results),
                    'average_recall_estimate': avg_recall,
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
            print("   Your single-pass extraction is comprehensive.")
        elif avg_recall >= 0.8:
            print("⚠️  Recall is good (80-90%). Consider targeted gleaning for:")
            # Find sections with low recall
            for sec, recalls in by_section.items():
                avg = sum(recalls) / len(recalls)
                if avg < 0.85:
                    print(f"   - {sec} (recall: {100*avg:.1f}%)")
        else:
            print("❌ Recall is low (<80%). Options:")
            print("   1. Improve extraction prompts to be more comprehensive")
            print("   2. Implement multi-pass gleaning")
            print("   3. Use targeted follow-up queries for complex structures")

        print("\n⚠️  NOTE: These are LLM-based estimates. Manual audit recommended")
        print("   for validation. Run: python recall_audit.py --num-samples 3")

    else:
        print("\n⚠️  No results generated")


if __name__ == '__main__':
    main()
