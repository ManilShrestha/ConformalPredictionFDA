#!/usr/bin/env python3
"""
Process downloaded Together AI batch results.
Parse entities, compute confidence, and ground to ontologies.
"""

import json
import sys
from datetime import datetime

# Direct imports to avoid circular dependencies
import importlib.util

# Load grounding module
spec_grounding = importlib.util.spec_from_file_location("local_lookup", "grounding/local_lookup.py")
grounding_module = importlib.util.module_from_spec(spec_grounding)
sys.modules['grounding.local_lookup'] = grounding_module
spec_grounding.loader.exec_module(grounding_module)
LocalOntologyLookup = grounding_module.LocalOntologyLookup

# Import utility functions
from extract_mistral_100drugs import build_token_spans_together, find_entity_token_probs

def main():
    timestamp = datetime.now().strftime("%y%m%d_%H%M%S")

    print(f"Processing Together AI Batch Results")
    print(f"Timestamp: {timestamp}")
    print("=" * 80)

    # Load files
    raw_file = "checkpoints/together_raw_results_6beaea30-d778-4c11-a0a8-d255a0f44379.jsonl"
    metadata_file = "checkpoints/together_drug_metadata.json"

    with open(metadata_file) as f:
        task_metadata = json.load(f)

    print(f"Loaded metadata for {len(task_metadata)} tasks")

    # Initialize grounder
    print("Initializing grounder...")
    grounder = LocalOntologyLookup()

    # Process results
    all_results = []
    errors = 0
    error_details = {'http_errors': 0, 'json_errors': 0, 'empty_entities': 0}

    print(f"\nProcessing {raw_file}...")
    with open(raw_file) as f:
        for line_num, line in enumerate(f, 1):
            result = json.loads(line)
            custom_id = result['custom_id']
            metadata = task_metadata.get(custom_id, {})

            # Check for errors
            if result.get('response', {}).get('status_code') != 200:
                errors += 1
                error_details['http_errors'] += 1
                continue

            # Extract response
            response_body = result['response']['body']
            output_text = response_body['choices'][0]['message']['content']
            token_logprobs = response_body['choices'][0].get('logprobs', {}).get('content', [])

            # Build token spans
            full_text, token_spans = build_token_spans_together(token_logprobs)

            # Parse entities
            try:
                parsed = json.loads(output_text)
                # Mistral uses 'extractions' instead of 'entities'
                entities = parsed.get('entities', parsed.get('extractions', []))
                if not entities:
                    error_details['empty_entities'] += 1
            except json.JSONDecodeError as e:
                errors += 1
                error_details['json_errors'] += 1
                if error_details['json_errors'] <= 3:
                    print(f"  JSON error in {custom_id}: {str(e)[:100]}")
                continue

            # Process each entity
            for ent in entities:
                entity_name = ent.get('name', '')

                # Token confidence
                confidence = find_entity_token_probs(token_spans, full_text, entity_name)
                ent['confidence'] = confidence

                # Ground to ontology
                matches = grounder.search_umls(entity_name, source_vocab='MDR', max_results=1)
                if not matches:
                    matches = grounder.search_umls(entity_name, source_vocab='SNOMEDCT_US', max_results=1)

                ent['grounded'] = len(matches) > 0
                ent['grounded_name'] = matches[0].preferred_term if matches else None
                ent['concept_id'] = matches[0].concept_id if matches else None
                ent['ontology'] = matches[0].ontology if matches else None
                ent['drug_name'] = metadata.get('drug_name')
                ent['drug_id'] = metadata.get('drug_id')
                ent['section'] = metadata.get('section')
                ent['provider'] = 'together_mistral'

                all_results.append(ent)

            if line_num % 50 == 0:
                print(f"  Processed {line_num}/344 responses, {len(all_results)} entities extracted")

    grounder.close()

    print(f"\n✓ Processed all {line_num} responses")
    print(f"  Errors: {errors}")
    print(f"    - HTTP errors: {error_details['http_errors']}")
    print(f"    - JSON parse errors: {error_details['json_errors']}")
    print(f"    - Empty entity responses: {error_details['empty_entities']}")
    print(f"  Total entities: {len(all_results)}")

    # Summary by section
    sections = {}
    for r in all_results:
        section = r.get('section', 'unknown')
        if section not in sections:
            sections[section] = {'total': 0, 'grounded': 0}
        sections[section]['total'] += 1
        if r.get('grounded'):
            sections[section]['grounded'] += 1

    print("\nBy section:")
    for section, stats in sorted(sections.items()):
        rate = 100 * stats['grounded'] / stats['total'] if stats['total'] > 0 else 0
        print(f"  {section[:35]:35s}: {stats['total']:4d} entities, {stats['grounded']:4d} grounded ({rate:.1f}%)")

    # Overall stats
    grounded = sum(1 for r in all_results if r.get('grounded'))
    print(f"\n=== SUMMARY ===")
    print(f"Total entities: {len(all_results)}")
    if len(all_results) > 0:
        print(f"Grounded: {grounded} ({100*grounded/len(all_results):.1f}%)")
    else:
        print(f"Grounded: 0 (no entities extracted)")

    # Save results with timestamp
    output_file = f"extraction_results_mistral_{timestamp}.json"
    with open(output_file, 'w') as f:
        json.dump({
            'results': all_results,
            'metadata': {
                'model': 'mistralai/Mistral-Small-24B-Instruct-2501',
                'provider': 'together_ai_batch',
                'batch_id': '6beaea30-d778-4c11-a0a8-d255a0f44379',
                'num_drugs': 100,
                'timestamp': timestamp,
                'processed_at': datetime.now().isoformat(),
                'total_responses': line_num,
                'errors': errors,
                'error_breakdown': error_details
            }
        }, f, indent=2)

    print(f"\n✅ Results saved to: {output_file}")

if __name__ == "__main__":
    main()
