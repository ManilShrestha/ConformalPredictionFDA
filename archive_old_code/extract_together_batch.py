#!/usr/bin/env python3
"""
Together AI Batch Extraction for 100 drugs.
Uses Together AI Batch API for parallel processing.
"""

import json
import os
import time
from datetime import datetime
from dotenv import load_dotenv
from together import Together

load_dotenv()

# Import directly from files to avoid circular imports
import sys
import importlib.util

# Load SECTION_PROMPTS directly
spec = importlib.util.spec_from_file_location("extraction_prompts", "extraction/prompts.py")
prompts_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prompts_module)
SECTION_PROMPTS = prompts_module.SECTION_PROMPTS

# Import grounding directly bypassing __init__
spec_grounding = importlib.util.spec_from_file_location("local_lookup", "grounding/local_lookup.py")
grounding_module = importlib.util.module_from_spec(spec_grounding)
sys.modules['grounding.local_lookup'] = grounding_module
spec_grounding.loader.exec_module(grounding_module)
LocalOntologyLookup = grounding_module.LocalOntologyLookup

# Import utility functions from mistral script
from extract_mistral_100drugs import (
    build_token_spans_together,
    find_entity_token_probs,
    extract_drug_name_from_spl
)

# System prompt
SYSTEM_PROMPT = """You are a medical information extraction system. Extract entities from FDA drug labels with high precision."""


def create_batch_tasks(drugs, sections):
    """Create JSONL batch file for Together AI."""
    tasks = []
    task_metadata = {}

    for drug_idx, drug in enumerate(drugs, 1):
        openfda = drug.get("openfda", {})
        drug_name = (openfda.get("brand_name", []) or [])[0] if openfda.get("brand_name") else None
        generic_name = (openfda.get("generic_name", []) or [])[0] if openfda.get("generic_name") else None

        if not drug_name or drug_name == "Unknown":
            spl_data = drug.get("spl_product_data_elements", "")
            if isinstance(spl_data, list):
                spl_data = " ".join(spl_data)
            extracted_brand, extracted_generic = extract_drug_name_from_spl(spl_data)
            drug_name = extracted_brand
            if not generic_name:
                generic_name = extracted_generic

        if not drug_name:
            drug_name = "Unknown"
        if not generic_name:
            generic_name = ""

        drug_id = drug.get("id", f"drug_{drug_idx}")

        for section in sections:
            section_text = drug.get(section, [])
            if not section_text:
                continue

            if isinstance(section_text, list):
                section_text = " ".join(section_text)
            else:
                section_text = str(section_text)

            if len(section_text) > 8000:
                section_text = section_text[:8000] + "..."

            prompt = SECTION_PROMPTS.get(section)
            if not prompt:
                continue

            custom_id = f"{drug_id}_{section}"

            # Together AI batch format requires 'body' field
            task = {
                "custom_id": custom_id,
                "body": {
                    "model": "mistralai/Mistral-Small-24B-Instruct-2501",
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"{prompt}\n\n---\n\nFDA Label Section:\n{section_text}"}
                    ],
                    "temperature": 0,
                    "logprobs": 1,
                    "response_format": {"type": "json_object"}
                }
            }

            tasks.append(task)
            task_metadata[custom_id] = {
                "drug_id": drug_id,
                "drug_name": drug_name,
                "generic_name": generic_name,
                "section": section
            }

    # Write JSONL
    batch_file = "checkpoints/together_batch_tasks.jsonl"
    with open(batch_file, "w") as f:
        for task in tasks:
            f.write(json.dumps(task) + "\n")

    # Save metadata
    metadata_file = "checkpoints/together_drug_metadata.json"
    with open(metadata_file, "w") as f:
        json.dump(task_metadata, f, indent=2)

    return batch_file, task_metadata


def main():
    print("Together AI Batch Extraction Pipeline")
    print("=" * 80)
    print(f"Model: mistralai/Mistral-Small-24B-Instruct-2501")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Load drugs
    with open("asthma_indicated.json") as f:
        data = json.load(f)

    drugs = data["results"][:100]

    sections = [
        "indications_and_usage",
        "adverse_reactions",
        "drug_interactions",
        "contraindications",
        "dosage_and_administration",
        "warnings_and_precautions"
    ]

    print(f"Creating batch tasks for {len(drugs)} drugs × {len(sections)} sections...")
    batch_file, task_metadata = create_batch_tasks(drugs, sections)
    print(f"✓ Created {len(task_metadata)} tasks: {batch_file}")
    print()

    # Initialize Together client
    client = Together(api_key=os.environ["TOGETHER_API_KEY"])

    # Upload batch file
    print("Uploading batch file...")
    file_resp = client.files.upload(
        file=batch_file,
        purpose="batch-api",
        check=False
    )
    file_id = file_resp.id
    print(f"✓ Uploaded file: {file_id}")
    print()

    # Create batch job
    print("Submitting batch job...")
    batch_resp = client.batches.create(
        input_file_id=file_id,
        endpoint="/v1/chat/completions"
    )
    # Together AI response structure: BatchCreateResponse(job=BatchJob(id=...))
    batch_id = batch_resp.job.id
    print(f"✓ Batch job submitted: {batch_id}")
    print()

    # Poll for completion
    print("Polling for completion (checking every 30 seconds)...")
    while True:
        status_resp = client.batches.retrieve(batch_id)
        # Together AI returns BatchJob directly (not wrapped in 'job' attribute)
        status = status_resp.status
        progress = status_resp.progress

        print(f"  Status: {status} (progress: {progress:.1%})")

        if status in ["COMPLETED", "FAILED", "CANCELLED", "completed", "failed", "cancelled"]:
            break

        time.sleep(30)

    print()
    print("✓ Batch completed!")
    print()

    if status.upper() not in ["COMPLETED", "COMPLETE"]:
        print(f"⚠ Batch ended with status: {status}")
        return

    # Download results
    print("Downloading results...")
    output_file_id = status_resp.output_file_id
    output_content = client.files.content(output_file_id)

    raw_results_file = f"checkpoints/together_raw_results_{batch_id}.jsonl"
    with open(raw_results_file, "wb") as f:
        # BinaryAPIResponse can be read directly or has .read() method
        if hasattr(output_content, 'content'):
            f.write(output_content.content)
        elif hasattr(output_content, 'read'):
            f.write(output_content.read())
        else:
            # Try treating it as bytes directly
            f.write(bytes(output_content))

    print(f"✓ Downloaded results: {raw_results_file}")
    print()

    # Parse and ground entities
    print("Parsing and grounding entities...")
    grounder = LocalOntologyLookup()

    all_results = []
    with open(raw_results_file) as f:
        for line_num, line in enumerate(f, 1):
            result = json.loads(line)

            custom_id = result["custom_id"]
            metadata = task_metadata.get(custom_id, {})

            if result["response"]["status_code"] != 200:
                print(f"  ERROR {custom_id}: {result['response'].get('status_code')}")
                continue

            response_body = result["response"]["body"]
            output_text = response_body["choices"][0]["message"]["content"]
            token_logprobs = response_body["choices"][0].get("logprobs", {}).get("content", [])

            # Build token spans
            full_text, token_spans = build_token_spans_together(token_logprobs)

            # Parse entities
            try:
                parsed = json.loads(output_text)
                entities = parsed.get("entities", [])
            except json.JSONDecodeError:
                print(f"  ERROR parsing JSON for {custom_id}")
                continue

            # Add confidence and ground
            for ent in entities:
                entity_name = ent.get("name", "")

                # Token confidence
                confidence = find_entity_token_probs(token_spans, full_text, entity_name)
                ent["confidence"] = confidence

                # Ground to ontology
                matches = grounder.search_umls(entity_name, source_vocab="MDR", max_results=1)
                if not matches:
                    matches = grounder.search_umls(entity_name, source_vocab="SNOMEDCT_US", max_results=1)

                ent["grounded"] = len(matches) > 0
                ent["grounded_name"] = matches[0].preferred_term if matches else None
                ent["concept_id"] = matches[0].concept_id if matches else None
                ent["ontology"] = matches[0].ontology if matches else None
                ent["drug_name"] = metadata.get("drug_name")
                ent["drug_id"] = metadata.get("drug_id")
                ent["section"] = metadata.get("section")
                ent["provider"] = "together_mistral"

                all_results.append(ent)

            if line_num % 50 == 0:
                print(f"  Processed {line_num} responses, {len(all_results)} entities")

    grounder.close()

    print(f"✓ Processed {len(all_results)} total entities")
    print()

    # Summary
    grounded = sum(1 for r in all_results if r["grounded"])
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total entities: {len(all_results)}")
    print(f"Grounded: {grounded} ({100*grounded/len(all_results) if all_results else 0:.1f}%)")

    # By section
    print("\nBy section:")
    for section in sections:
        section_entities = [r for r in all_results if r.get("section") == section]
        section_grounded = sum(1 for r in section_entities if r["grounded"])
        if section_entities:
            print(f"  {section[:30]:30s}: {len(section_entities):4d} entities, {section_grounded:4d} grounded ({100*section_grounded/len(section_entities):.1f}%)")

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"extraction_results_together_{timestamp}.json"
    with open(output_file, "w") as f:
        json.dump({
            "results": all_results,
            "metadata": {
                "model": "mistralai/Mistral-Small-24B-Instruct-2501",
                "provider": "together_ai_batch",
                "batch_id": batch_id,
                "num_drugs": len(drugs),
                "sections": sections,
                "timestamp": timestamp
            }
        }, f, indent=2)

    print(f"\n✅ Results saved to: {output_file}")
    print(f"✅ Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
