#!/usr/bin/env python3
"""
Full extraction pipeline using Together AI (Mistral-Small) for 100 drugs.
Processes all sections with logprobs and grounding.
"""

import json
import sys
sys.stdout = open(sys.stdout.fileno(), 'w', buffering=1)  # Line buffering
import math
import os
import time
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from together import Together

load_dotenv()

# Import grounding
from grounding.local_lookup import LocalOntologyLookup

# Use same prompts from main pipeline
from test_extraction_with_grounding import SECTION_PROMPTS, SYSTEM_PROMPT

def build_token_spans_together(token_logprobs):
    """Build character spans for each token (Together AI format)."""
    full_text = ""
    token_spans = []

    for t in token_logprobs:
        # Together AI returns dicts
        token_str = t.get('token', '') if isinstance(t, dict) else t.token
        start = len(full_text)
        full_text += token_str
        end = len(full_text)
        token_spans.append({
            "start": start,
            "end": end,
            "token": token_str,
            "logprob": t.get('logprob', 0) if isinstance(t, dict) else t.logprob
        })

    return full_text, token_spans


def find_entity_token_probs(token_spans, full_text, entity_name):
    """Find token probabilities for entity name."""
    start = full_text.find(entity_name)
    if start == -1:
        start = full_text.lower().find(entity_name.lower())
    if start == -1:
        # Try with quotes (JSON format)
        quoted_name = f'"{entity_name}"'
        start = full_text.find(quoted_name)
        if start != -1:
            start += 1  # Skip opening quote
    if start == -1:
        return None

    end = start + len(entity_name)

    # Collect logprobs for overlapping tokens
    entity_logprobs = []
    entity_tokens = []
    for ts in token_spans:
        if ts["end"] > start and ts["start"] < end:
            entity_logprobs.append(ts["logprob"])
            entity_tokens.append(ts["token"])

    if not entity_logprobs:
        return None

    # Convert logprobs to probs
    token_probs = [math.exp(lp) for lp in entity_logprobs]

    # Compute metrics
    logprob_sum = sum(entity_logprobs)
    logprob_avg = logprob_sum / len(entity_logprobs)

    return {
        "token_count": len(entity_logprobs),
        "tokens": entity_tokens,
        "token_logprobs": [round(lp, 6) for lp in entity_logprobs],
        "token_probs": [round(p, 6) for p in token_probs],
        "joint_prob": round(math.exp(logprob_sum), 10),
        "prob_avg": round(math.exp(logprob_avg), 6),
        "prob_min": round(min(token_probs), 6),
        "logprob_sum": round(logprob_sum, 6),
        "logprob_avg": round(logprob_avg, 6),
    }


def extract_drug_name_from_spl(spl_data: str) -> tuple[str, str]:
    """Extract drug name from spl_product_data_elements field."""
    if not spl_data or not isinstance(spl_data, str):
        return "Unknown", ""

    spl_data = spl_data.strip()
    if not spl_data:
        return "Unknown", ""

    words = spl_data.split()
    if not words:
        return "Unknown", ""

    inactive_keywords = {
        'lactose', 'magnesium', 'sodium', 'starch', 'cellulose', 'polyethylene',
        'glycol', 'titanium', 'dioxide', 'gelatin', 'croscarmellose', 'hypromellose',
        'microcrystalline', 'povidone', 'talc', 'silicon', 'hydroxypropyl',
        'monohydrate', 'stearate', 'lauryl', 'sulfate', 'corn', 'potato',
        'cellulose,', 'anhydrous', 'colloidal'
    }

    brand_words = []
    generic_words = []
    found_lowercase = False
    seen_brand_words = set()

    for i, word in enumerate(words):
        word_lower = word.lower().rstrip(',')

        if word_lower in inactive_keywords:
            break

        if len(word) <= 2 and word_lower in ['of', 'in', 'to', 'for', 'and', 'or']:
            if brand_words and not found_lowercase:
                brand_words.append(word)
            continue

        if word.islower() and len(word) > 2:
            found_lowercase = True
            generic_words.append(word)
        elif found_lowercase:
            if word.isupper():
                break
            generic_words.append(word)
        else:
            if word_lower in seen_brand_words:
                continue
            seen_brand_words.add(word_lower)

            if len(brand_words) < 3:
                brand_words.append(word)
            else:
                break

    brand_name = " ".join(brand_words) if brand_words else "Unknown"
    generic_name = " ".join(generic_words) if generic_words else ""

    if brand_name != "Unknown":
        cleaned_brand = []
        for word in brand_name.split():
            word_clean = word.rstrip(',')
            if word_clean.replace('.', '').replace(',', '').isdigit():
                break
            if any(unit in word_clean.lower() for unit in ['mg', 'mcg', 'ml', 'mg/', '%']):
                break
            cleaned_brand.append(word_clean)
        brand_name = " ".join(cleaned_brand) if cleaned_brand else "Unknown"

    return brand_name, generic_name


def extract_section_together(client, section_name, section_text, max_retries=3):
    """Extract entities from a section using Together AI."""
    prompt = SECTION_PROMPTS.get(section_name)
    if not prompt:
        return []

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="mistralai/Mistral-Small-24B-Instruct-2501",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"{prompt}\n\n---\n\nFDA Label Section:\n{section_text}"}
                ],
                temperature=0,
                logprobs=1,
                response_format={"type": "json_object"}
            )

            output_text = response.choices[0].message.content
            token_logprobs = response.choices[0].logprobs.content if response.choices[0].logprobs else []

            # Build token spans
            full_text, token_spans = build_token_spans_together(token_logprobs)

            # Parse entities
            try:
                parsed = json.loads(output_text)
                entities = parsed.get("entities", [])
            except json.JSONDecodeError:
                return []

            # Add confidence to each entity
            results = []
            for ent in entities:
                entity_name = ent.get("name", "")

                # Compute per-entity confidence
                confidence = find_entity_token_probs(token_spans, full_text, entity_name)
                if confidence:
                    ent["confidence"] = confidence
                else:
                    ent["confidence"] = None

                results.append(ent)

            return results

        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 2  # Exponential backoff: 2s, 4s, 6s
                print(f"  ERROR (attempt {attempt+1}/{max_retries}): {e}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"  ERROR extracting {section_name} after {max_retries} attempts: {e}")
                return []

    return []


def main():
    print("Mistral-Small Extraction Pipeline (100 Drugs)")
    print("=" * 80)
    print(f"Model: mistralai/Mistral-Small-24B-Instruct-2501")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Initialize Together client
    client = Together(api_key=os.environ["TOGETHER_API_KEY"])

    # Initialize grounder
    grounder = LocalOntologyLookup()

    # Load drugs
    with open("asthma_indicated.json") as f:
        data = json.load(f)

    # Process first 100 drugs
    drugs = data["results"][:100]

    # Sections to extract
    sections = [
        "indications_and_usage",
        "adverse_reactions",
        "drug_interactions",
        "contraindications",
        "dosage_and_administration",
        "warnings_and_precautions"
    ]

    all_results = []
    total_drugs = len(drugs)
    total_sections = len(sections)

    for drug_idx, drug in enumerate(drugs, 1):
        openfda = drug.get("openfda", {})
        drug_name = (openfda.get("brand_name", []) or [])[0] if openfda.get("brand_name") else None
        generic_name = (openfda.get("generic_name", []) or [])[0] if openfda.get("generic_name") else None

        # Fallback to spl_product_data_elements if openfda is empty
        if not drug_name or drug_name == "Unknown":
            spl_data = drug.get("spl_product_data_elements", "")
            if isinstance(spl_data, list):
                spl_data = " ".join(spl_data)
            extracted_brand, extracted_generic = extract_drug_name_from_spl(spl_data)
            drug_name = extracted_brand
            if not generic_name:
                generic_name = extracted_generic

        # Final fallback
        if not drug_name:
            drug_name = "Unknown"
        if not generic_name:
            generic_name = ""

        drug_id = drug.get("id", f"drug_{drug_idx}")

        print(f"\n[{drug_idx}/{total_drugs}] {drug_name}")
        print("-" * 80)

        drug_entities = 0

        for section in sections:
            section_text = drug.get(section, [])
            if not section_text:
                continue

            # Convert to string
            if isinstance(section_text, list):
                section_text = " ".join(section_text)
            else:
                section_text = str(section_text)

            # Truncate if too long (to save tokens)
            if len(section_text) > 8000:
                section_text = section_text[:8000] + "..."

            # Extract entities (with small delay to avoid rate limits)
            time.sleep(0.5)  # 500ms delay between API calls
            entities = extract_section_together(client, section, section_text)

            if not entities:
                continue

            # Ground entities
            for ent in entities:
                # Try MedDRA first, then SNOMED
                matches = grounder.search_umls(ent["name"], source_vocab="MDR", max_results=1)
                if not matches:
                    matches = grounder.search_umls(ent["name"], source_vocab="SNOMEDCT_US", max_results=1)

                ent["grounded"] = len(matches) > 0
                ent["grounded_name"] = matches[0].preferred_term if matches else None
                ent["concept_id"] = matches[0].concept_id if matches else None
                ent["ontology"] = matches[0].ontology if matches else None
                ent["drug_name"] = drug_name
                ent["drug_id"] = drug_id
                ent["section"] = section
                ent["provider"] = "together_mistral"

            grounded_count = sum(1 for e in entities if e["grounded"])
            print(f"  {section[:25]:25s}: {len(entities):3d} entities, {grounded_count:3d} grounded ({100*grounded_count/len(entities) if entities else 0:.1f}%)")

            all_results.extend(entities)
            drug_entities += len(entities)

        print(f"  Total for this drug: {drug_entities} entities")

        # Checkpoint every 10 drugs
        if drug_idx % 10 == 0:
            checkpoint_file = f"checkpoints/mistral_checkpoint_{drug_idx}.json"
            with open(checkpoint_file, "w") as f:
                json.dump({"results": all_results, "processed_drugs": drug_idx}, f, indent=2)
            print(f"\n  ✓ Checkpoint saved: {drug_idx} drugs, {len(all_results)} entities")

    grounder.close()

    # Final Summary
    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    print(f"Total drugs processed: {total_drugs}")
    print(f"Total entities extracted: {len(all_results)}")

    grounded = sum(1 for r in all_results if r["grounded"])
    print(f"Grounded: {grounded} ({100*grounded/len(all_results) if all_results else 0:.1f}%)")

    # Confidence stats
    if all_results:
        probs = [r["confidence"]["prob_avg"] for r in all_results if r.get("confidence")]
        if probs:
            print(f"Confidence (prob_avg): mean={sum(probs)/len(probs):.4f}, min={min(probs):.4f}, max={max(probs):.4f}")

    # Section breakdown
    print("\nBy section:")
    for section in sections:
        section_entities = [r for r in all_results if r.get("section") == section]
        section_grounded = sum(1 for r in section_entities if r["grounded"])
        print(f"  {section[:30]:30s}: {len(section_entities):4d} entities, {section_grounded:4d} grounded ({100*section_grounded/len(section_entities) if section_entities else 0:.1f}%)")

    # Save final results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"extraction_results_mistral_{timestamp}.json"
    with open(output_file, "w") as f:
        json.dump({
            "results": all_results,
            "metadata": {
                "model": "mistralai/Mistral-Small-24B-Instruct-2501",
                "provider": "together_ai",
                "num_drugs": total_drugs,
                "sections": sections,
                "timestamp": timestamp
            }
        }, f, indent=2)

    print(f"\n✅ Results saved to: {output_file}")
    print(f"✅ Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
