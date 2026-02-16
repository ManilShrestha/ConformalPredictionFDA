#!/usr/bin/env python3
"""
Test extraction with Together AI (Mistral-Small).
Simplified version that uses Together API directly.
"""

import json
import math
import os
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


def extract_section_together(client, section_name, section_text):
    """Extract entities from a section using Together AI."""
    prompt = SECTION_PROMPTS.get(section_name)
    if not prompt:
        return []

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
        print(f"  ERROR: {e}")
        return []


def main():
    print("Testing Together AI Extraction Pipeline")
    print("=" * 80)
    print("Model: mistralai/Mistral-Small-24B-Instruct-2501")
    print()

    # Initialize Together client
    client = Together(api_key=os.environ["TOGETHER_API_KEY"])

    # Initialize grounder
    grounder = LocalOntologyLookup()

    # Load test drug
    with open("asthma_indicated.json") as f:
        data = json.load(f)

    # Test on first 3 drugs
    drugs = data["results"][:3]

    all_results = []

    for i, drug in enumerate(drugs, 1):
        openfda = drug.get("openfda", {})
        drug_name = (openfda.get("brand_name", ["Unknown"]) or ["Unknown"])[0]
        drug_id = drug.get("id", f"drug_{i}")

        print(f"\n[{i}/{len(drugs)}] {drug_name}")
        print("-" * 80)

        # Extract adverse reactions
        section = "adverse_reactions"
        section_text = drug.get(section, [])
        if section_text:
            section_text = " ".join(section_text) if isinstance(section_text, list) else str(section_text)

            if len(section_text) > 4000:
                section_text = section_text[:4000] + "..."

            entities = extract_section_together(client, section, section_text)

            # Ground entities
            target_ontologies = ["MDR", "SNOMEDCT_US"]
            for ent in entities:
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
            print(f"  {section}: {len(entities)} entities, {grounded_count} grounded ({100*grounded_count/len(entities) if entities else 0:.1f}%)")

            # Show first 3
            for ent in entities[:3]:
                conf = ent.get("confidence", {})
                prob = conf.get("prob_avg", "N/A") if conf else "N/A"
                grounded_str = f"✓ {ent['grounded_name']}" if ent["grounded"] else "✗"
                print(f"    - {ent['name'][:30]:30s} prob={prob:<6} {grounded_str}")

            if len(entities) > 3:
                print(f"    ... and {len(entities) - 3} more")

            all_results.extend(entities)

    grounder.close()

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total entities: {len(all_results)}")
    grounded = sum(1 for r in all_results if r["grounded"])
    print(f"Grounded: {grounded} ({100*grounded/len(all_results):.1f}%)")

    if all_results:
        probs = [r["confidence"]["prob_avg"] for r in all_results if r.get("confidence")]
        if probs:
            print(f"Confidence (prob_avg): mean={sum(probs)/len(probs):.4f}, min={min(probs):.4f}, max={max(probs):.4f}")

    # Save results
    output_file = "extraction_results_together_test.json"
    with open(output_file, "w") as f:
        json.dump({"results": all_results}, f, indent=2)

    print(f"\nResults saved to: {output_file}")
    print("\n✅ Together AI extraction test complete!")


if __name__ == "__main__":
    main()
