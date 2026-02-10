"""
Test extraction pipeline on 10 drugs with GPT-5.1 and logprobs.
Shows entity-level confidence scores by section.
"""

import json
import math
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# -------------------------
# CONFIG
# -------------------------
MODEL = "gpt-5.1"
NUM_DRUGS = 3
SECTIONS_TO_TEST = [
    "indications_and_usage",
    "adverse_reactions",
    "drug_interactions",
    "contraindications",
]

# -------------------------
# PROMPTS (simplified for testing)
# -------------------------
SECTION_PROMPTS = {
    "indications_and_usage": """Extract all medical conditions this drug treats.

Return JSON:
{
  "entities": [
    {"name": "condition name", "type": "indication", "text_span": "exact text from source"}
  ]
}""",

    "adverse_reactions": """Extract all adverse reactions/side effects.

Return JSON:
{
  "entities": [
    {"name": "adverse event name", "type": "adverse_event", "text_span": "exact text from source"}
  ]
}""",

    "drug_interactions": """Extract all drugs or drug classes that interact with this drug.

Return JSON:
{
  "entities": [
    {"name": "interacting drug/class", "type": "drug_interaction", "text_span": "exact text from source"}
  ]
}""",

    "contraindications": """Extract all contraindications - the specific conditions, situations, or patient characteristics where this drug should NOT be used.

Do NOT extract the word "contraindication" itself. Extract the actual medical condition or situation.

Examples of what to extract:
- "hypersensitivity to penicillin" (not "contraindication")
- "severe hepatic impairment" (not "contraindication")
- "pregnancy" (not "contraindication")

Return JSON:
{
  "entities": [
    {"name": "the specific condition/situation", "type": "contraindication", "text_span": "exact text from source"}
  ]
}"""
}

SYSTEM_PROMPT = """You are a medical information extraction system. Extract structured information from FDA drug labels.
Rules:
1. Only extract information explicitly stated in the text
2. Use exact wording from the source when possible
3. Return valid JSON"""


# -------------------------
# HELPERS
# -------------------------
def build_token_spans(token_logprobs):
    """Build character spans for each token."""
    full_text = ""
    token_spans = []

    for t in token_logprobs:
        start = len(full_text)
        full_text += t.token
        end = len(full_text)
        token_spans.append({
            "start": start,
            "end": end,
            "token": t.token,
            "logprob": t.logprob
        })

    return full_text, token_spans


def find_entity_logprobs(token_spans, full_text, entity_name):
    """Find logprobs for tokens that overlap with entity name."""
    # Find entity in the output text
    start = full_text.find(entity_name)
    if start == -1:
        # Try case-insensitive
        start = full_text.lower().find(entity_name.lower())

    if start == -1:
        return None

    end = start + len(entity_name)

    # Find overlapping tokens
    entity_logprobs = []
    for ts in token_spans:
        if ts["end"] > start and ts["start"] < end:
            entity_logprobs.append(ts["logprob"])

    return entity_logprobs


def compute_confidence(logprobs):
    """Compute confidence metrics from logprobs."""
    if not logprobs:
        return None

    logprob_sum = sum(logprobs)
    logprob_avg = logprob_sum / len(logprobs)
    prob_avg = math.exp(logprob_avg)
    prob_min = math.exp(min(logprobs))
    prob_joint = math.exp(logprob_sum)

    return {
        "token_count": len(logprobs),
        "logprob_sum": round(logprob_sum, 4),
        "logprob_avg": round(logprob_avg, 4),
        "prob_avg": round(prob_avg, 4),
        "prob_min": round(prob_min, 4),
        "prob_joint": round(prob_joint, 6),
    }


def extract_section(client, section_name, section_text):
    """Extract entities from a section with logprobs."""

    prompt = SECTION_PROMPTS.get(section_name)
    if not prompt:
        return None

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{prompt}\n\n---\n\nFDA Label Section:\n{section_text}"}
        ],
        temperature=0,
        logprobs=True,
        top_logprobs=1,
        response_format={"type": "json_object"}
    )

    output_text = response.choices[0].message.content
    token_logprobs = response.choices[0].logprobs.content

    # Build token spans
    full_text, token_spans = build_token_spans(token_logprobs)

    # Parse entities
    try:
        parsed = json.loads(output_text)
        entities = parsed.get("entities", [])
    except json.JSONDecodeError:
        return {"error": "JSON parse failed", "raw": output_text}

    # Compute confidence for each entity
    results = []
    for ent in entities:
        name = ent.get("name", "")
        ent_type = ent.get("type", "")
        text_span = ent.get("text_span", "")

        logprobs = find_entity_logprobs(token_spans, full_text, name)
        confidence = compute_confidence(logprobs)

        results.append({
            "name": name,
            "type": ent_type,
            "text_span": text_span,
            "confidence": confidence
        })

    return results


# -------------------------
# MAIN
# -------------------------
def main():
    # Load data
    with open("asthma_indicated.json", "r") as f:
        data = json.load(f)

    drugs = data["results"][:NUM_DRUGS]

    # Initialize client
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    # Store all results
    all_results = {section: [] for section in SECTIONS_TO_TEST}

    print(f"Processing {len(drugs)} drugs with {MODEL}...\n")
    print("=" * 80)

    for i, drug in enumerate(drugs):
        openfda = drug.get("openfda", {})
        drug_name = (openfda.get("brand_name", ["Unknown"]) or ["Unknown"])[0]

        print(f"\n[{i+1}/{len(drugs)}] {drug_name}")
        print("-" * 40)

        for section in SECTIONS_TO_TEST:
            section_text_list = drug.get(section, [])
            if not section_text_list:
                continue

            section_text = " ".join(section_text_list) if isinstance(section_text_list, list) else str(section_text_list)

            if not section_text.strip() or len(section_text) < 20:
                continue

            # Truncate very long sections
            if len(section_text) > 4000:
                section_text = section_text[:4000] + "..."

            try:
                extractions = extract_section(client, section, section_text)

                if extractions and not isinstance(extractions, dict):  # not an error dict
                    print(f"\n  {section}: {len(extractions)} entities")

                    for ext in extractions[:3]:  # Show first 3
                        conf = ext.get("confidence", {})
                        prob = conf.get("prob_avg", "N/A") if conf else "N/A"
                        print(f"    - {ext['name'][:40]:<40} prob_avg={prob}")

                    if len(extractions) > 3:
                        print(f"    ... and {len(extractions) - 3} more")

                    # Store for analysis
                    for ext in extractions:
                        ext["drug_name"] = drug_name
                        ext["section"] = section
                        all_results[section].append(ext)

            except Exception as e:
                print(f"  {section}: ERROR - {e}")

    # -------------------------
    # SUMMARY BY SECTION
    # -------------------------
    print("\n" + "=" * 80)
    print("SUMMARY: Confidence by Section")
    print("=" * 80)

    for section, extractions in all_results.items():
        if not extractions:
            continue

        probs = [e["confidence"]["prob_avg"] for e in extractions if e.get("confidence")]

        if probs:
            avg_prob = sum(probs) / len(probs)
            min_prob = min(probs)
            max_prob = max(probs)

            print(f"\n{section}:")
            print(f"  Total entities: {len(extractions)}")
            print(f"  Avg prob_avg:   {avg_prob:.4f}")
            print(f"  Min prob_avg:   {min_prob:.4f}")
            print(f"  Max prob_avg:   {max_prob:.4f}")

    # Save results
    output_file = "extraction_results_test.json"
    with open(output_file, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n\nResults saved to {output_file}")


if __name__ == "__main__":
    main()
