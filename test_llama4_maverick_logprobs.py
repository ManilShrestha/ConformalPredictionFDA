#!/usr/bin/env python3
"""Quick test: verify Llama-4-Maverick logprobs and JSON mode via Together AI.

Tests:
1. Does the model return logprobs when logprobs=1 is set?
2. Does response_format={"type": "json_object"} produce valid JSON?
3. Are logprobs compatible with normalize_logprobs() from our pipeline?

Usage:
    python test_llama4_maverick_logprobs.py
"""

import json
import math
import os
import sys

from dotenv import load_dotenv

load_dotenv()

MODEL = "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"

# Simple prompt to test basic logprobs
SIMPLE_PROMPT = """Extract the primary indication from this drug label snippet as JSON:
{"drug": "<name>", "indication": "<condition>"}

Label: "METFORMIN HYDROCHLORIDE is indicated as an adjunct to diet and exercise
to improve glycemic control in adults and pediatric patients 10 years of age
and older with type 2 diabetes mellitus."
"""

# Pipeline-style extraction prompt (matches real usage)
EXTRACTION_PROMPT = """Extract all medical conditions and indications from this FDA drug label section.

For each indication, extract:
- condition: The disease, symptom, or condition the drug treats
- indication_type: "treatment" | "prevention" | "management" | "relief"
- population: Any specific patient population mentioned
- text_span: The exact text from which this was extracted

Return JSON:
{
  "extractions": [
    {
      "condition": "string",
      "indication_type": "string",
      "population": "string or null",
      "text_span": "string"
    }
  ]
}

---

FDA Label Section:
SINGULAIR is indicated for the prophylaxis and chronic treatment of asthma in
adults and pediatric patients 12 months of age and older. SINGULAIR is also
indicated for prevention of exercise-induced bronchoconstriction in patients
6 years of age and older."""


def print_logprobs(logprobs):
    """Print logprobs from any format."""
    if logprobs is None:
        print("  logprobs is None!")
        return

    tokens = None
    # Try .content format (OpenAI / Together-Mistral style)
    if hasattr(logprobs, "content") and logprobs.content:
        tokens = []
        for t in logprobs.content:
            if isinstance(t, dict):
                tokens.append((t.get("token", "?"), t.get("logprob", "?")))
            else:
                tokens.append((getattr(t, "token", "?"), getattr(t, "logprob", "?")))

    # Try .tokens/.token_logprobs format (Together-Llama style)
    elif hasattr(logprobs, "tokens") and logprobs.tokens:
        tokens = list(zip(logprobs.tokens, logprobs.token_logprobs))

    if tokens:
        print(f"  Total tokens: {len(tokens)}")
        print(f"\n  {'Token':<20} {'LogProb':>10} {'Prob':>10}")
        print("  " + "-" * 42)
        non_zero = 0
        for tok, lp in tokens:
            prob = math.exp(lp) if isinstance(lp, (int, float)) else "?"
            if isinstance(lp, (int, float)) and lp != 0.0:
                non_zero += 1
            if isinstance(lp, (int, float)):
                print(f"  {repr(tok):<20} {lp:>10.4f}  {prob:>9.4f}")
            else:
                print(f"  {repr(tok):<20} {str(lp):>10}")
        print(f"\n  Non-zero logprobs: {non_zero}/{len(tokens)}")
    else:
        print("  No token-level logprobs found")
        attrs = [a for a in dir(logprobs) if not a.startswith("_")]
        print(f"  logprobs attrs: {attrs}")
        if hasattr(logprobs, "__dict__"):
            print(f"  logprobs.__dict__: {logprobs.__dict__}")


def test_basic_logprobs():
    """Test 1: Basic logprobs without JSON mode."""
    from together import Together

    api_key = os.getenv("TOGETHER_API_KEY")
    if not api_key:
        print("TOGETHER_API_KEY not set")
        sys.exit(1)

    client = Together(api_key=api_key)

    print("=" * 60)
    print(f"TEST 1: Basic logprobs (no response_format)")
    print(f"Model: {MODEL}")
    print("=" * 60)

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": SIMPLE_PROMPT}],
            temperature=0.7,
            logprobs=1,
        )
        choice = response.choices[0]
        print(f"\n  Content: {choice.message.content}\n")
        print_logprobs(choice.logprobs)
        print(f"\n  Finish reason: {choice.finish_reason}")
        print(f"  Model: {getattr(response, 'model', 'N/A')}")
    except Exception as e:
        print(f"  ERROR: {e}")

    print()


def test_json_mode_logprobs():
    """Test 2: JSON mode + logprobs (matches pipeline usage)."""
    from together import Together

    api_key = os.getenv("TOGETHER_API_KEY")
    if not api_key:
        print("TOGETHER_API_KEY not set")
        sys.exit(1)

    client = Together(api_key=api_key)

    print("=" * 60)
    print(f"TEST 2: JSON mode + logprobs (pipeline format)")
    print(f"Model: {MODEL}")
    print("=" * 60)

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a medical information extraction system. "
                        "Extract structured information from FDA drug label sections. "
                        "Return valid JSON only."
                    ),
                },
                {"role": "user", "content": EXTRACTION_PROMPT},
            ],
            temperature=0,
            logprobs=1,
            response_format={"type": "json_object"},
        )
        choice = response.choices[0]
        content = choice.message.content
        print(f"\n  Raw content (first 500 chars):\n  {content[:500]}\n")

        # Validate JSON
        try:
            parsed = json.loads(content)
            print(f"  JSON valid: YES")
            print(f"  Keys: {list(parsed.keys())}")
            if "extractions" in parsed:
                print(f"  Extractions count: {len(parsed['extractions'])}")
                for i, ext in enumerate(parsed["extractions"][:3]):
                    print(f"    [{i}] {ext.get('condition', 'N/A')}")
        except json.JSONDecodeError as e:
            print(f"  JSON valid: NO - {e}")

        print()
        print_logprobs(choice.logprobs)

    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()

    print()


def test_normalize_logprobs_compat():
    """Test 3: Verify normalize_logprobs() works with this model's output."""
    from together import Together
    from extraction.utils.token_confidence import normalize_logprobs, build_token_spans

    api_key = os.getenv("TOGETHER_API_KEY")
    if not api_key:
        print("TOGETHER_API_KEY not set")
        sys.exit(1)

    client = Together(api_key=api_key)

    print("=" * 60)
    print(f"TEST 3: normalize_logprobs() compatibility check")
    print(f"Model: {MODEL}")
    print("=" * 60)

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": SIMPLE_PROMPT}],
            temperature=0,
            logprobs=1,
            response_format={"type": "json_object"},
        )
        choice = response.choices[0]
        logprobs_data = choice.logprobs

        normalized = normalize_logprobs(logprobs_data)
        if normalized:
            print(f"  normalize_logprobs returned {len(normalized)} tokens")
            full_text, token_spans = build_token_spans(normalized)
            print(f"  build_token_spans produced {len(token_spans)} spans")
            print(f"  Reconstructed text (first 200 chars): {full_text[:200]}")
            print("\n  COMPATIBLE: YES")
        else:
            print("  normalize_logprobs returned None/empty")
            print("  COMPATIBLE: NO - logprobs format not recognized")
            print(f"  logprobs type: {type(logprobs_data)}")
            if logprobs_data:
                attrs = [a for a in dir(logprobs_data) if not a.startswith("_")]
                print(f"  logprobs attrs: {attrs}")

    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()

    print()


if __name__ == "__main__":
    print()
    test_basic_logprobs()
    print()
    test_json_mode_logprobs()
    print()
    test_normalize_logprobs_compat()
    print()
