#!/usr/bin/env python3
"""Quick test: compare DeepSeek logprobs via native API vs Together AI.

Uses a prompt designed to produce non-zero logprobs (ambiguous drug classification).
"""

import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()

# --- Prompt designed to elicit uncertainty (non-zero logprobs) ---
# Asking about a drug with multiple possible indications forces the model
# to choose among plausible alternatives, producing varied token probs.
PROMPT = """Extract the primary indication from this drug label snippet as JSON:
{"drug": "<name>", "indication": "<condition>"}

Label: "METFORMIN HYDROCHLORIDE is indicated as an adjunct to diet and exercise
to improve glycemic control in adults and pediatric patients 10 years of age
and older with type 2 diabetes mellitus."
"""


def print_logprobs(logprobs, label=""):
    """Print logprobs from any format."""
    import math

    if logprobs is None:
        print(f"  logprobs is None!")
        return

    # Try OpenAI .content format
    tokens = None
    if hasattr(logprobs, "content") and logprobs.content:
        tokens = []
        for t in logprobs.content:
            if isinstance(t, dict):
                tokens.append((t.get("token", "?"), t.get("logprob", "?")))
            else:
                tokens.append((getattr(t, "token", "?"), getattr(t, "logprob", "?")))

    # Try Together .tokens/.token_logprobs format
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
        # Dump raw object for debugging
        print(f"  Raw logprobs attrs: {[a for a in dir(logprobs) if not a.startswith('_')]}")
        if hasattr(logprobs, "__dict__"):
            print(f"  logprobs.__dict__: {logprobs.__dict__}")


def test_together_deepseek():
    """Call DeepSeek-V3 via Together AI and print raw logprobs."""
    from together import Together

    api_key = os.getenv("TOGETHER_API_KEY")
    if not api_key:
        print("TOGETHER_API_KEY not set, skipping Together test")
        return

    client = Together(api_key=api_key)

    # Test multiple models
    models = [
        "deepseek-ai/DeepSeek-V3",
        "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    ]

    for model in models:
        print("=" * 60)
        print(f"Together AI — {model}")
        print("=" * 60)

        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": PROMPT}],
                temperature=0.7,
                logprobs=1,
            )

            choice = response.choices[0]
            print(f"\n  Content: {choice.message.content}\n")
            print_logprobs(choice.logprobs)

        except Exception as e:
            print(f"  ERROR: {e}")

        print()


def test_deepseek_native():
    """Call DeepSeek native API at multiple temperatures and print raw logprobs."""
    from openai import OpenAI

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        print("DEEPSEEK_API_KEY not set, skipping native DeepSeek test")
        return

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    for temp in [0, 0.7, 1.0, 1.5]:
        print("=" * 60)
        print(f"DeepSeek Native API — deepseek-chat — temperature={temp}")
        print("=" * 60)

        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": PROMPT}],
            temperature=temp,
            logprobs=True,
            top_logprobs=1,
        )

        choice = response.choices[0]
        print(f"\n  Content: {choice.message.content}\n")
        print_logprobs(choice.logprobs)
        print()


if __name__ == "__main__":
    print("\n")
    # test_together_deepseek()
    # print("\n\n")
    test_deepseek_native()
    print()
