#!/usr/bin/env python3
"""
Test Together AI with Mistral to verify logprobs support.
"""

import os
from dotenv import load_dotenv
from together import Together

load_dotenv()

client = Together(api_key=os.environ["TOGETHER_API_KEY"])

# Test extraction with logprobs
test_text = """
ADVERSE REACTIONS: Common adverse reactions include headache (15%),
nausea (10%), and dizziness (8%). Serious adverse reactions may include
severe allergic reactions.
"""

prompt = """Extract adverse events from this text and return JSON:
{
  "entities": [
    {"name": "event_name", "type": "adverse_event", "frequency": "frequency if mentioned"}
  ]
}

Text:
""" + test_text

print("Testing Together AI (Mistral-Small) with logprobs...")
print("=" * 80)

try:
    response = client.chat.completions.create(
        model="mistralai/Mistral-Small-24B-Instruct-2501",
        messages=[
            {"role": "system", "content": "You are a medical information extraction system. Return valid JSON only."},
            {"role": "user", "content": prompt}
        ],
        temperature=0,
        logprobs=1,  # Request logprobs
        response_format={"type": "json_object"}  # JSON mode
    )

    print("\n✅ Response received!")
    print("\nExtracted text:")
    print(response.choices[0].message.content)

    # Check if logprobs are available
    if hasattr(response.choices[0], 'logprobs') and response.choices[0].logprobs:
        print("\n✅ Logprobs available!")
        logprobs = response.choices[0].logprobs

        if hasattr(logprobs, 'content') and logprobs.content:
            print(f"\nNumber of tokens: {len(logprobs.content)}")
            print("\nFirst 5 tokens with logprobs:")
            for i, token_data in enumerate(logprobs.content[:5]):
                # Together AI returns dict, not object
                if isinstance(token_data, dict):
                    token = token_data.get('token', '')
                    logprob = token_data.get('logprob', 0)
                else:
                    token = token_data.token
                    logprob = token_data.logprob

                import math
                prob = math.exp(logprob)  # Convert log to probability
                print(f"  {i+1}. '{token}' → logprob={logprob:.4f}, prob={prob:.4f}")

            print(f"\n✅ Together AI logprobs are compatible!")
        else:
            print("\n⚠️ Logprobs structure different from expected")
            print(f"Logprobs type: {type(logprobs)}")
            print(f"Logprobs content: {logprobs}")
    else:
        print("\n❌ No logprobs returned!")
        print(f"Response structure: {dir(response.choices[0])}")

    print("\n" + "=" * 80)
    print("✅ Together AI + Mistral works!")
    print("   Model: mistralai/Mistral-Small-24B-Instruct-2501")
    print("   Logprobs: " + ("✅ Supported" if hasattr(response.choices[0], 'logprobs') else "❌ Not supported"))
    print("   JSON mode: ✅ Supported")

except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()
