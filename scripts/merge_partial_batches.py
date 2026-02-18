#!/usr/bin/env python3
"""Merge partial batch factscore results into extraction file.

When some batches complete but others get stuck, this script merges
whatever results are available and saves the scored output.

Usage:
    python scripts/merge_partial_batches.py \
        --extraction-file checkpoints/gpt-4.1-1000/extraction_results_20260217_035159.json \
        --batch-state checkpoints/gpt-4.1-1000/extraction_results_20260217_035159_batch_state.json \
        --output-dir checkpoints/gpt-4.1-1000
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI


def load_json(path):
    with open(path) as f:
        return json.load(f)


def strip_markdown_json(text):
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:]  # remove opening ```json
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)
    return text


def parse_batch_results(client, output_file_id):
    """Download and parse batch results."""
    content = client.files.content(output_file_id)
    results_text = content.text

    parsed = {}
    errors = 0

    for line in results_text.strip().split("\n"):
        if not line:
            continue
        try:
            result = json.loads(line)
            custom_id = result.get("custom_id", "")
            response = result.get("response", {})

            if response.get("status_code") == 200:
                body = response.get("body", {})
                choices = body.get("choices", [])
                if choices:
                    msg_content = choices[0].get("message", {}).get("content", "{}")
                    try:
                        clean = strip_markdown_json(msg_content)
                        fs_result = json.loads(clean)
                        parsed[custom_id] = {
                            "factscore": int(fs_result.get("factscore", 0)),
                            "explanation": fs_result.get("explanation", ""),
                        }
                    except (json.JSONDecodeError, ValueError):
                        parsed[custom_id] = {"factscore": 0, "explanation": "Parse error"}
                        errors += 1
            else:
                parsed[custom_id] = {"factscore": 0, "explanation": "API error"}
                errors += 1
        except Exception as e:
            errors += 1

    print(f"  Parsed {len(parsed)} results, {errors} errors")
    return parsed


def merge_results(entities, batch_results):
    """Merge batch results into entities."""
    matched = 0
    missing = 0

    for row_idx, entity in enumerate(entities):
        sub_entities = entity.get("entities", [])
        scores = []

        for sub_idx, sub_entity in enumerate(sub_entities):
            custom_id = f"{row_idx}_{sub_idx}"
            if custom_id in batch_results:
                fs = batch_results[custom_id]
                sub_entity["factscore"] = fs["factscore"]
                sub_entity["factscore_explanation"] = fs["explanation"]
                scores.append(fs["factscore"])
                matched += 1
            else:
                sub_entity["factscore"] = None
                sub_entity["factscore_explanation"] = "No batch result (batch incomplete)"
                missing += 1

        if scores:
            entity["factscore_avg"] = round(sum(scores) / len(scores), 2)
            entity["factscore_note"] = f"Avg of {len(scores)} entities"
        else:
            entity["factscore_avg"] = None
            entity["factscore_note"] = "No scores"

    print(f"  Merged: {matched} matched, {missing} missing")
    return matched, missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extraction-file", required=True)
    parser.add_argument("--batch-state", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    client = OpenAI()

    # Load extraction results
    print(f"Loading extraction results: {args.extraction_file}")
    data = load_json(args.extraction_file)
    entities = data.get("results", data) if isinstance(data, dict) else data
    print(f"  {len(entities)} result rows")

    total_sub = sum(len(e.get("entities", [])) for e in entities)
    print(f"  {total_sub} total sub-entities")

    # Load batch state
    state = load_json(args.batch_state)
    completed = state.get("completed_ids", [])
    total_batches = len(state.get("batch_files", []))
    print(f"\n  {len(completed)}/{total_batches} batches completed")

    # Download and merge all completed batch results
    all_results = {}
    for i, c in enumerate(completed):
        print(f"\n  Downloading batch {i+1}/{len(completed)}: {c['batch_id']}")
        partial = parse_batch_results(client, c["output_file_id"])
        all_results.update(partial)

    print(f"\n  Total results collected: {len(all_results)}")

    # Merge into entities
    matched, missing = merge_results(entities, all_results)

    # Save
    extraction_path = Path(args.extraction_file)
    out_name = extraction_path.stem + "_with_factscore.json"
    out_path = Path(args.output_dir) / out_name

    output = {
        "results": entities,
        "factscore_metadata": {
            "provider": "openai",
            "model": "gpt-4.1-mini",
            "mode": "batch (partial - {}/{} batches)".format(len(completed), total_batches),
            "extraction_file": str(extraction_path),
            "timestamp": datetime.now().isoformat(),
            "total_rows": len(entities),
            "total_entities": total_sub,
            "scored_entities": matched,
            "missing_entities": missing,
        },
    }
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved: {out_path}")

    # Print distribution
    all_scores = []
    for row in entities:
        for ent in row.get("entities", []):
            fs = ent.get("factscore")
            if fs is not None:
                all_scores.append(fs)

    if all_scores:
        dist = {0: 0, 1: 0, 2: 0, 3: 0}
        for s in all_scores:
            dist[s] = dist.get(s, 0) + 1
        print(f"\n  Score distribution (n={len(all_scores)}):")
        print(f"    0 (Not verified):       {dist[0]}")
        print(f"    1 (Inferred):           {dist[1]}")
        print(f"    2 (Partially verified): {dist[2]}")
        print(f"    3 (Fully verified):     {dist[3]}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
