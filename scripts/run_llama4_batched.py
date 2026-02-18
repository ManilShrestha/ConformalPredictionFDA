#!/usr/bin/env python3
"""Run Llama-4-Maverick extraction in sequential 100-drug batches.

Together AI batch API can fail on large batches (500+ drugs).
This script splits the work into smaller batches of 100 drugs each,
runs them sequentially, and merges all results into a single file.

Usage:
    # Extract 500 drugs in batches of 100
    python scripts/run_llama4_batched.py --num-drugs 500

    # Custom batch size
    python scripts/run_llama4_batched.py --num-drugs 1000 --batch-size 200

    # Resume (skips already-completed batches)
    python scripts/run_llama4_batched.py --num-drugs 500
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

MODEL = "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"
MODEL_SHORT = "llama-4-maverick"
SOURCE_FILE = "asthma_indicated.json"

ALL_SECTIONS = [
    "indications_and_usage",
    "adverse_reactions",
    "drug_interactions",
    "contraindications",
    "warnings",
    "pregnancy",
    "pediatric_use",
    "geriatric_use",
]


def load_all_drugs(input_file: str, num_drugs: int) -> list:
    """Load drugs from JSON file."""
    with open(input_file) as f:
        data = json.load(f)
    drugs = data["results"] if isinstance(data, dict) and "results" in data else data
    return drugs[:num_drugs]


def find_results_file(checkpoint_dir: str) -> Path | None:
    """Find the latest extraction results file in a checkpoint dir."""
    d = Path(checkpoint_dir)
    if not d.exists():
        return None
    candidates = sorted(
        d.glob("extraction_results_*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for c in candidates:
        if "factscore" in c.name or "conformal" in c.name:
            continue
        try:
            with open(c) as f:
                data = json.load(f)
            if data.get("results"):
                return c
        except Exception:
            continue
    return None


def run_batch(batch_num: int, drugs: list, checkpoint_dir: str) -> Path | None:
    """Run extraction for a single batch of drugs."""
    # Write the drug slice to a temp JSON file
    batch_input = Path(checkpoint_dir) / "batch_input.json"
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    # Check if already completed
    existing = find_results_file(checkpoint_dir)
    if existing:
        with open(existing) as f:
            data = json.load(f)
        n = len(data.get("results", []))
        print(f"  Batch {batch_num} already completed: {existing} ({n} results)")
        return existing

    with open(batch_input, "w") as f:
        json.dump({"results": drugs}, f)

    cmd = [
        sys.executable, "extract.py",
        "--provider", "together",
        "--mode", "batch",
        "--model", MODEL,
        "--num-drugs", str(len(drugs)),
        "--sections", *ALL_SECTIONS,
        "--input", str(batch_input),
        "--checkpoint-dir", checkpoint_dir,
        "--log-dir", "logs",
    ]

    print(f"\n{'='*60}")
    print(f"BATCH {batch_num}: {len(drugs)} drugs")
    print(f"Checkpoint: {checkpoint_dir}")
    print(f"{'='*60}")

    result = subprocess.run(cmd)

    if result.returncode != 0:
        print(f"ERROR: Batch {batch_num} failed (exit code {result.returncode})")
        return None

    return find_results_file(checkpoint_dir)


def merge_results(result_files: list[Path], output_path: Path):
    """Merge multiple batch result files into one."""
    all_results = []
    for rf in result_files:
        with open(rf) as f:
            data = json.load(f)
        all_results.extend(data.get("results", []))

    merged = {"results": all_results}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(merged, f, indent=2)

    return len(all_results)


def main():
    parser = argparse.ArgumentParser(
        description="Run Llama-4-Maverick extraction in sequential batches",
    )
    parser.add_argument("--num-drugs", type=int, required=True,
                        help="Total number of drugs to extract")
    parser.add_argument("--batch-size", type=int, default=100,
                        help="Drugs per batch (default: 100)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (default: checkpoints/llama-4-maverick-{num_drugs})")
    args = parser.parse_args()

    output_dir = args.output_dir or f"checkpoints/{MODEL_SHORT}-{args.num_drugs}"

    print("=" * 60)
    print(f"Llama-4-Maverick Batched Extraction")
    print(f"  Total drugs: {args.num_drugs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Output dir: {output_dir}")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # Check API key
    if not os.getenv("TOGETHER_API_KEY"):
        print("ERROR: TOGETHER_API_KEY not set")
        return 1

    # Load all drugs
    print(f"\nLoading drugs from {SOURCE_FILE}...")
    all_drugs = load_all_drugs(SOURCE_FILE, args.num_drugs)
    print(f"Loaded {len(all_drugs)} drugs")

    # Split into batches
    batches = []
    for i in range(0, len(all_drugs), args.batch_size):
        batches.append(all_drugs[i:i + args.batch_size])

    print(f"Split into {len(batches)} batches of up to {args.batch_size} drugs each")

    # Run each batch
    result_files = []
    start_time = time.time()

    for batch_num, batch_drugs in enumerate(batches, 1):
        batch_dir = f"{output_dir}/batch_{batch_num:03d}"
        result_file = run_batch(batch_num, batch_drugs, batch_dir)

        if result_file:
            result_files.append(result_file)
            print(f"  Batch {batch_num}/{len(batches)} complete")
        else:
            print(f"  Batch {batch_num}/{len(batches)} FAILED — stopping")
            print(f"  Resume by re-running the same command (completed batches will be skipped)")
            break

    elapsed = round(time.time() - start_time, 1)

    # Merge results
    if result_files:
        merged_path = Path(output_dir) / f"extraction_results_merged.json"
        total = merge_results(result_files, merged_path)
        print(f"\n{'='*60}")
        print(f"EXTRACTION COMPLETE")
        print(f"  Batches completed: {len(result_files)}/{len(batches)}")
        print(f"  Total results: {total}")
        print(f"  Merged file: {merged_path}")
        print(f"  Time: {elapsed:.0f}s")
        print(f"{'='*60}")
    else:
        print("\nNo results to merge.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
