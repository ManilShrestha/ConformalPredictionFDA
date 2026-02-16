#!/usr/bin/env python3
"""Full extraction → factscore → conformal pipeline.

Runs extraction with 3 models, fact-scores all results with DeepSeek,
then applies conformal prediction thresholding.

Usage:
    # Run everything (extract + factscore + conformal)
    python scripts/run_full_pipeline.py --num-drugs 100

    # Skip extraction (already done), just factscore + conformal
    python scripts/run_full_pipeline.py --skip-extraction

    # Only extraction
    python scripts/run_full_pipeline.py --num-drugs 100 --only-extraction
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

# ---------------------------------------------------------------------------
# Pipeline configuration
# ---------------------------------------------------------------------------
MODELS = [
    {
        "name": "gpt-4.1-mini",
        "provider": "openai",
        "mode": "batch",
        "model": "gpt-4.1-mini",
        "env_key": "OPENAI_API_KEY",
    },
    {
        "name": "llama-3.3-70b",
        "provider": "together",
        "mode": "batch",
        "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "env_key": "TOGETHER_API_KEY",
    },
    {
        "name": "deepseek-v3",
        "provider": "deepseek",
        "mode": "sync",
        "model": "deepseek-chat",
        "env_key": "DEEPSEEK_API_KEY",
    },
]

SECTIONS = ["indications_and_usage"]  # Start with one section, expand later

SOURCE_FILE = "asthma_indicated.json"


def run_cmd(cmd: list[str], description: str, timeout: int = 3600) -> int:
    """Run a shell command and stream output."""
    print(f"\n{'='*70}")
    print(f"STEP: {description}")
    print(f"CMD:  {' '.join(cmd)}")
    print(f"{'='*70}\n")

    result = subprocess.run(cmd, timeout=timeout)
    return result.returncode


def check_api_keys():
    """Verify all required API keys are set."""
    missing = []
    for m in MODELS:
        key = m["env_key"]
        if not os.getenv(key):
            missing.append(f"  {key} (for {m['name']})")
    if not os.getenv("DEEPSEEK_API_KEY"):
        missing.append("  DEEPSEEK_API_KEY (for fact scoring)")
    if missing:
        print("Missing API keys:")
        for m in missing:
            print(m)
        print("\nSet them in .env or export them.")
        return False
    return True


def find_latest_results(checkpoint_dir: str, provider: str, model_name: str) -> Path | None:
    """Find the most recent extraction results file for a provider."""
    d = Path(checkpoint_dir)
    # Look for files matching the pattern
    candidates = sorted(d.glob("extraction_results_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for c in candidates:
        if "factscore" in c.name:
            continue
        # Check if this file was produced by the right provider
        try:
            with open(c) as f:
                data = json.load(f)
            # If we can read it and it has results, it's a candidate
            if data.get("results"):
                return c
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# Step 1: Extraction
# ---------------------------------------------------------------------------

def run_extraction(num_drugs: int, sections: list[str], checkpoint_base: str):
    """Run extraction with all 3 models."""
    print("\n" + "#" * 70)
    print("# STEP 1: EXTRACTION")
    print("#" * 70)

    results_files = {}

    for model_cfg in MODELS:
        name = model_cfg["name"]
        checkpoint_dir = f"{checkpoint_base}/{name}"
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

        # Check if already completed
        existing = find_latest_results(checkpoint_dir, model_cfg["provider"], name)
        if existing:
            with open(existing) as f:
                data = json.load(f)
            n_results = len(data.get("results", []))
            print(f"\n[{name}] Found existing results: {existing} ({n_results} rows)")
            results_files[name] = existing
            continue

        cmd = [
            sys.executable, "extract.py",
            "--provider", model_cfg["provider"],
            "--mode", model_cfg["mode"],
            "--model", model_cfg["model"],
            "--num-drugs", str(num_drugs),
            "--sections", *sections,
            "--input", SOURCE_FILE,
            "--checkpoint-dir", checkpoint_dir,
            "--log-dir", "logs",
        ]

        rc = run_cmd(cmd, f"Extract with {name}")
        if rc != 0:
            print(f"WARNING: Extraction with {name} failed (exit code {rc})")
            continue

        # Find the output file
        result_file = find_latest_results(checkpoint_dir, model_cfg["provider"], name)
        if result_file:
            results_files[name] = result_file
            print(f"[{name}] Results: {result_file}")
        else:
            print(f"WARNING: No results file found for {name}")

    return results_files


# ---------------------------------------------------------------------------
# Step 2: Fact Scoring
# ---------------------------------------------------------------------------

def run_factscore(results_files: dict[str, Path], output_dir: str):
    """Run fact scoring on all extraction results."""
    print("\n" + "#" * 70)
    print("# STEP 2: FACTSCORE VERIFICATION")
    print("#" * 70)

    scored_files = {}

    for name, filepath in results_files.items():
        # Check if already scored
        out_name = filepath.stem + "_with_factscore.json"
        out_path = Path(output_dir) / out_name
        if out_path.exists():
            print(f"\n[{name}] Already scored: {out_path}")
            scored_files[name] = out_path
            continue

        cmd = [
            sys.executable, "scripts/factscore.py",
            "--extraction-file", str(filepath),
            "--source", SOURCE_FILE,
            "--provider", "deepseek",
            "--num-workers", "4",
            "--output-dir", output_dir,
        ]

        rc = run_cmd(cmd, f"FactScore {name}", timeout=7200)
        if rc != 0:
            print(f"WARNING: FactScore for {name} failed (exit code {rc})")
            continue

        if out_path.exists():
            scored_files[name] = out_path
            print(f"[{name}] Scored: {out_path}")

    return scored_files


# ---------------------------------------------------------------------------
# Step 3: Conformal Thresholding
# ---------------------------------------------------------------------------

def run_conformal(scored_files: dict[str, Path], output_dir: str, alpha: float):
    """Run conformal thresholding on scored results."""
    print("\n" + "#" * 70)
    print("# STEP 3: CONFORMAL THRESHOLDING")
    print("#" * 70)

    for name, filepath in scored_files.items():
        out_name = filepath.stem.replace("_with_factscore", "") + "_conformal.json"
        out_path = Path(output_dir) / out_name

        cmd = [
            sys.executable, "scripts/conformal.py",
            "--input", str(filepath),
            "--alpha", str(alpha),
            "--output", str(out_path),
            "--sweep",
        ]

        rc = run_cmd(cmd, f"Conformal thresholding for {name}")
        if rc != 0:
            print(f"WARNING: Conformal for {name} failed (exit code {rc})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Full pipeline: extract → factscore → conformal",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--num-drugs", type=int, default=100,
                        help="Number of drugs to extract (default: 100)")
    parser.add_argument("--sections", type=str, nargs="+", default=SECTIONS,
                        help="Sections to extract")
    parser.add_argument("--alpha", type=float, default=0.1,
                        help="Conformal miscoverage rate (default: 0.1)")
    parser.add_argument("--checkpoint-base", type=str, default="checkpoints",
                        help="Base directory for checkpoints")
    parser.add_argument("--output-dir", type=str, default="checkpoints",
                        help="Output directory for final results")
    parser.add_argument("--skip-extraction", action="store_true",
                        help="Skip extraction step (use existing results)")
    parser.add_argument("--only-extraction", action="store_true",
                        help="Only run extraction, skip factscore + conformal")
    parser.add_argument("--skip-factscore", action="store_true",
                        help="Skip factscore step (use existing scored results)")
    args = parser.parse_args()

    print("=" * 70)
    print("FDA Drug Label Extraction Pipeline")
    print(f"  Drugs: {args.num_drugs}")
    print(f"  Sections: {', '.join(args.sections)}")
    print(f"  Models: {', '.join(m['name'] for m in MODELS)}")
    print(f"  Alpha: {args.alpha}")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # Check API keys
    if not check_api_keys():
        return 1

    pipeline_start = time.time()
    step_timings = {}

    # Step 1: Extraction
    step1_start = time.time()
    if args.skip_extraction:
        print("\nSkipping extraction (--skip-extraction)")
        # Discover existing result files
        results_files = {}
        for model_cfg in MODELS:
            name = model_cfg["name"]
            checkpoint_dir = f"{args.checkpoint_base}/{name}"
            f = find_latest_results(checkpoint_dir, model_cfg["provider"], name)
            if f:
                results_files[name] = f
                print(f"  [{name}] {f}")
        if not results_files:
            print("ERROR: No existing extraction results found!")
            return 1
    else:
        results_files = run_extraction(args.num_drugs, args.sections, args.checkpoint_base)

    step_timings["extraction_seconds"] = round(time.time() - step1_start, 1)

    if not results_files:
        print("ERROR: No extraction results available.")
        return 1

    if args.only_extraction:
        print("\nExtraction complete (--only-extraction). Stopping here.")
        return 0

    # Step 2: FactScore
    step2_start = time.time()
    if args.skip_factscore:
        print("\nSkipping factscore (--skip-factscore)")
        scored_files = {}
        for name, filepath in results_files.items():
            out_name = filepath.stem + "_with_factscore.json"
            out_path = Path(args.output_dir) / out_name
            if out_path.exists():
                scored_files[name] = out_path
                print(f"  [{name}] {out_path}")
        if not scored_files:
            print("ERROR: No scored files found!")
            return 1
    else:
        scored_files = run_factscore(results_files, args.output_dir)

    step_timings["factscore_seconds"] = round(time.time() - step2_start, 1)

    if not scored_files:
        print("ERROR: No scored results available.")
        return 1

    # Step 3: Conformal
    step3_start = time.time()
    run_conformal(scored_files, args.output_dir, args.alpha)
    step_timings["conformal_seconds"] = round(time.time() - step3_start, 1)

    total_seconds = round(time.time() - pipeline_start, 1)

    # Save pipeline manifest with all metadata
    manifest = {
        "pipeline": "extract → factscore → conformal",
        "started_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "total_seconds": total_seconds,
        "step_timings": step_timings,
        "config": {
            "num_drugs": args.num_drugs,
            "sections": args.sections,
            "alpha": args.alpha,
            "models": [
                {"name": m["name"], "provider": m["provider"], "model": m["model"], "mode": m["mode"]}
                for m in MODELS
            ],
            "source_file": SOURCE_FILE,
            "factscore_provider": "deepseek",
        },
        "extraction_files": {name: str(f) for name, f in results_files.items()},
        "scored_files": {name: str(f) for name, f in scored_files.items()},
    }

    manifest_path = Path(args.output_dir) / "pipeline_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total time: {total_seconds:.0f}s")
    print(f"Manifest: {manifest_path}")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
