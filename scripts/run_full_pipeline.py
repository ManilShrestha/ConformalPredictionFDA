#!/usr/bin/env python3
"""Full extraction → factscore → conformal pipeline.

Runs extraction with GPT-4.1 (batch mode), fact-scores with gpt-5-mini (batch),
then applies conformal prediction thresholding.

Usage:
    # Run everything (extract + factscore + conformal)
    python scripts/run_full_pipeline.py --num-drugs 100

    # Skip extraction (already done), just factscore + conformal
    python scripts/run_full_pipeline.py --skip-extraction

    # Only extraction
    python scripts/run_full_pipeline.py --num-drugs 100 --only-extraction

    # Custom factscore model
    python scripts/run_full_pipeline.py --num-drugs 100 --factscore-model gpt-4.1-mini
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
EXTRACTION_MODEL = {
    "name": "gpt-4.1",
    "provider": "openai",
    "mode": "batch",
    "model": "gpt-4.1",
    "env_key": "OPENAI_API_KEY",
}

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

SOURCE_FILE = "asthma_indicated.json"


def run_cmd(cmd: list[str], description: str, timeout: int = 86400) -> int:
    """Run a shell command and stream output."""
    print(f"\n{'='*70}")
    print(f"STEP: {description}")
    print(f"CMD:  {' '.join(cmd)}")
    print(f"{'='*70}\n")

    result = subprocess.run(cmd, timeout=timeout)
    return result.returncode


def check_api_keys():
    """Verify required API keys are set."""
    missing = []
    if not os.getenv(EXTRACTION_MODEL["env_key"]):
        missing.append(f"  {EXTRACTION_MODEL['env_key']} (for extraction + factscore)")
    if missing:
        print("Missing API keys:")
        for m in missing:
            print(m)
        print("\nSet them in .env or export them.")
        return False
    return True


def find_latest_results(checkpoint_dir: str) -> Path | None:
    """Find the most recent extraction results file."""
    d = Path(checkpoint_dir)
    candidates = sorted(d.glob("extraction_results_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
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


# ---------------------------------------------------------------------------
# Step 1: Extraction
# ---------------------------------------------------------------------------

def run_extraction(num_drugs: int, sections: list[str], checkpoint_dir: str):
    """Run extraction with GPT-4.1 batch mode."""
    print("\n" + "#" * 70)
    print("# STEP 1: EXTRACTION")
    print("#" * 70)

    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    # Check if already completed
    existing = find_latest_results(checkpoint_dir)
    if existing:
        with open(existing) as f:
            data = json.load(f)
        n_results = len(data.get("results", []))
        print(f"Found existing results: {existing} ({n_results} rows)")
        return existing

    cmd = [
        sys.executable, "extract.py",
        "--provider", EXTRACTION_MODEL["provider"],
        "--mode", EXTRACTION_MODEL["mode"],
        "--model", EXTRACTION_MODEL["model"],
        "--num-drugs", str(num_drugs),
        "--sections", *sections,
        "--input", SOURCE_FILE,
        "--checkpoint-dir", checkpoint_dir,
        "--log-dir", "logs",
    ]

    rc = run_cmd(cmd, f"Extract {num_drugs} drugs × {len(sections)} sections with {EXTRACTION_MODEL['name']}")
    if rc != 0:
        print(f"ERROR: Extraction failed (exit code {rc})")
        return None

    result_file = find_latest_results(checkpoint_dir)
    if result_file:
        print(f"Extraction complete: {result_file}")
    else:
        print("ERROR: No extraction results file found after extraction")
    return result_file


# ---------------------------------------------------------------------------
# Step 2: Fact Scoring
# ---------------------------------------------------------------------------

def run_factscore(results_file: Path, output_dir: str, factscore_model: str, factscore_mode: str):
    """Run fact scoring on extraction results."""
    print("\n" + "#" * 70)
    print("# STEP 2: FACTSCORE VERIFICATION")
    print("#" * 70)

    # Check if already scored
    out_name = results_file.stem + "_with_factscore.json"
    out_path = Path(output_dir) / out_name
    if out_path.exists():
        print(f"Already scored: {out_path}")
        return out_path

    cmd = [
        sys.executable, "scripts/factscore.py",
        "--extraction-file", str(results_file),
        "--source", SOURCE_FILE,
        "--provider", "openai",
        "--model", factscore_model,
        "--mode", factscore_mode,
        "--output-dir", output_dir,
    ]

    rc = run_cmd(cmd, f"FactScore with {factscore_model} ({factscore_mode} mode)")
    if rc != 0:
        print(f"ERROR: FactScore failed (exit code {rc})")
        return None

    if out_path.exists():
        print(f"FactScore complete: {out_path}")
        return out_path
    else:
        print("ERROR: No scored file found after factscore")
        return None


# ---------------------------------------------------------------------------
# Step 3: Conformal Thresholding
# ---------------------------------------------------------------------------

def run_conformal(scored_file: Path, output_dir: str, alpha: float):
    """Run conformal thresholding on scored results."""
    print("\n" + "#" * 70)
    print("# STEP 3: CONFORMAL THRESHOLDING")
    print("#" * 70)

    out_name = scored_file.stem.replace("_with_factscore", "") + "_conformal.json"
    out_path = Path(output_dir) / out_name

    cmd = [
        sys.executable, "scripts/conformal.py",
        "--input", str(scored_file),
        "--alpha", str(alpha),
        "--output", str(out_path),
        "--sweep",
    ]

    rc = run_cmd(cmd, "Conformal thresholding")
    if rc != 0:
        print(f"WARNING: Conformal failed (exit code {rc})")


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
    parser.add_argument("--sections", type=str, nargs="+", default=ALL_SECTIONS,
                        help="Sections to extract (default: all 8)")
    parser.add_argument("--alpha", type=float, default=0.1,
                        help="Conformal miscoverage rate (default: 0.1)")
    parser.add_argument("--checkpoint-dir", type=str, default=None,
                        help="Checkpoint directory (default: checkpoints/gpt-4.1-{num_drugs})")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (default: same as checkpoint-dir)")
    parser.add_argument("--factscore-model", type=str, default="gpt-5-mini",
                        help="Model for factscore verification (default: gpt-5-mini)")
    parser.add_argument("--factscore-mode", type=str, default="batch",
                        choices=["sync", "batch"],
                        help="FactScore mode (default: batch)")
    parser.add_argument("--skip-extraction", action="store_true",
                        help="Skip extraction step (use existing results)")
    parser.add_argument("--only-extraction", action="store_true",
                        help="Only run extraction, skip factscore + conformal")
    parser.add_argument("--skip-factscore", action="store_true",
                        help="Skip factscore step (use existing scored results)")
    args = parser.parse_args()

    # Set defaults based on num_drugs
    if args.checkpoint_dir is None:
        args.checkpoint_dir = f"checkpoints/gpt-4.1-{args.num_drugs}"
    if args.output_dir is None:
        args.output_dir = args.checkpoint_dir

    print("=" * 70)
    print("FDA Drug Label Extraction Pipeline")
    print(f"  Drugs: {args.num_drugs}")
    print(f"  Sections: {', '.join(args.sections)}")
    print(f"  Extraction model: {EXTRACTION_MODEL['name']}")
    print(f"  FactScore model: {args.factscore_model} ({args.factscore_mode})")
    print(f"  Alpha: {args.alpha}")
    print(f"  Checkpoint dir: {args.checkpoint_dir}")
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
        results_file = find_latest_results(args.checkpoint_dir)
        if not results_file:
            print("ERROR: No existing extraction results found!")
            return 1
        print(f"  Using: {results_file}")
    else:
        results_file = run_extraction(args.num_drugs, args.sections, args.checkpoint_dir)

    step_timings["extraction_seconds"] = round(time.time() - step1_start, 1)

    if not results_file:
        print("ERROR: No extraction results available.")
        return 1

    if args.only_extraction:
        print("\nExtraction complete (--only-extraction). Stopping here.")
        return 0

    # Step 2: FactScore
    step2_start = time.time()
    if args.skip_factscore:
        print("\nSkipping factscore (--skip-factscore)")
        out_name = results_file.stem + "_with_factscore.json"
        scored_file = Path(args.output_dir) / out_name
        if not scored_file.exists():
            print("ERROR: No scored file found!")
            return 1
        print(f"  Using: {scored_file}")
    else:
        scored_file = run_factscore(results_file, args.output_dir,
                                     args.factscore_model, args.factscore_mode)

    step_timings["factscore_seconds"] = round(time.time() - step2_start, 1)

    if not scored_file:
        print("ERROR: No scored results available.")
        return 1

    # Step 3: Conformal
    step3_start = time.time()
    run_conformal(scored_file, args.output_dir, args.alpha)
    step_timings["conformal_seconds"] = round(time.time() - step3_start, 1)

    total_seconds = round(time.time() - pipeline_start, 1)

    # Save pipeline manifest
    manifest = {
        "pipeline": "extract → factscore → conformal",
        "completed_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "total_seconds": total_seconds,
        "step_timings": step_timings,
        "config": {
            "num_drugs": args.num_drugs,
            "sections": args.sections,
            "alpha": args.alpha,
            "extraction_model": EXTRACTION_MODEL["model"],
            "factscore_model": args.factscore_model,
            "factscore_mode": args.factscore_mode,
            "source_file": SOURCE_FILE,
        },
        "extraction_file": str(results_file),
        "scored_file": str(scored_file) if scored_file else None,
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
