#!/usr/bin/env python3
"""FactScore verification for FDA drug label extractions.

Verifies each extracted entity against the original FDA label source text
using DeepSeek (sync) to produce a factscore (0-3).

Scoring:
- 0: NOT VERIFIED — claim not found or contradicted
- 1: INFERRED — implied but not explicitly stated
- 2: PARTIALLY VERIFIED — some aspects supported but incomplete
- 3: FULLY VERIFIED — explicitly and completely stated

Usage:
    python scripts/factscore.py \
        --extraction-dir checkpoints/ \
        --source asthma_indicated.json \
        --provider deepseek \
        --num-workers 4
"""

import argparse
import json
import logging
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def setup_logging(log_dir: str = "logs") -> logging.Logger:
    Path(log_dir).mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = f"{log_dir}/factscore_{ts}.log"

    logger = logging.getLogger("factscore")
    logger.setLevel(logging.DEBUG)
    logger.handlers = []

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s"))

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%H:%M:%S"))

    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.info(f"Logging to {log_file}")
    return logger


logger = logging.getLogger("factscore")

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
FACTSCORE_SYSTEM = (
    "You are a medical fact verification system. "
    "Verify if claims about drugs are supported by FDA label source text. "
    "Return valid JSON only."
)

FACTSCORE_PROMPT = """Verify if the following claim about a drug is supported by the FDA label source text.

SCORING:
- 0: NOT VERIFIED — Claim not found or contradicted by the source
- 1: INFERRED — The claim is implied but not explicitly stated
- 2: PARTIALLY VERIFIED — Some aspects of the claim are supported but incomplete
- 3: FULLY VERIFIED — The claim is explicitly and completely stated in the source

CLAIM:
{claim}

SOURCE TEXT ({section}):
{source_text}

Return JSON only:
{{"factscore": <0-3>, "explanation": "<1-2 sentence explanation>"}}"""

# Entity-key → human-readable type for atomic statements
ENTITY_TYPE_MAP = {
    "indications_and_usage": ("condition", "indication"),
    "adverse_reactions": ("event", "adverse reaction"),
    "drug_interactions": ("interacting_drug", "drug interaction with"),
    "contraindications": ("condition", "contraindication"),
    "warnings": ("warning", "warning"),
    "pregnancy": ("risk_summary", "pregnancy risk"),
    "pediatric_use": ("age_group", "pediatric use for"),
    "geriatric_use": ("recommendation", "geriatric recommendation"),
}

# Map section names in source JSON to the extraction section names
SECTION_FIELD_MAP = {
    "indications_and_usage": "indications_and_usage",
    "adverse_reactions": "adverse_reactions",
    "drug_interactions": "drug_interactions",
    "contraindications": "contraindications",
    "warnings": ["warnings", "precautions"],
    "pregnancy": "pregnancy",
    "pediatric_use": "pediatric_use",
    "geriatric_use": "geriatric_use",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_json(path: str):
    with open(path) as f:
        return json.load(f)


def build_source_index(source_file: str) -> dict:
    """Build {drug_id: {section: text}} from FDA source JSON."""
    data = load_json(source_file)
    index = {}
    for drug in data.get("results", []):
        drug_id = drug.get("id")
        if not drug_id:
            continue
        index[drug_id] = {}
        for section, field in SECTION_FIELD_MAP.items():
            if isinstance(field, list):
                parts = []
                for f in field:
                    fd = drug.get(f, [])
                    if fd:
                        text = " ".join(fd) if isinstance(fd, list) else str(fd)
                        if text.strip():
                            parts.append(f"{f.upper()}:\n{text}")
                index[drug_id][section] = "\n\n".join(parts)
            else:
                fd = drug.get(field, [])
                if fd:
                    text = " ".join(fd) if isinstance(fd, list) else str(fd)
                    index[drug_id][section] = text
                else:
                    index[drug_id][section] = ""
    logger.info(f"Indexed {len(index)} drugs from {source_file}")
    return index


def make_atomic_statement(entity: dict, drug_name: str, section: str) -> str:
    """Build an atomic claim from an entity dict."""
    key, type_label = ENTITY_TYPE_MAP.get(section, (None, "entity"))
    if key and key in entity:
        name = entity[key]
    else:
        name = entity.get("name", entity.get("text_span", str(entity)))
    return f"{drug_name} has {type_label} '{name}'."


def strip_markdown_json(content: str) -> str:
    """Strip markdown fences from JSON (DeepSeek wraps JSON in ```json ... ```)."""
    if not content:
        return ""
    s = content.strip()
    if s.startswith("```"):
        s = re.sub(r"^```\w*\n?", "", s)
        s = re.sub(r"\n?```\s*$", "", s)
    return s.strip()


def discover_extraction_files(extraction_dir: str) -> list[Path]:
    """Find all extraction_results_*.json files."""
    d = Path(extraction_dir)
    files = sorted(d.glob("extraction_results_*.json"))
    # Exclude files that already contain factscores
    return [f for f in files if "factscore" not in f.name]


def load_extraction_results(filepath: Path) -> list[dict]:
    """Load extraction results and flatten into per-entity rows."""
    data = load_json(str(filepath))
    results = data.get("results", [])
    return results


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

class FactScorer:
    """Verify entities against source text using an LLM."""

    def __init__(self, provider: str = "deepseek", model: str | None = None,
                 api_key: str | None = None, max_retries: int = 3):
        self.provider = provider
        self.max_retries = max_retries

        if provider == "deepseek":
            self.model = model or "deepseek-chat"
            key = api_key or os.getenv("DEEPSEEK_API_KEY")
            self.client = OpenAI(api_key=key, base_url="https://api.deepseek.com")
        elif provider == "openai":
            self.model = model or "gpt-4.1-mini"
            key = api_key or os.getenv("OPENAI_API_KEY")
            self.client = OpenAI(api_key=key)
        else:
            raise ValueError(f"Unsupported factscore provider: {provider}")

    def score_entity(self, claim: str, section: str, source_text: str) -> dict:
        """Return full scoring result with raw response and metadata."""
        prompt = FACTSCORE_PROMPT.format(
            claim=claim,
            section=section,
            source_text=source_text[:8000],
        )

        for attempt in range(self.max_retries):
            try:
                t0 = time.time()
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": FACTSCORE_SYSTEM},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0,
                )
                latency_ms = round((time.time() - t0) * 1000)

                content = resp.choices[0].message.content
                clean = strip_markdown_json(content)
                result = json.loads(clean)

                # Extract usage
                usage = None
                if hasattr(resp, "usage") and resp.usage:
                    u = resp.usage
                    usage = {
                        "prompt_tokens": getattr(u, "prompt_tokens", None),
                        "completion_tokens": getattr(u, "completion_tokens", None),
                        "total_tokens": getattr(u, "total_tokens", None),
                    }

                return {
                    "factscore": int(result.get("factscore", 0)),
                    "explanation": result.get("explanation", ""),
                    "raw_response": content,
                    "response_metadata": {
                        "model_id": getattr(resp, "model", self.model),
                        "latency_ms": latency_ms,
                        "usage": usage,
                        "finish_reason": getattr(resp.choices[0], "finish_reason", None),
                        "response_id": getattr(resp, "id", None),
                        "attempt": attempt + 1,
                    },
                }
            except Exception as e:
                if attempt < self.max_retries - 1:
                    time.sleep(1.0 * (2 ** attempt))
                else:
                    return {"factscore": 0, "explanation": f"Error: {e}",
                            "raw_response": None, "response_metadata": {"error": str(e), "attempt": attempt + 1}}


def score_all_entities(
    entities: list[dict],
    source_index: dict,
    scorer: FactScorer,
    num_workers: int = 4,
    checkpoint_file: str | None = None,
    checkpoint_interval: int = 50,
) -> list[dict]:
    """Score all entities, adding factscore fields in-place. Returns entities."""

    # Load existing checkpoint
    already_done: set[int] = set()
    if checkpoint_file and Path(checkpoint_file).exists():
        cp = load_json(checkpoint_file)
        already_done = {i for i, e in enumerate(cp.get("results", [])) if e.get("factscore") is not None}
        logger.info(f"Resuming: {len(already_done)} entities already scored")

    total = len(entities)
    scored = len(already_done)

    def _score_one(idx: int, entity: dict) -> tuple[int, dict]:
        drug_id = entity.get("drug_id", "")
        section = entity.get("section", "")
        drug_name = entity.get("drug_name", "Unknown")

        source_text = source_index.get(drug_id, {}).get(section, "")
        if not source_text:
            return idx, {"factscore": None, "explanation": "No source text"}

        # Build entity-level atomic claims
        entity_entities = entity.get("entities", [])
        if not entity_entities:
            return idx, {"factscore": None, "explanation": "No entities to verify"}

        # Score each sub-entity and aggregate (average)
        scores = []
        explanations = []
        for sub_entity in entity_entities:
            claim = make_atomic_statement(sub_entity, drug_name, section)
            sub_entity["atomic_statement"] = claim
            result = scorer.score_entity(claim, section, source_text)
            sub_entity["factscore"] = result["factscore"]
            sub_entity["factscore_explanation"] = result["explanation"]
            sub_entity["factscore_raw_response"] = result.get("raw_response")
            sub_entity["factscore_metadata"] = result.get("response_metadata")
            if result["factscore"] is not None:
                scores.append(result["factscore"])
                explanations.append(result["explanation"])

        if scores:
            avg = sum(scores) / len(scores)
            return idx, {"factscore": round(avg, 2), "explanation": f"Avg of {len(scores)} entities"}
        return idx, {"factscore": None, "explanation": "No scores computed"}

    # Use thread pool for concurrent API calls
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futures = {}
        for i, entity in enumerate(entities):
            if i in already_done:
                continue
            futures[pool.submit(_score_one, i, entity)] = i

        for future in as_completed(futures):
            idx, result = future.result()
            entities[idx]["factscore_avg"] = result["factscore"]
            entities[idx]["factscore_note"] = result["explanation"]
            scored += 1

            if scored % 10 == 0:
                logger.info(f"Progress: {scored}/{total} entities scored")

            # Periodic checkpoint
            if checkpoint_file and scored % checkpoint_interval == 0:
                _save_checkpoint(entities, checkpoint_file)
                logger.info(f"Checkpoint saved at {scored} entities")

    return entities


def _save_checkpoint(entities: list[dict], filepath: str):
    with open(filepath, "w") as f:
        json.dump({"results": entities, "last_saved": datetime.now().isoformat()}, f, indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global logger

    parser = argparse.ArgumentParser(description="FactScore verification for FDA drug extractions")
    parser.add_argument("--extraction-dir", type=str, default="checkpoints",
                        help="Directory containing extraction_results_*.json files")
    parser.add_argument("--extraction-file", type=str, default=None,
                        help="Specific extraction results file to score (overrides --extraction-dir)")
    parser.add_argument("--source", type=str, default="asthma_indicated.json",
                        help="Source FDA labels JSON")
    parser.add_argument("--provider", type=str, default="deepseek", choices=["deepseek", "openai"],
                        help="LLM provider for fact scoring (default: deepseek)")
    parser.add_argument("--model", type=str, default=None,
                        help="Model override")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="Concurrent API workers (default: 4)")
    parser.add_argument("--output-dir", type=str, default="checkpoints",
                        help="Output directory for scored files")
    parser.add_argument("--log-dir", type=str, default="logs")
    args = parser.parse_args()

    logger = setup_logging(args.log_dir)
    logger.info("=" * 70)
    logger.info("FactScore Verification Pipeline")
    logger.info("=" * 70)
    logger.info(f"Provider: {args.provider}")
    logger.info(f"Source: {args.source}")

    # Build source index
    source_index = build_source_index(args.source)

    # Initialize scorer
    scorer = FactScorer(provider=args.provider, model=args.model)
    logger.info(f"Scorer model: {scorer.model}")

    # Discover extraction files
    if args.extraction_file:
        files = [Path(args.extraction_file)]
    else:
        files = discover_extraction_files(args.extraction_dir)

    if not files:
        logger.error("No extraction result files found!")
        return 1

    logger.info(f"Found {len(files)} extraction file(s) to score")

    Path(args.output_dir).mkdir(exist_ok=True)

    for filepath in files:
        logger.info(f"\nScoring: {filepath.name}")

        entities = load_extraction_results(filepath)
        logger.info(f"  {len(entities)} result rows")

        # Count total sub-entities
        total_sub = sum(len(e.get("entities", [])) for e in entities)
        logger.info(f"  {total_sub} sub-entities to verify")

        # Output file
        out_name = filepath.stem + "_with_factscore.json"
        out_path = Path(args.output_dir) / out_name

        # Score
        scored = score_all_entities(
            entities,
            source_index,
            scorer,
            num_workers=args.num_workers,
            checkpoint_file=str(out_path),
            checkpoint_interval=50,
        )

        # Final save
        output = {
            "results": scored,
            "factscore_metadata": {
                "provider": args.provider,
                "model": scorer.model,
                "source_file": args.source,
                "extraction_file": str(filepath),
                "timestamp": datetime.now().isoformat(),
                "total_rows": len(scored),
                "total_entities": total_sub,
            },
        }
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2)
        logger.info(f"  Saved: {out_path}")

        # Print distribution
        all_scores = []
        for row in scored:
            for ent in row.get("entities", []):
                fs = ent.get("factscore")
                if fs is not None:
                    all_scores.append(fs)

        if all_scores:
            dist = {0: 0, 1: 0, 2: 0, 3: 0}
            for s in all_scores:
                dist[s] = dist.get(s, 0) + 1
            logger.info(f"  Score distribution (n={len(all_scores)}):")
            logger.info(f"    0 (Not verified):       {dist[0]}")
            logger.info(f"    1 (Inferred):           {dist[1]}")
            logger.info(f"    2 (Partially verified): {dist[2]}")
            logger.info(f"    3 (Fully verified):     {dist[3]}")

    logger.info("\nFactScore verification complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
