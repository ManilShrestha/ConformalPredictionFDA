#!/usr/bin/env python3
"""FactScore verification for FDA drug label extractions.

Verifies each extracted entity against the original FDA label source text
using an LLM to produce a factscore (0-3).

Supports two modes:
- sync: Real-time API calls via ThreadPoolExecutor (DeepSeek or OpenAI)
- batch: OpenAI Batch API for large-scale scoring (OpenAI only)

Scoring:
- 0: NOT VERIFIED — claim not found or contradicted
- 1: INFERRED — implied but not explicitly stated
- 2: PARTIALLY VERIFIED — some aspects supported but incomplete
- 3: FULLY VERIFIED — explicitly and completely stated

Usage:
    # Sync mode (original, works with DeepSeek or OpenAI)
    python scripts/factscore.py \
        --extraction-file checkpoints/gpt-4.1/extraction_results_*.json \
        --source asthma_indicated.json \
        --provider deepseek --mode sync

    # Batch mode (OpenAI Batch API, much faster for large runs)
    python scripts/factscore.py \
        --extraction-file checkpoints/gpt-4.1/extraction_results_*.json \
        --source asthma_indicated.json \
        --provider openai --model gpt-5-mini --mode batch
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
    """Build an atomic claim from an entity dict.

    Uses section-specific templates to produce accurate claims,
    especially for sections where entities have structured fields
    (e.g., pediatric_use with recommendation=not_established).
    """
    # Section-specific claim builders
    if section == "pediatric_use":
        age = entity.get("age_group", "unknown age group")
        rec = entity.get("recommendation", "")
        indication = entity.get("indication")
        dosing = entity.get("dosing_info")
        # Build indication qualifier
        ind_str = f" for {indication}" if indication and indication != "general" else ""
        if rec == "not_established":
            return (f"The safety and effectiveness of {drug_name}{ind_str} in pediatric patients "
                    f"aged {age} have not been established.")
        elif rec == "not_recommended":
            return f"{drug_name} is not recommended{ind_str} for pediatric patients aged {age}."
        elif rec == "contraindicated":
            return f"{drug_name} is contraindicated{ind_str} in pediatric patients aged {age}."
        elif rec == "approved":
            claim = f"{drug_name} is approved for use{ind_str} in pediatric patients aged {age}."
            if dosing:
                claim += f" Dosing: {dosing}."
            return claim
        else:
            return f"{drug_name} has pediatric use information{ind_str} for patients aged {age}: {rec}."

    if section == "geriatric_use":
        rec = entity.get("recommendation", "")
        dosing_adj = entity.get("dosing_adjustment")
        monitoring = entity.get("monitoring")
        claim = f"{drug_name} has the following geriatric use recommendation: {rec}."
        if dosing_adj:
            claim += f" Dosing adjustment: {dosing_adj}."
        if monitoring:
            claim += f" Monitoring: {monitoring}."
        return claim

    if section == "pregnancy":
        risk = entity.get("risk_summary", "")
        cat = entity.get("pregnancy_category")
        claim = f"{drug_name} has the following pregnancy risk information: {risk}."
        if cat:
            claim = f"{drug_name} is pregnancy category {cat}. {claim}"
        return claim

    if section == "contraindications":
        condition = entity.get("condition", "")
        reason = entity.get("reason")
        claim = f"{drug_name} is contraindicated in patients with {condition}."
        if reason:
            claim += f" Reason: {reason}."
        return claim

    # Default: use the ENTITY_TYPE_MAP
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
# Verification — Sync Mode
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
# Verification — Batch Mode (OpenAI Batch API)
# ---------------------------------------------------------------------------

MAX_BATCH_TASKS = 25_000  # OpenAI limit: 50K requests / 200MB per batch


def _build_batch_tasks(
    entities: list[dict],
    source_index: dict,
    model: str,
    batch_file_prefix: str,
) -> list[str]:
    """Create JSONL batch file(s) with one task per sub-entity.

    Splits into multiple files if tasks exceed MAX_BATCH_TASKS.
    custom_id format: "{row_idx}_{sub_entity_idx}"

    Returns list of batch file paths.
    """
    tasks = []
    skipped = 0

    for row_idx, entity in enumerate(entities):
        drug_id = entity.get("drug_id", "")
        section = entity.get("section", "")
        drug_name = entity.get("drug_name", "Unknown")

        source_text = source_index.get(drug_id, {}).get(section, "")
        if not source_text:
            skipped += 1
            continue

        sub_entities = entity.get("entities", [])
        if not sub_entities:
            skipped += 1
            continue

        for sub_idx, sub_entity in enumerate(sub_entities):
            claim = make_atomic_statement(sub_entity, drug_name, section)
            sub_entity["atomic_statement"] = claim

            prompt = FACTSCORE_PROMPT.format(
                claim=claim,
                section=section,
                source_text=source_text[:8000],
            )

            body = {
                "model": model,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": FACTSCORE_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
            }
            # gpt-5 family doesn't support temperature=0
            if not model.startswith("gpt-5"):
                body["temperature"] = 0

            task = {
                "custom_id": f"{row_idx}_{sub_idx}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": body,
            }
            tasks.append(task)

    if skipped:
        logger.info(f"  Skipped {skipped} rows (no source text or no entities)")
    logger.info(f"  {len(tasks)} sub-entities to verify")

    # Split into chunks and write separate JSONL files
    batch_files = []
    n_chunks = max(1, (len(tasks) + MAX_BATCH_TASKS - 1) // MAX_BATCH_TASKS)

    if n_chunks == 1:
        # Single file — use prefix directly
        with open(batch_file_prefix, "w") as f:
            for task in tasks:
                f.write(json.dumps(task) + "\n")
        batch_files.append(batch_file_prefix)
        logger.info(f"  Created batch file with {len(tasks)} tasks: {batch_file_prefix}")
    else:
        logger.info(f"  Splitting {len(tasks)} tasks into {n_chunks} batches of ~{MAX_BATCH_TASKS}")
        base = batch_file_prefix.replace(".jsonl", "")
        for chunk_idx in range(n_chunks):
            start = chunk_idx * MAX_BATCH_TASKS
            end = min(start + MAX_BATCH_TASKS, len(tasks))
            chunk = tasks[start:end]
            chunk_file = f"{base}_part{chunk_idx + 1}.jsonl"
            with open(chunk_file, "w") as f:
                for task in chunk:
                    f.write(json.dumps(task) + "\n")
            batch_files.append(chunk_file)
            logger.info(f"  Part {chunk_idx + 1}/{n_chunks}: {len(chunk)} tasks → {chunk_file}")

    return batch_files


def _submit_batch(client: OpenAI, batch_file: str) -> str:
    """Upload JSONL and submit batch job. Returns batch_id."""
    with open(batch_file, "rb") as f:
        file_obj = client.files.create(file=f, purpose="batch")
    logger.info(f"  Uploaded batch file: {file_obj.id}")

    batch = client.batches.create(
        input_file_id=file_obj.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    logger.info(f"  Submitted batch job: {batch.id}")
    return batch.id


def _poll_batch(client: OpenAI, batch_id: str, poll_interval: int = 30) -> dict:
    """Poll batch until complete. Returns batch object dict."""
    logger.info(f"  Polling batch {batch_id} every {poll_interval}s...")

    while True:
        batch = client.batches.retrieve(batch_id)
        status = batch.status
        completed = batch.request_counts.completed if batch.request_counts else 0
        total = batch.request_counts.total if batch.request_counts else 0
        failed = batch.request_counts.failed if batch.request_counts else 0

        logger.info(f"  Batch status: {status} ({completed}/{total} done, {failed} failed)")

        if status == "completed":
            return {
                "status": status,
                "output_file_id": batch.output_file_id,
                "completed": completed,
                "total": total,
                "failed": failed,
            }
        elif status in ("failed", "expired", "cancelled"):
            error_msg = str(batch.errors) if batch.errors else "Unknown error"
            raise RuntimeError(f"Batch {batch_id} {status}: {error_msg}")

        time.sleep(poll_interval)


def _parse_batch_results(client: OpenAI, output_file_id: str) -> dict:
    """Download and parse batch results. Returns {custom_id: {factscore, explanation}}."""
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
                        logger.warning(f"JSON parse failed for {custom_id}")
                        parsed[custom_id] = {"factscore": 0, "explanation": "Parse error"}
                        errors += 1
            else:
                logger.warning(f"Non-200 for {custom_id}: {response.get('status_code')}")
                parsed[custom_id] = {"factscore": 0, "explanation": "API error"}
                errors += 1
        except Exception as e:
            logger.error(f"Error parsing batch line: {e}")
            errors += 1

    if errors:
        logger.warning(f"  {errors} errors during batch result parsing")
    logger.info(f"  Parsed {len(parsed)} results from batch")
    return parsed


def _merge_batch_results(entities: list[dict], batch_results: dict):
    """Merge batch results back into entities in-place."""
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
                sub_entity["factscore_explanation"] = "No batch result"
                missing += 1

        # Aggregate row-level score
        if scores:
            entity["factscore_avg"] = round(sum(scores) / len(scores), 2)
            entity["factscore_note"] = f"Avg of {len(scores)} entities"
        else:
            entity["factscore_avg"] = None
            entity["factscore_note"] = "No scores"

    logger.info(f"  Merged: {matched} matched, {missing} missing")


def score_all_entities_batch(
    entities: list[dict],
    source_index: dict,
    scorer: FactScorer,
    output_dir: str,
    poll_interval: int = 30,
    batch_state_file: str | None = None,
) -> list[dict]:
    """Score all entities using OpenAI Batch API.

    Automatically splits into multiple batches if >25K tasks (OpenAI limits:
    50K requests / 200MB per batch file / 40M enqueued tokens).
    Batches are submitted sequentially (submit → poll → next) to stay within
    the enqueued token limit.
    """

    # Check for resume: if batch state file exists, resume from saved state
    state = {}
    if batch_state_file and Path(batch_state_file).exists():
        try:
            state = load_json(batch_state_file)
            if state.get("batch_files"):
                logger.info(f"  Resuming: {len(state.get('completed_ids', []))} of "
                            f"{len(state['batch_files'])} batches done")
        except Exception:
            state = {}

    batch_files = state.get("batch_files", [])
    completed_ids = state.get("completed_ids", [])  # list of {batch_id, output_file_id}

    if not batch_files:
        # Build batch files (may be split into multiple)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_file_prefix = os.path.join(output_dir, f"factscore_batch_tasks_{ts}.jsonl")
        batch_files = _build_batch_tasks(entities, source_index, scorer.model, batch_file_prefix)

        # Save initial state
        if batch_state_file:
            with open(batch_state_file, "w") as f:
                json.dump({
                    "batch_files": batch_files,
                    "completed_ids": [],
                    "submitted_at": datetime.now().isoformat(),
                }, f)

    # Process batches sequentially: submit → poll → collect → next
    completed_file_set = {c["batch_file"] for c in completed_ids}
    all_batch_results = {}

    # First, re-download results from already-completed batches
    for c in completed_ids:
        logger.info(f"  Re-downloading completed batch: {c['batch_id']}")
        partial = _parse_batch_results(scorer.client, c["output_file_id"])
        all_batch_results.update(partial)

    # Process remaining batches one at a time
    for i, bf in enumerate(batch_files):
        if bf in completed_file_set:
            continue

        logger.info(f"  Submitting batch {i + 1}/{len(batch_files)}: {bf}")
        batch_id = _submit_batch(scorer.client, bf)

        logger.info(f"  Polling batch {i + 1}/{len(batch_files)}: {batch_id}")
        batch_info = _poll_batch(scorer.client, batch_id, poll_interval)

        partial = _parse_batch_results(scorer.client, batch_info["output_file_id"])
        all_batch_results.update(partial)

        completed_ids.append({
            "batch_file": bf,
            "batch_id": batch_id,
            "output_file_id": batch_info["output_file_id"],
        })

        # Update state file after each batch completes (for resume)
        if batch_state_file:
            with open(batch_state_file, "w") as f:
                json.dump({
                    "batch_files": batch_files,
                    "completed_ids": completed_ids,
                    "submitted_at": state.get("submitted_at", datetime.now().isoformat()),
                }, f)

        logger.info(f"  Batch {i + 1}/{len(batch_files)} done. "
                     f"Running total: {len(all_batch_results)} results")

    logger.info(f"  Total results across all batches: {len(all_batch_results)}")

    # Merge all results into entities
    _merge_batch_results(entities, all_batch_results)

    # Clean up state file after successful merge
    if batch_state_file and Path(batch_state_file).exists():
        Path(batch_state_file).unlink()

    return entities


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
    parser.add_argument("--mode", type=str, default="sync", choices=["sync", "batch"],
                        help="Scoring mode: sync (real-time) or batch (OpenAI Batch API)")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="Concurrent API workers for sync mode (default: 4)")
    parser.add_argument("--poll-interval", type=int, default=30,
                        help="Seconds between batch status polls (default: 30)")
    parser.add_argument("--output-dir", type=str, default="checkpoints",
                        help="Output directory for scored files")
    parser.add_argument("--log-dir", type=str, default="logs")
    args = parser.parse_args()

    logger = setup_logging(args.log_dir)
    logger.info("=" * 70)
    logger.info("FactScore Verification Pipeline")
    logger.info("=" * 70)
    logger.info(f"Provider: {args.provider}")
    logger.info(f"Mode: {args.mode}")
    logger.info(f"Source: {args.source}")

    # Validate batch mode requires openai
    if args.mode == "batch" and args.provider != "openai":
        logger.error("Batch mode requires --provider openai")
        return 1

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

        # Score using appropriate mode
        if args.mode == "batch":
            batch_state = os.path.join(args.output_dir, filepath.stem + "_batch_state.json")
            scored = score_all_entities_batch(
                entities,
                source_index,
                scorer,
                output_dir=args.output_dir,
                poll_interval=args.poll_interval,
                batch_state_file=batch_state,
            )
        else:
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
                "mode": args.mode,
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
