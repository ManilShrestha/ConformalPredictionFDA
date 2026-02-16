"""
FactScore Verification for FDA Drug Label Extractions

Verifies each extracted entity against the original FDA label source text
using an LLM to produce a factscore (0-3) with explanation.

Scoring:
- 0: NOT VERIFIED - Claim not found or contradicted
- 1: INFERRED - Implied but not explicitly stated
- 2: PARTIALLY VERIFIED - Some aspects supported but incomplete
- 3: FULLY VERIFIED - Explicitly and completely stated
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# -------------------------
# LOGGING SETUP
# -------------------------
def setup_logging(log_dir: str = "logs") -> logging.Logger:
    """Set up logging with both file and console handlers."""
    Path(log_dir).mkdir(exist_ok=True)

    now = datetime.now()
    date_str = now.strftime("%y%m%d")
    unix_ts = int(now.timestamp())
    log_filename = f"{log_dir}/factscore_{date_str}_{unix_ts}.log"

    logger = logging.getLogger("factscore")
    logger.setLevel(logging.DEBUG)
    logger.handlers = []

    # File handler
    file_handler = logging.FileHandler(log_filename, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_format = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(file_format)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%H:%M:%S'
    )
    console_handler.setFormatter(console_format)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.info(f"Logging to: {log_filename}")
    return logger


logger = logging.getLogger("factscore")

# -------------------------
# CONFIG
# -------------------------
CHECKPOINT_DIR = "checkpoints"
SOURCE_FILE = "asthma_indicated.json"

# Map section names to their field names in the source data
SECTION_FIELD_MAP = {
    "indications_and_usage": "indications_and_usage",
    "adverse_reactions": "adverse_reactions",
    "drug_interactions": "drug_interactions",
    "contraindications": "contraindications",
    "dosage_and_administration": "dosage_and_administration",
    "warnings_and_precautions": ["warnings", "precautions"],  # Combined
}

# -------------------------
# PROMPTS
# -------------------------
FACTSCORE_SYSTEM_PROMPT = """You are a medical fact verification system. Your task is to verify if claims about drugs are supported by FDA label source text.

You must return valid JSON only, no other text."""

FACTSCORE_PROMPT = """Verify if the following claim about a drug is supported by the FDA label source text.

SCORING:
- 0: NOT VERIFIED - Claim not found or contradicted by the source
- 1: INFERRED - The claim is implied but not explicitly stated
- 2: PARTIALLY VERIFIED - Some aspects of the claim are supported but incomplete
- 3: FULLY VERIFIED - The claim is explicitly and completely stated in the source

CLAIM:
{atomic_statement}

SOURCE TEXT ({section}):
{source_text}

Return JSON only:
{{"factscore": <0-3>, "explanation": "<1-2 sentence explanation>"}}"""


# -------------------------
# HELPER FUNCTIONS
# -------------------------
def load_json(filepath: str) -> dict:
    """Load JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def build_source_index(source_file: str) -> dict:
    """
    Build an index from drug_id to section texts.
    Returns: {drug_id: {section_name: text, ...}, ...}
    """
    logger.info(f"Loading source data from {source_file}...")
    data = load_json(source_file)

    index = {}
    for drug in data.get("results", []):
        drug_id = drug.get("id")
        if not drug_id:
            continue

        index[drug_id] = {}

        for section_name, field_name in SECTION_FIELD_MAP.items():
            if isinstance(field_name, list):
                # Combined sections (e.g., warnings_and_precautions)
                combined_parts = []
                for fname in field_name:
                    field_data = drug.get(fname, [])
                    if field_data:
                        text = " ".join(field_data) if isinstance(field_data, list) else str(field_data)
                        if text.strip():
                            combined_parts.append(f"{fname.upper()}:\n{text}")
                index[drug_id][section_name] = "\n\n".join(combined_parts)
            else:
                # Single field
                field_data = drug.get(field_name, [])
                if field_data:
                    text = " ".join(field_data) if isinstance(field_data, list) else str(field_data)
                    index[drug_id][section_name] = text
                else:
                    index[drug_id][section_name] = ""

    logger.info(f"Indexed {len(index)} drugs from source data")
    return index


def generate_atomic_statement(entity: dict) -> str:
    """Generate a simple atomic statement for verification."""
    drug_name = entity.get("drug_name", "Unknown")
    entity_type = entity.get("type", "entity")
    entity_name = entity.get("name", "")

    return f"{drug_name} has {entity_type} '{entity_name}'."


def create_batch_tasks(extractions: dict, source_index: dict, output_file: str) -> tuple[str, int]:
    """
    Create JSONL batch file for OpenAI Batch API.
    Returns (batch_file_path, task_count).
    """
    tasks = []
    results = extractions.get("results", [])

    for idx, entity in enumerate(results):
        drug_id = entity.get("drug_id")
        section = entity.get("section")

        if not drug_id or not section:
            logger.warning(f"Entity {idx} missing drug_id or section, skipping")
            continue

        # Get source text
        source_text = source_index.get(drug_id, {}).get(section, "")
        if not source_text:
            logger.debug(f"No source text for drug_id={drug_id}, section={section}")
            continue

        # Truncate source text if too long (keep under token limits)
        if len(source_text) > 8000:
            source_text = source_text[:8000] + "..."

        # Generate atomic statement
        atomic_statement = generate_atomic_statement(entity)

        # Build prompt
        prompt = FACTSCORE_PROMPT.format(
            atomic_statement=atomic_statement,
            section=section,
            source_text=source_text
        )

        task = {
            "custom_id": str(idx),  # Use index to map back to entity
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": "gpt-4o-mini",  # Cost-effective for verification
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": FACTSCORE_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ]
            }
        }
        tasks.append(task)

    # Write JSONL
    with open(output_file, "w") as f:
        for task in tasks:
            f.write(json.dumps(task) + "\n")

    logger.info(f"Created batch file with {len(tasks)} tasks: {output_file}")
    return output_file, len(tasks)


def submit_batch_job(client: OpenAI, batch_file: str) -> str:
    """Submit batch job and return batch_id."""
    # Upload file
    with open(batch_file, "rb") as f:
        file_obj = client.files.create(file=f, purpose="batch")

    logger.debug(f"Uploaded batch file: {file_obj.id}")

    # Create batch
    batch = client.batches.create(
        input_file_id=file_obj.id,
        endpoint="/v1/chat/completions",
        completion_window="24h"
    )

    logger.info(f"Submitted batch job: {batch.id}")
    return batch.id


def parse_batch_results(results_text: str) -> dict:
    """
    Parse JSONL batch results.
    Returns: {custom_id: {"factscore": int, "explanation": str}, ...}
    """
    parsed = {}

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
                    content = choices[0].get("message", {}).get("content", "{}")
                    try:
                        factscore_result = json.loads(content)
                        parsed[custom_id] = {
                            "factscore": factscore_result.get("factscore", 0),
                            "explanation": factscore_result.get("explanation", "")
                        }
                    except json.JSONDecodeError:
                        logger.warning(f"JSON parse failed for {custom_id}")
                        parsed[custom_id] = {"factscore": 0, "explanation": "Parse error"}
            else:
                logger.warning(f"Non-200 response for {custom_id}: {response.get('status_code')}")
                parsed[custom_id] = {"factscore": 0, "explanation": "API error"}

        except Exception as e:
            logger.error(f"Error parsing batch result: {e}")

    return parsed


def merge_results(extractions: dict, factscore_results: dict, output_file: str):
    """Merge factscore results back into extractions and save."""
    results = extractions.get("results", [])

    verified_count = 0
    for idx, entity in enumerate(results):
        custom_id = str(idx)

        # Generate atomic statement (always add this)
        entity["atomic_statement"] = generate_atomic_statement(entity)

        if custom_id in factscore_results:
            fs_data = factscore_results[custom_id]
            entity["factscore"] = fs_data["factscore"]
            entity["factscore_explanation"] = fs_data["explanation"]
            verified_count += 1
        else:
            # No result for this entity
            entity["factscore"] = None
            entity["factscore_explanation"] = "Not verified (no source text or skipped)"

    # Save output
    output_data = {
        "results": results,
        "factscore_metadata": {
            "verified_count": verified_count,
            "total_count": len(results),
            "timestamp": datetime.now().isoformat()
        }
    }

    with open(output_file, "w") as f:
        json.dump(output_data, f, indent=2, default=str)

    logger.info(f"Merged {verified_count}/{len(results)} entities with factscores")
    logger.info(f"Output saved to: {output_file}")

    # Print score distribution
    score_dist = {0: 0, 1: 0, 2: 0, 3: 0, None: 0}
    for entity in results:
        score = entity.get("factscore")
        if score in score_dist:
            score_dist[score] += 1
        else:
            score_dist[None] += 1

    logger.info("FactScore distribution:")
    logger.info(f"  0 (Not verified):      {score_dist[0]}")
    logger.info(f"  1 (Inferred):          {score_dist[1]}")
    logger.info(f"  2 (Partially verified): {score_dist[2]}")
    logger.info(f"  3 (Fully verified):    {score_dist[3]}")
    if score_dist[None] > 0:
        logger.info(f"  None (Skipped):        {score_dist[None]}")


# -------------------------
# MAIN
# -------------------------
def main():
    global logger

    parser = argparse.ArgumentParser(description="FactScore Verification for FDA Drug Extractions")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to extraction results JSON file")
    parser.add_argument("--source", type=str, default=SOURCE_FILE,
                        help=f"Path to source FDA data (default: {SOURCE_FILE})")
    parser.add_argument("--output", type=str, default=None,
                        help="Output file path (default: checkpoints/extraction_results_with_factscore.json)")
    args = parser.parse_args()

    # Setup
    logger = setup_logging()
    logger.info("FactScore Verification Pipeline")
    logger.info(f"Input: {args.input}")
    logger.info(f"Source: {args.source}")

    # Set output path
    output_file = args.output or f"{CHECKPOINT_DIR}/extraction_results_with_factscore.json"
    logger.info(f"Output: {output_file}")

    # Ensure checkpoint dir exists
    Path(CHECKPOINT_DIR).mkdir(exist_ok=True)

    # Initialize OpenAI client
    client = OpenAI()

    # Load data
    logger.info("Loading extraction results...")
    extractions = load_json(args.input)
    logger.info(f"Loaded {len(extractions.get('results', []))} entities")

    # Build source index
    source_index = build_source_index(args.source)

    # Create batch tasks
    batch_file = f"{CHECKPOINT_DIR}/factscore_batch_tasks.jsonl"
    batch_file, task_count = create_batch_tasks(extractions, source_index, batch_file)

    if task_count == 0:
        logger.error("No tasks created, exiting")
        return

    # Submit batch job
    batch_id = submit_batch_job(client, batch_file)
    logger.info(f"Batch job submitted: {batch_id}")
    logger.info(f"Tasks: {task_count} entities to verify")
    logger.info("Polling for completion (checking every 60 seconds)...")

    # Poll for completion
    while True:
        time.sleep(60)
        try:
            batch = client.batches.retrieve(batch_id)
            completed = batch.request_counts.completed
            total = batch.request_counts.total
            failed = batch.request_counts.failed

            logger.info(f"Status: {batch.status} ({completed}/{total} completed, {failed} failed)")

            if batch.status == "completed":
                logger.info("Batch completed! Downloading results...")

                # Download results
                result_content = client.files.content(batch.output_file_id)

                # Save raw results
                raw_results_file = f"{CHECKPOINT_DIR}/factscore_raw_results_{batch_id}.jsonl"
                with open(raw_results_file, "w") as f:
                    f.write(result_content.text)
                logger.info(f"Raw results saved to: {raw_results_file}")

                # Parse results
                factscore_results = parse_batch_results(result_content.text)
                logger.info(f"Parsed {len(factscore_results)} factscore results")

                # Merge and save
                merge_results(extractions, factscore_results, output_file)

                logger.info("FactScore verification complete!")
                break

            elif batch.status == "failed":
                logger.error("Batch failed!")
                if batch.errors:
                    logger.error(f"Errors: {batch.errors}")
                break

            elif batch.status in ["expired", "cancelled"]:
                logger.warning(f"Batch {batch.status}!")
                break

        except Exception as e:
            logger.error(f"Error checking status: {e}")
            # Continue polling


if __name__ == "__main__":
    main()
