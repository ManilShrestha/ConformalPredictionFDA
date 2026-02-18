#!/usr/bin/env python3
"""Re-score pediatric_use entities with improved atomic statements."""

import json
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from scripts.factscore import (
    FactScorer, make_atomic_statement, build_source_index, setup_logging
)
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

load_dotenv()

logger = setup_logging("logs")

# Load the scored file
INPUT = "checkpoints/gpt-4.1-mini-sections2/extraction_results_20260216_085227_with_factscore.json"
SOURCE = "asthma_indicated.json"

with open(INPUT) as f:
    data = json.load(f)

results = data.get("results", [])
source_index = build_source_index(SOURCE)
scorer = FactScorer(provider="deepseek")

# Find pediatric_use results and re-score their entities
pediatric_results = [(i, r) for i, r in enumerate(results) if r.get("section") == "pediatric_use"]
logger.info(f"Found {len(pediatric_results)} pediatric_use results to re-score")

total_entities = sum(len(r.get("entities", [])) for _, r in pediatric_results)
logger.info(f"Total entities to re-score: {total_entities}")

scored = 0
for result_idx, result in pediatric_results:
    drug_id = result.get("drug_id", "")
    drug_name = result.get("drug_name", "Unknown")
    section = result.get("section", "")
    source_text = source_index.get(drug_id, {}).get(section, "")

    if not source_text:
        logger.warning(f"No source text for {drug_id}")
        continue

    entities = result.get("entities", [])
    for entity in entities:
        # Build new atomic statement
        old_claim = entity.get("atomic_statement", "")
        new_claim = make_atomic_statement(entity, drug_name, section)
        entity["atomic_statement_v1"] = old_claim
        entity["atomic_statement"] = new_claim

        # Re-score
        score_result = scorer.score_entity(new_claim, section, source_text)
        entity["factscore"] = score_result["factscore"]
        entity["factscore_explanation"] = score_result["explanation"]
        entity["factscore_raw_response"] = score_result.get("raw_response")
        entity["factscore_metadata"] = score_result.get("response_metadata")

        scored += 1
        if scored % 10 == 0:
            logger.info(f"Progress: {scored}/{total_entities}")

    # Update the aggregate factscore for this result
    scores = [e.get("factscore") for e in entities if e.get("factscore") is not None]
    if scores:
        result["factscore_avg"] = round(sum(scores) / len(scores), 2)
    results[result_idx] = result

# Save updated file
with open(INPUT, "w") as f:
    json.dump(data, f, indent=2)
logger.info(f"Saved updated results to {INPUT}")

# Print new distribution
all_scores = []
for _, r in pediatric_results:
    for e in r.get("entities", []):
        fs = e.get("factscore")
        if fs is not None:
            all_scores.append(fs)

dist = {0: 0, 1: 0, 2: 0, 3: 0}
for s in all_scores:
    dist[s] = dist.get(s, 0) + 1
logger.info(f"New pediatric_use score distribution (n={len(all_scores)}):")
logger.info(f"  0 (Not verified):       {dist[0]}")
logger.info(f"  1 (Inferred):           {dist[1]}")
logger.info(f"  2 (Partially verified): {dist[2]}")
logger.info(f"  3 (Fully verified):     {dist[3]}")
