#!/usr/bin/env python3
"""BERT-based NER extraction from FDA drug labels.

Zero-shot biomedical NER using pre-trained HuggingFace models.
Produces output compatible with the GPT extraction pipeline for comparison.

Usage:
    python scripts/extract_bert_ner.py \
        --input asthma_indicated.json \
        --num-drugs 100 \
        --model d4data/biomedical-ner-all \
        --sections indications_and_usage adverse_reactions \
        --device cuda:0
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from extraction.utils.bert_ner_utils import (
    bert_token_confidence,
    chunk_text,
    deduplicate_entities,
    merge_bio_entities,
)

logger = logging.getLogger("bert-ner")

# NER label → pipeline entity key mapping
SECTION_ENTITY_MAP = {
    "indications_and_usage": {
        "output_key": "condition",
        "ner_labels": {"Disease_disorder", "Sign_symptom"},
    },
    "adverse_reactions": {
        "output_key": "event",
        "ner_labels": {"Sign_symptom", "Disease_disorder", "Clinical_event"},
    },
}


def load_drugs(path: str, num_drugs: int):
    """Load drugs from JSON, matching extract.py pattern."""
    with open(path) as f:
        data = json.load(f)
    drugs = data if isinstance(data, list) else data.get("results", [])
    return drugs[:num_drugs]


def get_drug_id(drug: dict) -> str:
    return drug.get("id", "")


def get_drug_name(drug: dict) -> str:
    openfda = drug.get("openfda", {})
    brand = openfda.get("brand_name", [])
    if brand and isinstance(brand, list) and brand[0]:
        return brand[0]
    generic = openfda.get("generic_name", [])
    if generic and isinstance(generic, list) and generic[0]:
        return generic[0]
    return "Unknown"


def extract_entities_for_section(
    ner_pipeline,
    tokenizer,
    section_text: str,
    section_name: str,
    confidence_threshold: float,
    max_length: int = 510,
    stride: int = 128,
) -> list:
    """Run NER on a section and return filtered entities."""
    config = SECTION_ENTITY_MAP.get(section_name)
    if not config:
        return []

    # Chunk text for BERT's 512-token limit
    chunks = chunk_text(section_text, tokenizer, max_length, stride)
    if not chunks:
        return []

    # Run NER on each chunk
    all_raw_tokens = []
    for chunk in chunks:
        try:
            raw_results = ner_pipeline(chunk["text"])
        except Exception as e:
            logger.warning(f"NER failed on chunk: {e}")
            continue

        # Adjust character offsets to original text position
        for token in raw_results:
            token["start"] += chunk["char_offset"]
            token["end"] += chunk["char_offset"]
        all_raw_tokens.extend(raw_results)

    # Merge BIO tags into entity spans
    merged = merge_bio_entities(all_raw_tokens)

    # Deduplicate overlapping entities from sliding window
    deduped = deduplicate_entities(merged, section_text)

    # Filter by relevant NER labels for this section
    relevant_labels = config["ner_labels"]
    filtered = [e for e in deduped if e["entity_type"] in relevant_labels]

    # Filter by confidence threshold and minimum text length
    filtered = [e for e in filtered
                if e["prob_min"] >= confidence_threshold and len(e["text"].strip()) >= 3]

    # Convert to output format
    output_key = config["output_key"]
    entities = []
    for ent in filtered:
        # Build text_span: entity text + surrounding context
        ctx_start = max(0, ent["start"] - 50)
        ctx_end = min(len(section_text), ent["end"] + 50)
        text_span = section_text[ctx_start:ctx_end]

        entity_dict = {
            output_key: ent["text"],
            "text_span": text_span,
            "ner_label": ent["entity_type"],
            "confidence": bert_token_confidence(
                ent["token_scores"], ent["token_words"]
            ),
        }
        entities.append(entity_dict)

    return entities


def main():
    parser = argparse.ArgumentParser(description="BERT NER extraction from FDA drug labels")
    parser.add_argument("--input", default="asthma_indicated.json", help="Input drug JSON file")
    parser.add_argument("--num-drugs", type=int, default=100, help="Number of drugs to process")
    parser.add_argument("--model", default="d4data/biomedical-ner-all", help="HuggingFace NER model")
    parser.add_argument("--sections", nargs="+",
                        default=["indications_and_usage", "adverse_reactions"],
                        help="Sections to extract")
    parser.add_argument("--device", default="cuda:0", help="Device for inference")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for NER pipeline")
    parser.add_argument("--output-dir", default="checkpoints/bert-ner-biomedical",
                        help="Output directory")
    parser.add_argument("--confidence-threshold", type=float, default=0.5,
                        help="Minimum prob_min to keep an entity")
    parser.add_argument("--max-length", type=int, default=510, help="Max tokens per chunk")
    parser.add_argument("--stride", type=int, default=128, help="Sliding window stride")
    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )

    logger.info("=" * 70)
    logger.info("BERT NER Extraction Pipeline")
    logger.info("=" * 70)
    logger.info(f"Model: {args.model}")
    logger.info(f"Device: {args.device}")
    logger.info(f"Sections: {args.sections}")
    logger.info(f"Confidence threshold: {args.confidence_threshold}")

    # Load model
    logger.info("Loading model and tokenizer...")
    from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForTokenClassification.from_pretrained(args.model)
    model.to(args.device)
    model.eval()

    ner_pipe = pipeline(
        "ner",
        model=model,
        tokenizer=tokenizer,
        device=args.device,
        aggregation_strategy="none",
        batch_size=args.batch_size,
    )
    logger.info("Model loaded successfully")

    # Load drugs
    drugs = load_drugs(args.input, args.num_drugs)
    logger.info(f"Loaded {len(drugs)} drugs from {args.input}")

    # Process
    os.makedirs(args.output_dir, exist_ok=True)
    all_results = []
    total_entities = 0
    start_time = time.time()

    for drug_idx, drug in enumerate(drugs):
        drug_id = get_drug_id(drug)
        drug_name = get_drug_name(drug)

        for section_name in args.sections:
            if section_name not in SECTION_ENTITY_MAP:
                continue

            section_text = drug.get(section_name, [])
            if not section_text:
                continue
            if isinstance(section_text, list):
                section_text = " ".join(section_text)
            if not section_text.strip():
                continue

            entities = extract_entities_for_section(
                ner_pipe, tokenizer, section_text, section_name,
                args.confidence_threshold, args.max_length, args.stride,
            )

            result = {
                "drug_id": drug_id,
                "drug_name": drug_name,
                "section": section_name,
                "entities": entities,
                "error": None,
                "raw_response": None,
                "full_logprobs": None,
                "response_metadata": {
                    "model_id": args.model,
                    "device": args.device,
                    "n_entities_raw": len(entities),
                },
                "provider": "bert-ner",
                "model": args.model,
                "generic_name": (
                    drug.get("openfda", {}).get("generic_name", [""])[0]
                    if isinstance(drug.get("openfda", {}).get("generic_name"), list)
                    else ""
                ),
            }
            all_results.append(result)
            total_entities += len(entities)

        if (drug_idx + 1) % 10 == 0:
            elapsed = time.time() - start_time
            logger.info(
                f"Progress: {drug_idx + 1}/{len(drugs)} drugs, "
                f"{total_entities} entities, {elapsed:.1f}s"
            )

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(args.output_dir, f"extraction_results_{timestamp}.json")

    output = {
        "metadata": {
            "provider": "bert-ner",
            "model": args.model,
            "sections": args.sections,
            "num_drugs": len(drugs),
            "total_results": len(all_results),
            "total_entities": total_entities,
            "confidence_threshold": args.confidence_threshold,
            "timestamp": datetime.now().isoformat(),
            "elapsed_seconds": round(time.time() - start_time, 1),
        },
        "results": all_results,
    }

    with open(output_file, "w") as f:
        json.dump(output, f, indent=2)

    elapsed = time.time() - start_time
    logger.info("=" * 70)
    logger.info("Extraction Complete!")
    logger.info("=" * 70)
    logger.info(f"Results: {len(all_results)} ({total_entities} entities)")
    logger.info(f"Time: {elapsed:.1f}s")
    logger.info(f"Saved: {output_file}")


if __name__ == "__main__":
    main()
