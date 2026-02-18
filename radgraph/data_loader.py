"""Data loader for RadGraph dataset.

Loads RadGraph JSON files (train/dev/test) and normalizes the format
across splits. Train/dev have a single labeler; test has labeler_1
and labeler_2 for inter-annotator agreement studies.
"""

import json
import os
from typing import Optional


def load_radgraph_split(
    filepath: str,
    labeler: str = "labeler_1",
) -> list[dict]:
    """Load a RadGraph split and return normalized report dicts.

    Args:
        filepath: Path to train.json, dev.json, or test.json
        labeler: Which labeler to use for test split ("labeler_1" or "labeler_2")

    Returns:
        List of dicts with keys:
            report_id: str (e.g., "p10/p10002177/s50520012.txt")
            text: str (full report text)
            entities: dict[str, dict] mapping entity_id to
                {tokens, label, start_ix, end_ix, relations}
            data_source: str or None
            data_split: str or None
    """
    with open(filepath) as f:
        data = json.load(f)

    reports = []
    for report_id, report_data in data.items():
        text = report_data["text"]

        # Determine where entities live: test has labeler_1/labeler_2,
        # train/dev have entities directly or under a single labeler key
        if labeler in report_data and "entities" in report_data[labeler]:
            entities = report_data[labeler]["entities"]
        elif "entities" in report_data:
            entities = report_data["entities"]
        else:
            # Try first labeler key found
            for key in report_data:
                if key.startswith("labeler_") and isinstance(report_data[key], dict):
                    entities = report_data[key].get("entities", {})
                    break
            else:
                entities = {}

        reports.append({
            "report_id": report_id,
            "text": text,
            "entities": entities,
            "data_source": report_data.get("data_source"),
            "data_split": report_data.get("data_split"),
        })

    return reports


def load_all_splits(
    data_dir: str,
    labeler: str = "labeler_1",
) -> dict[str, list[dict]]:
    """Load train, dev, and test splits.

    Args:
        data_dir: Directory containing train.json, dev.json, test.json
        labeler: Which labeler to use for test split

    Returns:
        {"train": [...], "dev": [...], "test": [...]}
    """
    splits = {}
    for split_name in ["train", "dev", "test"]:
        filepath = os.path.join(data_dir, f"{split_name}.json")
        if os.path.exists(filepath):
            splits[split_name] = load_radgraph_split(filepath, labeler=labeler)
    return splits


def tokenize_report(text: str) -> list[str]:
    """Whitespace-tokenize a report text, matching RadGraph token indexing.

    RadGraph uses whitespace tokenization where start_ix/end_ix refer to
    0-based indices into the whitespace-split token list.

    Args:
        text: Report text string

    Returns:
        List of whitespace tokens
    """
    return text.split()


def flatten_gold_relations(entities: dict[str, dict]) -> set[tuple]:
    """Convert per-entity relations to a flat set of (source_id, target_id, rel_type) tuples.

    In RadGraph, relations are stored on the source entity:
        entity["relations"] = [["located_at", "5"], ["modify", "3"]]

    Args:
        entities: Dict mapping entity_id to entity dict

    Returns:
        Set of (source_id, target_id, relation_type) tuples
    """
    relations = set()
    for eid, entity in entities.items():
        for rel in entity.get("relations", []):
            if len(rel) >= 2:
                rel_type, target_id = rel[0], rel[1]
                relations.add((eid, target_id, rel_type))
    return relations


def get_split_stats(reports: list[dict]) -> dict:
    """Compute summary statistics for a split.

    Args:
        reports: List of report dicts from load_radgraph_split

    Returns:
        Dict with count, entity, and relation statistics
    """
    n_reports = len(reports)
    total_entities = 0
    label_counts = {}
    rel_type_counts = {}
    entities_per_report = []

    for report in reports:
        entities = report["entities"]
        n_ent = len(entities)
        total_entities += n_ent
        entities_per_report.append(n_ent)

        for eid, ent in entities.items():
            label = ent.get("label", "UNKNOWN")
            label_counts[label] = label_counts.get(label, 0) + 1
            for rel in ent.get("relations", []):
                if len(rel) >= 2:
                    rt = rel[0]
                    rel_type_counts[rt] = rel_type_counts.get(rt, 0) + 1

    avg_entities = total_entities / n_reports if n_reports > 0 else 0

    return {
        "n_reports": n_reports,
        "total_entities": total_entities,
        "avg_entities_per_report": round(avg_entities, 1),
        "label_counts": label_counts,
        "relation_type_counts": rel_type_counts,
    }
