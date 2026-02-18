"""Evaluation of LLM extractions against RadGraph ground truth annotations.

Computes entity-level and relation-level precision, recall, and F1
using greedy bipartite matching. Builds confidence-label pairs for
conformal prediction.
"""

from typing import Optional

from .data_loader import flatten_gold_relations


# ---------------------------------------------------------------------------
# Entity evaluation
# ---------------------------------------------------------------------------

def evaluate_entities(
    pred_entities: list[dict],
    gold_entities: dict[str, dict],
    match_mode: str = "exact",
) -> dict:
    """Evaluate predicted entities against gold annotations.

    Args:
        pred_entities: List of predicted entity dicts with keys
            {tokens, label, start_ix, end_ix, confidence}
        gold_entities: Dict mapping gold entity_id to
            {tokens, label, start_ix, end_ix, relations}
        match_mode: Matching strategy:
            "exact" — same tokens (case-insensitive) AND same label
            "relaxed_label" — same tokens, any label
            "token_overlap" — token position IoU >= 0.5 AND same label

    Returns:
        Dict with precision, recall, f1, per_label metrics,
        and matches list [{pred_idx, gold_id}]
    """
    matches, unmatched_pred, unmatched_gold = _match_entities(
        pred_entities, gold_entities, match_mode
    )

    tp = len(matches)
    fp = len(unmatched_pred)
    fn = len(unmatched_gold)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # Per-label metrics
    all_labels = set()
    for e in pred_entities:
        all_labels.add(e.get("label", ""))
    for e in gold_entities.values():
        all_labels.add(e.get("label", ""))

    matched_pred_indices = {m["pred_idx"] for m in matches}
    matched_gold_ids = {m["gold_id"] for m in matches}

    per_label = {}
    for label in sorted(all_labels):
        if not label:
            continue
        # TP for this label: matched pred with this label
        label_tp = sum(
            1 for m in matches
            if pred_entities[m["pred_idx"]].get("label") == label
        )
        # FP: unmatched pred with this label
        label_fp = sum(
            1 for pi in unmatched_pred
            if pred_entities[pi].get("label") == label
        )
        # FN: unmatched gold with this label
        label_fn = sum(
            1 for gi in unmatched_gold
            if gold_entities[gi].get("label") == label
        )
        lp = label_tp / (label_tp + label_fp) if (label_tp + label_fp) > 0 else 0.0
        lr = label_tp / (label_tp + label_fn) if (label_tp + label_fn) > 0 else 0.0
        lf = 2 * lp * lr / (lp + lr) if (lp + lr) > 0 else 0.0
        per_label[label] = {
            "precision": round(lp, 4),
            "recall": round(lr, 4),
            "f1": round(lf, 4),
            "tp": label_tp,
            "fp": label_fp,
            "fn": label_fn,
        }

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "n_pred": len(pred_entities),
        "n_gold": len(gold_entities),
        "per_label": per_label,
        "matches": matches,
    }


def _match_entities(
    pred_entities: list[dict],
    gold_entities: dict[str, dict],
    match_mode: str,
) -> tuple[list[dict], list[int], list[str]]:
    """Greedy bipartite matching of predicted to gold entities.

    For each predicted entity, find the closest unmatched gold entity
    that satisfies the match criterion. "Closest" is determined by
    token position distance when available.

    Returns:
        (matches, unmatched_pred_indices, unmatched_gold_ids)
    """
    used_gold = set()
    matches = []

    for pred_idx, pred in enumerate(pred_entities):
        pred_tokens = pred.get("tokens", "").lower().strip()
        pred_label = pred.get("label", "")
        pred_start = pred.get("start_ix")

        best_gold_id = None
        best_distance = float("inf")

        for gold_id, gold in gold_entities.items():
            if gold_id in used_gold:
                continue

            gold_tokens = gold.get("tokens", "").lower().strip()
            gold_label = gold.get("label", "")
            gold_start = gold.get("start_ix")

            if match_mode == "exact":
                if pred_tokens != gold_tokens or pred_label != gold_label:
                    continue
            elif match_mode == "relaxed_label":
                if pred_tokens != gold_tokens:
                    continue
            elif match_mode == "token_overlap":
                if not _token_overlap_match(pred, gold, threshold=0.5):
                    continue
                if pred_label != gold_label:
                    continue

            # Compute position distance for tiebreaking
            if pred_start is not None and gold_start is not None:
                dist = abs(pred_start - gold_start)
            else:
                dist = 0  # No position info, treat as equal

            if dist < best_distance:
                best_distance = dist
                best_gold_id = gold_id

        if best_gold_id is not None:
            matches.append({"pred_idx": pred_idx, "gold_id": best_gold_id})
            used_gold.add(best_gold_id)

    matched_pred = {m["pred_idx"] for m in matches}
    unmatched_pred = [i for i in range(len(pred_entities)) if i not in matched_pred]
    unmatched_gold = [gid for gid in gold_entities if gid not in used_gold]

    return matches, unmatched_pred, unmatched_gold


def _token_overlap_match(
    pred: dict, gold: dict, threshold: float = 0.5
) -> bool:
    """Check if predicted and gold entities have sufficient token position overlap.

    Uses Intersection over Union (IoU) of token index ranges.
    """
    pred_start = pred.get("start_ix")
    pred_end = pred.get("end_ix")
    gold_start = gold.get("start_ix")
    gold_end = gold.get("end_ix")

    if any(v is None for v in [pred_start, pred_end, gold_start, gold_end]):
        # Fall back to text match if positions unavailable
        return pred.get("tokens", "").lower() == gold.get("tokens", "").lower()

    pred_set = set(range(pred_start, pred_end + 1))
    gold_set = set(range(gold_start, gold_end + 1))

    intersection = len(pred_set & gold_set)
    union = len(pred_set | gold_set)

    if union == 0:
        return False
    return (intersection / union) >= threshold


# ---------------------------------------------------------------------------
# Relation evaluation
# ---------------------------------------------------------------------------

def _resolve_relation_indices(
    pred_rel: dict, pred_entities: list[dict],
) -> tuple[Optional[int], Optional[int], str]:
    """Resolve a predicted relation to (source_idx, target_idx, rel_type).

    Handles both index-based relations (source_idx/target_idx as ints)
    and legacy text-based relations (source/target as strings).

    Returns:
        (source_idx, target_idx, rel_type) or (None, None, rel_type) if unresolvable
    """
    rel_type = pred_rel.get("type", "")

    # Index-based format (preferred)
    if "source_idx" in pred_rel and "target_idx" in pred_rel:
        s_idx = pred_rel["source_idx"]
        t_idx = pred_rel["target_idx"]
        if (isinstance(s_idx, int) and isinstance(t_idx, int)
                and 0 <= s_idx < len(pred_entities)
                and 0 <= t_idx < len(pred_entities)):
            return s_idx, t_idx, rel_type
        return None, None, rel_type

    # Text-based format (legacy fallback)
    source_text = str(pred_rel.get("source", "")).lower().strip()
    target_text = str(pred_rel.get("target", "")).lower().strip()
    s_idx = _find_entity_idx_by_tokens(pred_entities, source_text)
    t_idx = _find_entity_idx_by_tokens(pred_entities, target_text)
    return s_idx, t_idx, rel_type


def evaluate_relations(
    pred_relations: list[dict],
    pred_entities: list[dict],
    gold_entities: dict[str, dict],
    entity_matches: list[dict],
) -> dict:
    """Evaluate predicted relations against gold annotations.

    A predicted relation is correct iff:
    1. Source entity is matched to a gold entity
    2. Target entity is matched to a gold entity
    3. The relation type matches

    Supports both index-based relations (source_idx/target_idx) and
    legacy text-based relations (source/target as strings).

    Args:
        pred_relations: List of relation dicts
        pred_entities: List of predicted entity dicts
        gold_entities: Dict of gold entity dicts with relations
        entity_matches: List of {pred_idx, gold_id} from evaluate_entities

    Returns:
        Dict with precision, recall, f1, per_type metrics
    """
    # Build mapping: pred_idx -> gold_id
    pred_to_gold = {}
    for m in entity_matches:
        pred_to_gold[m["pred_idx"]] = m["gold_id"]

    # Build gold relation set
    gold_relations = flatten_gold_relations(gold_entities)

    # Match predicted relations
    tp = 0
    for pred_rel in pred_relations:
        source_idx, target_idx, rel_type = _resolve_relation_indices(
            pred_rel, pred_entities
        )
        if source_idx is None or target_idx is None:
            continue

        source_gold = pred_to_gold.get(source_idx)
        target_gold = pred_to_gold.get(target_idx)

        if source_gold and target_gold:
            if (source_gold, target_gold, rel_type) in gold_relations:
                tp += 1

    n_pred = len(pred_relations)
    n_gold = len(gold_relations)

    precision = tp / n_pred if n_pred > 0 else 0.0
    recall = tp / n_gold if n_gold > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # Per relation type
    rel_types = {"located_at", "modify", "suggestive_of"}
    per_type = {}
    for rt in sorted(rel_types):
        rt_gold = sum(1 for r in gold_relations if r[2] == rt)
        rt_pred = sum(1 for r in pred_relations if r.get("type") == rt)
        rt_tp = 0
        for pred_rel in pred_relations:
            if pred_rel.get("type") != rt:
                continue
            s_idx, t_idx, _ = _resolve_relation_indices(pred_rel, pred_entities)
            if s_idx is None or t_idx is None:
                continue
            s_gold = pred_to_gold.get(s_idx)
            t_gold = pred_to_gold.get(t_idx)
            if s_gold and t_gold and (s_gold, t_gold, rt) in gold_relations:
                rt_tp += 1

        rp = rt_tp / rt_pred if rt_pred > 0 else 0.0
        rr = rt_tp / rt_gold if rt_gold > 0 else 0.0
        rf = 2 * rp * rr / (rp + rr) if (rp + rr) > 0 else 0.0
        per_type[rt] = {
            "precision": round(rp, 4),
            "recall": round(rr, 4),
            "f1": round(rf, 4),
            "tp": rt_tp,
            "n_pred": rt_pred,
            "n_gold": rt_gold,
        }

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "n_pred": n_pred,
        "n_gold": n_gold,
        "per_type": per_type,
    }


def _find_entity_idx_by_tokens(
    entities: list[dict], tokens_lower: str
) -> Optional[int]:
    """Find the first entity index matching the given tokens text (case-insensitive).

    Used as fallback for legacy text-based relations.
    """
    for i, ent in enumerate(entities):
        if ent.get("tokens", "").lower().strip() == tokens_lower:
            return i
    return None


# ---------------------------------------------------------------------------
# Confidence-label mapping for conformal prediction
# ---------------------------------------------------------------------------

def build_confidence_labels(
    pred_entities: list[dict],
    entity_matches: list[dict],
) -> list[dict]:
    """Map each predicted entity to a correctness label based on matching.

    Produces the input format needed for conformal prediction:
    each entity gets an is_correct label (1 if matched, 0 if not)
    paired with its confidence scores.

    Args:
        pred_entities: List of predicted entity dicts
        entity_matches: List of {pred_idx, gold_id} from evaluate_entities

    Returns:
        List of dicts with: tokens, label, prob_min, prob_avg, joint_prob,
        is_correct (0 or 1), match_gold_id (or None)
    """
    matched_preds = {m["pred_idx"]: m["gold_id"] for m in entity_matches}

    results = []
    for i, ent in enumerate(pred_entities):
        is_correct = 1 if i in matched_preds else 0
        conf = ent.get("confidence", {}) or {}

        results.append({
            "tokens": ent.get("tokens", ""),
            "label": ent.get("label", ""),
            "prob_min": conf.get("prob_min"),
            "prob_avg": conf.get("prob_avg"),
            "joint_prob": conf.get("joint_prob"),
            "logprob_avg": conf.get("logprob_avg"),
            "is_correct": is_correct,
            "match_gold_id": matched_preds.get(i),
        })

    return results
