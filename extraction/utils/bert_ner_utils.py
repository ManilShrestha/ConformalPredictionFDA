"""BERT NER utility functions for FDA drug label extraction.

Handles sliding-window chunking, BIO tag merging, entity deduplication,
and confidence score conversion to match the GPT pipeline format.
"""

import math
from typing import Any, Dict, List, Optional, Tuple


def chunk_text(
    text: str,
    tokenizer: Any,
    max_length: int = 510,
    stride: int = 128,
) -> List[Dict[str, Any]]:
    """Split text into overlapping chunks that fit BERT's context window.

    Args:
        text: Input text to chunk.
        tokenizer: HuggingFace tokenizer instance.
        max_length: Maximum tokens per chunk (excluding [CLS]/[SEP]).
        stride: Overlap between consecutive chunks in tokens.

    Returns:
        List of dicts with 'text' and 'char_offset' keys.
    """
    # Tokenize full text to get offset mapping (suppress length warning)
    import logging
    _hf_logger = logging.getLogger("transformers.tokenization_utils_base")
    prev_level = _hf_logger.level
    _hf_logger.setLevel(logging.ERROR)
    encoding = tokenizer(
        text,
        return_offsets_mapping=True,
        add_special_tokens=False,
        truncation=False,
    )
    _hf_logger.setLevel(prev_level)
    offsets = encoding["offset_mapping"]
    n_tokens = len(offsets)

    if n_tokens == 0:
        return []

    chunks = []
    start = 0
    while start < n_tokens:
        end = min(start + max_length, n_tokens)
        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]
        chunks.append({
            "text": text[char_start:char_end],
            "char_offset": char_start,
        })
        if end == n_tokens:
            break
        start += max_length - stride

    return chunks


def merge_bio_entities(raw_tokens: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge per-token BIO-tagged NER output into complete entity spans.

    Groups consecutive B-X + I-X tokens into a single entity.

    Args:
        raw_tokens: List of per-token NER results from HuggingFace pipeline
            with aggregation_strategy="none". Each has keys:
            'word', 'entity', 'score', 'start', 'end'.

    Returns:
        List of merged entity dicts with keys:
        'text', 'entity_type', 'start', 'end', 'token_scores', 'token_words'.
    """
    entities = []
    current = None

    for token in raw_tokens:
        tag = token["entity"]
        score = float(token["score"])
        word = str(token.get("word", ""))
        is_subword = word.startswith("##")

        # Parse BIO tag
        if "-" in tag:
            bio_prefix, label = tag.split("-", 1)
        else:
            bio_prefix, label = tag, tag

        if bio_prefix == "B":
            # A B-tagged subword that immediately follows the current entity
            # of the same (or compatible) label is actually a continuation,
            # not a new entity. This happens when the model assigns B- to
            # subword pieces (e.g., "er" -> B-Disease, "##ythe" -> B-Disease).
            if (is_subword and current is not None
                    and token["start"] == current["end"]):
                current["end"] = token["end"]
                current["token_scores"].append(score)
                current["token_words"].append(word)
            else:
                # Genuine new entity
                if current is not None:
                    entities.append(current)
                current = {
                    "entity_type": label,
                    "start": token["start"],
                    "end": token["end"],
                    "token_scores": [score],
                    "token_words": [word],
                }
        elif bio_prefix == "I" and current is not None:
            # Continue current entity (allow label mismatch for subwords)
            current["end"] = token["end"]
            current["token_scores"].append(score)
            current["token_words"].append(word)
        else:
            # O tag or orphan I tag
            if current is not None:
                entities.append(current)
                current = None

    # Don't forget last entity
    if current is not None:
        entities.append(current)

    return entities


def deduplicate_entities(
    entities: List[Dict[str, Any]],
    source_text: str,
) -> List[Dict[str, Any]]:
    """Remove overlapping entity spans, keeping highest confidence.

    Args:
        entities: List of entity dicts with 'start', 'end', 'token_scores'.
        source_text: Original text to extract entity text from.

    Returns:
        Deduplicated entity list with 'text' field added.
    """
    if not entities:
        return []

    # Add text and prob_min for sorting
    for ent in entities:
        ent["text"] = source_text[ent["start"]:ent["end"]]
        ent["prob_min"] = min(ent["token_scores"]) if ent["token_scores"] else 0.0

    # Sort by prob_min descending (keep best first)
    entities.sort(key=lambda e: -e["prob_min"])

    kept = []
    used_spans = []

    for ent in entities:
        # Check overlap with already kept entities
        overlaps = False
        for s, e in used_spans:
            if ent["start"] < e and ent["end"] > s:
                overlaps = True
                break
        if not overlaps:
            kept.append(ent)
            used_spans.append((ent["start"], ent["end"]))

    return kept


def bert_token_confidence(
    token_scores: List[float],
    token_words: List[str],
) -> Dict[str, Any]:
    """Convert BERT per-token softmax scores to pipeline confidence format.

    Matches the format produced by find_entity_token_probs() in
    extraction/utils/token_confidence.py.

    Args:
        token_scores: Per-token softmax probabilities for the NER label.
        token_words: Per-token subword strings.

    Returns:
        Confidence dict with: token_count, tokens, token_logprobs,
        token_probs, joint_prob, prob_avg, prob_min, logprob_sum, logprob_avg.
    """
    if not token_scores:
        return None

    # Cast numpy floats to Python float for JSON serialization
    scores = [float(s) for s in token_scores]
    words = [str(w) for w in token_words]

    logprobs = [math.log(max(s, 1e-10)) for s in scores]
    logprob_sum = sum(logprobs)
    logprob_avg = logprob_sum / len(logprobs)

    return {
        "token_count": len(scores),
        "tokens": words,
        "token_logprobs": [round(lp, 6) for lp in logprobs],
        "token_probs": [round(p, 6) for p in scores],
        "joint_prob": round(math.exp(logprob_sum), 10),
        "prob_avg": round(math.exp(logprob_avg), 6),
        "prob_min": round(min(scores), 6),
        "logprob_sum": round(logprob_sum, 6),
        "logprob_avg": round(logprob_avg, 6),
    }
