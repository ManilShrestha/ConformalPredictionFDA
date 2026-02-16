"""Token confidence utilities for extraction pipeline.

Consolidates token probability calculations from multiple extraction scripts.
Supports both OpenAI format (object attributes) and Together AI format (dict-like).
"""

import math
from typing import Any, Dict, List, Optional, Union


def normalize_logprobs(logprobs_data: Any) -> Optional[List[Dict[str, Any]]]:
    """Normalize logprobs from different provider formats into a common list-of-dicts format.

    Handles:
    - OpenAI format: logprobs_data.content = list of objects with .token, .logprob
    - Together/Mistral format: logprobs_data.content = list of dicts with 'token', 'logprob'
    - Together/Llama format: logprobs_data.tokens = list[str], logprobs_data.token_logprobs = list[float]
    - Batch dict format: logprobs_data["content"] = list of dicts

    Args:
        logprobs_data: Raw logprobs from provider response (object or dict)

    Returns:
        Normalized list of dicts with 'token' and 'logprob' keys, or None if unavailable
    """
    if logprobs_data is None:
        return None

    # Batch results: dict with "content" key
    if isinstance(logprobs_data, dict):
        content = logprobs_data.get("content")
        if content:
            return content
        return None

    # OpenAI / Together-Mistral format: .content attribute with list of token objects/dicts
    if hasattr(logprobs_data, 'content') and logprobs_data.content:
        content = logprobs_data.content
        if content:
            return content

    # Together/Llama native format: parallel .tokens and .token_logprobs arrays
    if hasattr(logprobs_data, 'tokens') and hasattr(logprobs_data, 'token_logprobs'):
        tokens = logprobs_data.tokens
        token_lps = logprobs_data.token_logprobs
        if tokens and token_lps and len(tokens) == len(token_lps):
            return [
                {"token": tok, "logprob": lp}
                for tok, lp in zip(tokens, token_lps)
            ]

    return None


def build_token_spans(token_logprobs: List[Any]) -> tuple[str, List[Dict[str, Any]]]:
    """Build character spans for each token.

    Supports both OpenAI format (token_logprobs with .token and .logprob attributes)
    and Together AI format (dicts with 'token' and 'logprob' keys).

    Args:
        token_logprobs: List of token objects or dicts with token and logprob info

    Returns:
        Tuple of (full_text, token_spans) where token_spans is a list of dicts with:
        - start: character start position
        - end: character end position
        - token: token string
        - logprob: log probability
    """
    full_text = ""
    token_spans = []

    for t in token_logprobs:
        # Handle both OpenAI (attribute) and Together AI (dict) formats
        if isinstance(t, dict):
            token_str = t.get('token', '')
            logprob = t.get('logprob', 0)
        else:
            # OpenAI format with attributes
            token_str = t.token
            logprob = t.logprob

        start = len(full_text)
        full_text += token_str
        end = len(full_text)

        token_spans.append({
            "start": start,
            "end": end,
            "token": token_str,
            "logprob": logprob
        })

    return full_text, token_spans


def find_entity_token_probs(
    token_spans: List[Dict[str, Any]],
    full_text: str,
    entity_name: str
) -> Optional[Dict[str, Any]]:
    """Find token probabilities for an entity name in the generated text.

    Searches for the entity name in the full text (case-insensitive if needed,
    and handles JSON quoted format). Returns detailed probability metrics for
    the tokens that overlap with the entity.

    Args:
        token_spans: List of token span dicts from build_token_spans()
        full_text: The complete generated text
        entity_name: The entity name to find probabilities for

    Returns:
        Dict with probability metrics or None if entity not found:
        - token_count: number of tokens overlapping with entity
        - tokens: list of token strings
        - token_logprobs: list of log probabilities (rounded to 6 decimals)
        - token_probs: list of probabilities (rounded to 6 decimals)
        - joint_prob: joint probability exp(sum of logprobs)
        - prob_avg: average probability
        - prob_min: minimum probability across tokens
        - logprob_sum: sum of log probabilities
        - logprob_avg: average log probability
    """
    # Find entity in the output text
    start = full_text.find(entity_name)

    if start == -1:
        # Try case-insensitive
        start = full_text.lower().find(entity_name.lower())

    if start == -1:
        # Try with quotes (JSON format like "entity_name")
        quoted_name = f'"{entity_name}"'
        start = full_text.find(quoted_name)
        if start != -1:
            start += 1  # Skip opening quote

    if start == -1:
        return None

    end = start + len(entity_name)

    # Collect logprobs for overlapping tokens
    entity_logprobs = []
    entity_tokens = []

    for ts in token_spans:
        # Check if token overlaps with entity span
        if ts["end"] > start and ts["start"] < end:
            entity_logprobs.append(ts["logprob"])
            entity_tokens.append(ts["token"])

    if not entity_logprobs:
        return None

    # Convert logprobs to probs
    token_probs = [math.exp(lp) for lp in entity_logprobs]

    # Compute metrics
    logprob_sum = sum(entity_logprobs)
    logprob_avg = logprob_sum / len(entity_logprobs)

    return {
        "token_count": len(entity_logprobs),
        "tokens": entity_tokens,
        "token_logprobs": [round(lp, 6) for lp in entity_logprobs],
        "token_probs": [round(p, 6) for p in token_probs],
        "joint_prob": round(math.exp(logprob_sum), 10),
        "prob_avg": round(math.exp(logprob_avg), 6),
        "prob_min": round(min(token_probs), 6),
        "logprob_sum": round(logprob_sum, 6),
        "logprob_avg": round(logprob_avg, 6),
    }


def compute_confidence_metrics(logprobs: List[float]) -> Optional[Dict[str, Any]]:
    """Compute confidence metrics from a list of log probabilities.

    Simplified version that takes just logprobs and returns metrics.
    Useful when you already have the logprobs extracted.

    Args:
        logprobs: List of log probabilities

    Returns:
        Dict with confidence metrics or None if logprobs is empty:
        - token_count: number of tokens
        - logprob_sum: sum of log probabilities
        - logprob_avg: average log probability
        - prob_avg: average probability
        - prob_min: minimum probability
        - prob_joint: joint probability exp(sum of logprobs)
    """
    if not logprobs:
        return None

    logprob_sum = sum(logprobs)
    logprob_avg = logprob_sum / len(logprobs)
    prob_avg = math.exp(logprob_avg)
    prob_min = math.exp(min(logprobs))
    prob_joint = math.exp(logprob_sum)

    return {
        "token_count": len(logprobs),
        "logprob_sum": round(logprob_sum, 4),
        "logprob_avg": round(logprob_avg, 4),
        "prob_avg": round(prob_avg, 4),
        "prob_min": round(prob_min, 4),
        "prob_joint": round(prob_joint, 6),
    }
