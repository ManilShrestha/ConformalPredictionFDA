"""RadGraph entity-relation extractor using LLMs with logprobs.

Calls LLM APIs directly via provider.client, parses structured JSON output,
and computes token-level confidence scores for each extracted entity.
Reuses existing provider infrastructure and token_confidence utilities.
"""

import json
import os
import re
import time
from datetime import datetime
from typing import Any, Optional

from extraction.utils.token_confidence import (
    build_token_spans,
    find_entity_token_probs,
    normalize_logprobs,
)

from .prompts import get_radgraph_messages


def _serialize_logprobs(logprobs_data: Any) -> Optional[list[dict]]:
    """Serialize logprobs from API response into JSON-safe list of dicts.

    Handles OpenAI format (objects with .token/.logprob attributes)
    and dict format (from batch results or Together AI).
    """
    if logprobs_data is None:
        return None

    # Try OpenAI object format first
    if hasattr(logprobs_data, "content") and logprobs_data.content:
        result = []
        for tok in logprobs_data.content:
            if isinstance(tok, dict):
                result.append({"token": tok.get("token", ""), "logprob": tok.get("logprob", 0)})
            else:
                entry = {"token": tok.token, "logprob": tok.logprob}
                if hasattr(tok, "top_logprobs") and tok.top_logprobs:
                    entry["top_logprobs"] = [
                        {"token": t.token, "logprob": t.logprob}
                        for t in tok.top_logprobs
                    ]
                result.append(entry)
        return result

    # Dict format
    if isinstance(logprobs_data, dict) and "content" in logprobs_data:
        return logprobs_data["content"]

    return None


def _strip_markdown_json(content: str) -> str:
    """Strip markdown code fences from JSON content."""
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*\n?", "", content)
        content = re.sub(r"\n?```\s*$", "", content)
    return content.strip()


class RadGraphExtractor:
    """Extract RadGraph entities and relations from radiology reports.

    Uses an LLM provider (OpenAI/Together) to extract structured entities
    and relations, with token-level logprob confidence scores.
    """

    def __init__(
        self,
        provider_name: str,
        model: str,
        api_key: Optional[str] = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        n_shot: int = 5,
    ):
        """Initialize the extractor.

        Args:
            provider_name: "openai" or "together"
            model: Model name (e.g., "gpt-4.1-mini")
            api_key: API key (defaults to env var OPENAI_API_KEY or TOGETHER_API_KEY)
            max_retries: Max retry attempts per report
            retry_delay: Base delay between retries (exponential backoff)
            n_shot: Number of few-shot examples (0 for zero-shot, 5 for full)
        """
        # Import here to trigger provider registration
        import extraction.providers.openai_provider  # noqa: F401
        import extraction.providers.together_provider  # noqa: F401
        from extraction.providers.base import get_provider

        if api_key is None:
            if provider_name == "openai":
                api_key = os.environ.get("OPENAI_API_KEY", "")
            elif provider_name == "together":
                api_key = os.environ.get("TOGETHER_API_KEY", "")

        self.provider = get_provider(provider_name, api_key=api_key, model=model)
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.n_shot = n_shot

    def extract_report(self, report_id: str, report_text: str) -> dict:
        """Extract entities and relations from a single report.

        Args:
            report_id: Report identifier
            report_text: Full radiology report text

        Returns:
            Dict with keys: report_id, entities, relations, raw_response,
            full_logprobs, response_metadata, error
        """
        messages = get_radgraph_messages(report_text, n_shot=self.n_shot)

        for attempt in range(self.max_retries):
            try:
                # Build API call kwargs
                kwargs = {
                    "model": self.provider.model,
                    "messages": messages,
                    "temperature": 0,
                }

                # Provider-specific logprobs config
                pname = self.provider.provider_name
                if pname in ("openai", "azure_openai"):
                    kwargs["logprobs"] = True
                    kwargs["top_logprobs"] = 1
                elif pname == "together":
                    kwargs["logprobs"] = 1
                    kwargs["response_format"] = {"type": "json_object"}

                t0 = time.time()
                response = self.provider.client.chat.completions.create(**kwargs)
                latency_ms = round((time.time() - t0) * 1000)

                choice = response.choices[0]
                content = choice.message.content or ""
                logprobs_data = choice.logprobs

                # Parse entities and relations from JSON
                content_clean = _strip_markdown_json(content)
                entities, relations = self._parse_extraction(content_clean)

                # Compute token confidence for each entity
                serialized_logprobs = _serialize_logprobs(logprobs_data)
                normalized = normalize_logprobs(logprobs_data)

                if normalized:
                    full_text, token_spans = build_token_spans(normalized)
                    for entity in entities:
                        confidence = find_entity_token_probs(
                            token_spans, full_text, entity["tokens"]
                        )
                        if confidence:
                            entity["confidence"] = confidence

                # Align entities to report whitespace token positions
                self._align_entities_to_report(entities, report_text)

                # Build usage metadata
                usage = None
                if hasattr(response, "usage") and response.usage:
                    u = response.usage
                    usage = {
                        "prompt_tokens": u.prompt_tokens,
                        "completion_tokens": u.completion_tokens,
                        "total_tokens": u.total_tokens,
                    }

                return {
                    "report_id": report_id,
                    "report_text": report_text,
                    "entities": entities,
                    "relations": relations,
                    "raw_response": content,
                    "full_logprobs": serialized_logprobs,
                    "response_metadata": {
                        "latency_ms": latency_ms,
                        "model": self.provider.model,
                        "provider": self.provider.provider_name,
                        "attempt": attempt + 1,
                        "usage": usage,
                        "timestamp": datetime.now().isoformat(),
                    },
                    "error": None,
                }

            except json.JSONDecodeError as e:
                # JSON parse failure — retry with backoff
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (2 ** attempt))
                    continue
                return self._error_result(report_id, report_text, f"JSON parse error: {e}")

            except Exception as e:
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (2 ** attempt))
                    continue
                return self._error_result(report_id, report_text, str(e))

        return self._error_result(report_id, report_text, "Max retries exceeded")

    def extract_all(
        self,
        reports: list[dict],
        checkpoint_file: Optional[str] = None,
        checkpoint_interval: int = 25,
    ) -> list[dict]:
        """Extract entities from multiple reports with checkpointing.

        Args:
            reports: List of report dicts from data_loader
            checkpoint_file: Path to save intermediate results (JSON)
            checkpoint_interval: Save checkpoint every N reports

        Returns:
            List of extraction result dicts
        """
        # Load existing checkpoint if available
        results = []
        processed_ids = set()
        if checkpoint_file and os.path.exists(checkpoint_file):
            with open(checkpoint_file) as f:
                checkpoint_data = json.load(f)
            results = checkpoint_data.get("results", [])
            processed_ids = {r["report_id"] for r in results}
            print(f"Resuming from checkpoint: {len(results)} reports already processed")

        total = len(reports)
        for i, report in enumerate(reports):
            report_id = report["report_id"]
            if report_id in processed_ids:
                continue

            print(f"[{i+1}/{total}] Extracting: {report_id}")
            result = self.extract_report(report_id, report["text"])
            results.append(result)

            if result["error"]:
                print(f"  ERROR: {result['error']}")
            else:
                n_ent = len(result["entities"])
                n_rel = len(result["relations"])
                n_conf = sum(1 for e in result["entities"] if e.get("confidence"))
                print(f"  {n_ent} entities ({n_conf} with confidence), {n_rel} relations")

            # Checkpoint
            if checkpoint_file and (i + 1) % checkpoint_interval == 0:
                self._save_checkpoint(results, checkpoint_file)
                print(f"  Checkpoint saved ({len(results)} reports)")

        # Final save
        if checkpoint_file:
            self._save_checkpoint(results, checkpoint_file)

        return results

    def _parse_extraction(self, content: str) -> tuple[list[dict], list[dict]]:
        """Parse LLM JSON output into entity and relation lists.

        Handles two formats:
        1. Per-entity relations (primary): each entity has a "relations" list
           with outgoing relations {target, type}. These are converted to
           index-based relations using the entity's position as source_idx
           and resolving target text to the nearest matching entity index.
        2. Flat relations (legacy fallback): separate top-level "relations"
           list with {source, target, type} or {source_idx, target_idx, type}.

        Args:
            content: JSON string from LLM response

        Returns:
            (entities, relations) where each entity is
            {tokens, label, start_ix, end_ix, confidence} and each relation is
            {source_idx, target_idx, type} or {source, target, type}
        """
        extracted = json.loads(content)

        entities = []
        per_entity_relations_raw = []  # list of (source_idx, relations_list)
        for ent in extracted.get("entities", []):
            tokens = ent.get("tokens", "").strip()
            label = ent.get("label", "").strip()
            if tokens and label:
                entity_dict = {
                    "tokens": tokens,
                    "label": label,
                    "start_ix": None,
                    "end_ix": None,
                }
                reason = ent.get("reason", "").strip()
                if reason:
                    entity_dict["reason"] = reason
                source_idx = len(entities)
                entities.append(entity_dict)

                # Collect per-entity relations if present
                ent_rels = ent.get("relations", [])
                if ent_rels:
                    per_entity_relations_raw.append((source_idx, ent_rels))

        relations = []

        # Primary format: per-entity relations
        if per_entity_relations_raw:
            for source_idx, ent_rels in per_entity_relations_raw:
                for rel in ent_rels:
                    target_text = str(rel.get("target", "")).strip()
                    rel_type = rel.get("type", "").strip()
                    if not target_text or not rel_type:
                        continue

                    # Resolve target text to entity index, searching forward
                    # from source to handle duplicates contextually
                    target_idx = self._resolve_target_idx(
                        entities, source_idx, target_text
                    )
                    if target_idx is not None:
                        relations.append({
                            "source_idx": source_idx,
                            "target_idx": target_idx,
                            "type": rel_type,
                        })
                    else:
                        # Fallback to text-based relation
                        relations.append({
                            "source": entities[source_idx]["tokens"],
                            "target": target_text,
                            "type": rel_type,
                        })
        else:
            # Legacy fallback: flat relations list
            n_entities = len(entities)
            for rel in extracted.get("relations", []):
                source = rel.get("source")
                target = rel.get("target")
                rel_type = rel.get("type", "").strip()

                if source is None or target is None or not rel_type:
                    continue

                if isinstance(source, int) and isinstance(target, int):
                    if 0 <= source < n_entities and 0 <= target < n_entities:
                        relations.append({
                            "source_idx": source,
                            "target_idx": target,
                            "type": rel_type,
                        })
                    continue

                source_str = str(source).strip()
                target_str = str(target).strip()
                if source_str and target_str:
                    relations.append({
                        "source": source_str,
                        "target": target_str,
                        "type": rel_type,
                    })

        return entities, relations

    def _resolve_target_idx(
        self, entities: list[dict], source_idx: int, target_text: str
    ) -> int | None:
        """Resolve a target text to an entity index, preferring nearby entities.

        Searches for matching entities by text, preferring those closest to
        the source entity position. This handles duplicate tokens by choosing
        the contextually nearest match.

        Args:
            entities: Full entity list
            source_idx: Index of the source entity
            target_text: Target entity text to find

        Returns:
            Index of best matching entity, or None if not found
        """
        target_lower = target_text.lower()
        best_idx = None
        best_dist = float("inf")

        for i, ent in enumerate(entities):
            if i == source_idx:
                continue
            if ent["tokens"].lower() == target_lower:
                dist = abs(i - source_idx)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = i

        return best_idx

    def _align_entities_to_report(
        self, entities: list[dict], report_text: str
    ) -> None:
        """Align extracted entities to whitespace token positions in the report.

        For each entity, find the matching token span in the report text.
        Tracks used positions to handle duplicate tokens correctly.

        Args:
            entities: List of entity dicts (modified in place with start_ix, end_ix)
            report_text: Original report text
        """
        report_tokens = report_text.split()
        used_positions = set()

        for entity in entities:
            entity_parts = entity["tokens"].split()
            n = len(entity_parts)
            if n == 0:
                continue

            best_start = None

            for i in range(len(report_tokens) - n + 1):
                if i in used_positions:
                    continue

                window = report_tokens[i : i + n]

                # Exact match
                if window == entity_parts:
                    best_start = i
                    break

                # Case-insensitive match
                if [w.lower() for w in window] == [p.lower() for p in entity_parts]:
                    if best_start is None:
                        best_start = i

            if best_start is not None:
                entity["start_ix"] = best_start
                entity["end_ix"] = best_start + n - 1
                for j in range(best_start, best_start + n):
                    used_positions.add(j)

    def _error_result(self, report_id: str, report_text: str, error: str) -> dict:
        """Build an error result dict."""
        return {
            "report_id": report_id,
            "report_text": report_text,
            "entities": [],
            "relations": [],
            "raw_response": None,
            "full_logprobs": None,
            "response_metadata": {
                "timestamp": datetime.now().isoformat(),
                "model": self.provider.model,
                "provider": self.provider.provider_name,
            },
            "error": error,
        }

    def _save_checkpoint(self, results: list[dict], filepath: str) -> None:
        """Save results to checkpoint file."""
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        # Strip full_logprobs from checkpoint to save space
        compact_results = []
        for r in results:
            compact = {k: v for k, v in r.items() if k != "full_logprobs"}
            compact_results.append(compact)

        with open(filepath, "w") as f:
            json.dump({"results": compact_results, "timestamp": datetime.now().isoformat()}, f, indent=2)
