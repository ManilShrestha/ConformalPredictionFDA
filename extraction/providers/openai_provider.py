"""OpenAI provider implementation for LLM extraction.

Supports both sync and batch extraction via OpenAI API.
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI, AzureOpenAI

from .base import BaseProvider, ExtractionRequest, ExtractionResponse, register_provider
from ..prompts import SYSTEM_PROMPT, SECTION_PROMPTS
from ..utils.token_confidence import build_token_spans, find_entity_token_probs

# Known section names for parsing custom_id
_KNOWN_SECTIONS = set(SECTION_PROMPTS.keys())


def _parse_custom_id(custom_id: str) -> tuple:
    """Parse '{drug_id}_{section_name}' where drug_id may contain underscores."""
    for section in _KNOWN_SECTIONS:
        suffix = f"_{section}"
        if custom_id.endswith(suffix):
            return custom_id[:-len(suffix)], section
    # Fallback: split on last underscore
    if "_" in custom_id:
        idx = custom_id.rfind("_")
        return custom_id[:idx], custom_id[idx+1:]
    return custom_id, "unknown"


def _serialize_logprobs(logprobs_data) -> Optional[List[Dict[str, Any]]]:
    """Serialize OpenAI logprobs into a JSON-safe list of dicts."""
    if not logprobs_data or not hasattr(logprobs_data, "content") or not logprobs_data.content:
        return None
    result = []
    for tok in logprobs_data.content:
        entry = {"token": tok.token, "logprob": tok.logprob}
        if hasattr(tok, "top_logprobs") and tok.top_logprobs:
            entry["top_logprobs"] = [
                {"token": t.token, "logprob": t.logprob}
                for t in tok.top_logprobs
            ]
        result.append(entry)
    return result


def _extract_usage(response) -> Optional[Dict[str, Any]]:
    """Extract token usage from an API response."""
    if not hasattr(response, "usage") or not response.usage:
        return None
    u = response.usage
    result = {
        "prompt_tokens": u.prompt_tokens,
        "completion_tokens": u.completion_tokens,
        "total_tokens": u.total_tokens,
    }
    if hasattr(u, "prompt_tokens_details") and u.prompt_tokens_details:
        result["prompt_tokens_details"] = u.prompt_tokens_details.__dict__ if hasattr(u.prompt_tokens_details, "__dict__") else str(u.prompt_tokens_details)
    if hasattr(u, "completion_tokens_details") and u.completion_tokens_details:
        result["completion_tokens_details"] = u.completion_tokens_details.__dict__ if hasattr(u.completion_tokens_details, "__dict__") else str(u.completion_tokens_details)
    return result


@register_provider("openai")
class OpenAIProvider(BaseProvider):
    """OpenAI API provider for extraction.

    Supports both standard OpenAI and Azure OpenAI endpoints.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        is_azure: bool = False,
        azure_endpoint: Optional[str] = None,
        api_version: Optional[str] = None
    ):
        """Initialize OpenAI provider.

        Args:
            api_key: OpenAI API key
            model: Model name (e.g., 'gpt-4o-mini', 'gpt-4o')
            is_azure: Whether to use Azure OpenAI
            azure_endpoint: Azure OpenAI endpoint URL (required if is_azure=True)
            api_version: Azure API version (required if is_azure=True)
        """
        super().__init__(api_key, model)
        self.is_azure = is_azure

        if is_azure:
            if not azure_endpoint or not api_version:
                raise ValueError("azure_endpoint and api_version required for Azure OpenAI")
            self.client = AzureOpenAI(
                api_key=api_key,
                azure_endpoint=azure_endpoint,
                api_version=api_version
            )
        else:
            self.client = OpenAI(api_key=api_key)

    @property
    def provider_name(self) -> str:
        """Return provider name."""
        return "openai" if not self.is_azure else "azure_openai"

    def extract_batch(self, requests: List[ExtractionRequest]) -> str:
        """Submit batch extraction job.

        Args:
            requests: List of extraction requests

        Returns:
            batch_id: Batch job identifier for polling
        """
        # Create JSONL batch file
        batch_tasks = []
        for req in requests:
            prompt = self._get_section_prompt(req.section_name)
            if not prompt:
                continue

            task = {
                "custom_id": req.custom_id or f"{req.drug_id}_{req.section_name}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"{prompt}\n\n---\n\nFDA Label Section:\n{req.section_text}"}
                    ],
                    "logprobs": True,
                    "top_logprobs": 1,
                    "temperature": 0
                }
            }
            batch_tasks.append(task)

        # Write to temporary JSONL file
        batch_file = Path("checkpoints") / f"batch_tasks_{int(time.time())}.jsonl"
        batch_file.parent.mkdir(exist_ok=True)

        with open(batch_file, "w") as f:
            for task in batch_tasks:
                f.write(json.dumps(task) + "\n")

        # Upload and submit batch
        with open(batch_file, "rb") as f:
            file_obj = self.client.files.create(file=f, purpose="batch")

        batch = self.client.batches.create(
            input_file_id=file_obj.id,
            endpoint="/v1/chat/completions",
            completion_window="24h"
        )

        return batch.id

    def check_batch_status(self, batch_id: str) -> Dict[str, Any]:
        """Check batch job status.

        Args:
            batch_id: Batch job identifier

        Returns:
            Status dict with 'status', 'completed', 'total', 'failed' keys
        """
        batch = self.client.batches.retrieve(batch_id)

        status_dict = {
            "status": batch.status,
            "completed": batch.request_counts.completed if batch.request_counts else 0,
            "total": batch.request_counts.total if batch.request_counts else 0,
            "failed": batch.request_counts.failed if batch.request_counts else 0,
            "output_file_id": batch.output_file_id,
        }

        if batch.status == "failed":
            status_dict["error"] = str(batch.errors) if batch.errors else "Unknown error"

        return status_dict

    def retrieve_batch_results(self, batch_id: str) -> List[ExtractionResponse]:
        """Retrieve completed batch results.

        Args:
            batch_id: Batch job identifier

        Returns:
            List of extraction responses
        """
        batch = self.client.batches.retrieve(batch_id)

        if batch.status != "completed":
            raise ValueError(f"Batch {batch_id} is not completed (status: {batch.status})")

        if not batch.output_file_id:
            raise ValueError(f"Batch {batch_id} has no output file")

        # Download results
        result_content = self.client.files.content(batch.output_file_id)
        raw_lines = result_content.text.strip().split("\n")

        # Parse each result
        responses = []
        for line in raw_lines:
            if not line.strip():
                continue

            result = json.loads(line)
            custom_id = result.get("custom_id", "")

            # Parse custom_id: format is "{drug_id}_{section_name}"
            # drug_id contains underscores/hyphens (UUIDs), so match known sections from the end
            drug_id, section_name = _parse_custom_id(custom_id)

            # Parse response
            if result.get("response") and result["response"].get("body"):
                body = result["response"]["body"]
                choice = body.get("choices", [{}])[0]
                message = choice.get("message", {})
                content = message.get("content", "")
                logprobs_data = choice.get("logprobs")

                # Serialize full logprobs for storage
                full_lp = None
                if logprobs_data and logprobs_data.get("content"):
                    full_lp = logprobs_data["content"]  # already dicts from batch

                # Build batch response metadata
                metadata = {
                    "batch_id": batch_id,
                    "custom_id": custom_id,
                    "model_id": body.get("model", self.model),
                    "finish_reason": choice.get("finish_reason"),
                    "usage": body.get("usage"),
                    "system_fingerprint": body.get("system_fingerprint"),
                    "response_id": body.get("id"),
                    "status_code": result.get("response", {}).get("status_code"),
                }

                # Parse entities from JSON
                try:
                    extracted = json.loads(content)
                    entities = extracted.get("extractions", [])

                    # Add token confidence to each entity
                    if logprobs_data and logprobs_data.get("content"):
                        token_logprobs = logprobs_data["content"]
                        full_text, token_spans = build_token_spans(token_logprobs)

                        for entity in entities:
                            # Get entity name based on section type
                            entity_key = self._get_entity_key(section_name)
                            if entity_key and entity_key in entity:
                                entity_name = entity[entity_key]
                                confidence = find_entity_token_probs(
                                    token_spans, full_text, entity_name
                                )
                                if confidence:
                                    entity["confidence"] = confidence

                    response = ExtractionResponse(
                        drug_id=drug_id,
                        drug_name="",  # Not available in batch results
                        section_name=section_name,
                        entities=entities,
                        raw_response=content,
                        full_logprobs=full_lp,
                        response_metadata=metadata,
                    )
                    responses.append(response)

                except json.JSONDecodeError as e:
                    # Return error response
                    response = ExtractionResponse(
                        drug_id=drug_id,
                        drug_name="",
                        section_name=section_name,
                        entities=[],
                        raw_response=content,
                        full_logprobs=full_lp,
                        response_metadata=metadata,
                        error=f"JSON parse error: {e}"
                    )
                    responses.append(response)

            elif result.get("error"):
                # Handle error result
                response = ExtractionResponse(
                    drug_id=drug_id,
                    drug_name="",
                    section_name=section_name,
                    entities=[],
                    error=str(result["error"]),
                    response_metadata={"batch_id": batch_id, "custom_id": custom_id, "error_detail": result["error"]},
                )
                responses.append(response)

        return responses

    def extract_sync(self, request: ExtractionRequest) -> ExtractionResponse:
        """Synchronous extraction for single request.

        Args:
            request: Single extraction request

        Returns:
            Extraction response with entities
        """
        prompt = self._get_section_prompt(request.section_name)
        if not prompt:
            return ExtractionResponse(
                drug_id=request.drug_id,
                drug_name=request.drug_name,
                section_name=request.section_name,
                entities=[],
                error=f"Unknown section: {request.section_name}"
            )

        try:
            t0 = time.time()
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"{prompt}\n\n---\n\nFDA Label Section:\n{request.section_text}"}
                ],
                logprobs=True,
                top_logprobs=1,
                temperature=0
            )
            latency_ms = round((time.time() - t0) * 1000)

            choice = response.choices[0]
            content = choice.message.content
            logprobs_data = choice.logprobs

            # Parse JSON response
            extracted = json.loads(content)
            entities = extracted.get("extractions", [])

            # Add token confidence
            if logprobs_data and logprobs_data.content:
                full_text, token_spans = build_token_spans(logprobs_data.content)

                for entity in entities:
                    entity_key = self._get_entity_key(request.section_name)
                    if entity_key and entity_key in entity:
                        entity_name = entity[entity_key]
                        confidence = find_entity_token_probs(
                            token_spans, full_text, entity_name
                        )
                        if confidence:
                            entity["confidence"] = confidence

            # Build response metadata
            metadata = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "latency_ms": latency_ms,
                "model_id": response.model if hasattr(response, "model") else self.model,
                "finish_reason": choice.finish_reason if hasattr(choice, "finish_reason") else None,
                "usage": _extract_usage(response),
                "system_fingerprint": getattr(response, "system_fingerprint", None),
                "response_id": getattr(response, "id", None),
            }

            return ExtractionResponse(
                drug_id=request.drug_id,
                drug_name=request.drug_name,
                section_name=request.section_name,
                entities=entities,
                raw_response=content,
                full_logprobs=_serialize_logprobs(logprobs_data),
                response_metadata=metadata,
            )

        except Exception as e:
            return ExtractionResponse(
                drug_id=request.drug_id,
                drug_name=request.drug_name,
                section_name=request.section_name,
                entities=[],
                error=str(e)
            )

    def parse_response(self, raw_response: str, request: ExtractionRequest) -> ExtractionResponse:
        """Parse raw LLM response into structured entities.

        Args:
            raw_response: Raw JSON string from LLM
            request: Original request for context

        Returns:
            Parsed extraction response
        """
        try:
            extracted = json.loads(raw_response)
            entities = extracted.get("extractions", [])

            return ExtractionResponse(
                drug_id=request.drug_id,
                drug_name=request.drug_name,
                section_name=request.section_name,
                entities=entities,
                raw_response=raw_response
            )
        except json.JSONDecodeError as e:
            return ExtractionResponse(
                drug_id=request.drug_id,
                drug_name=request.drug_name,
                section_name=request.section_name,
                entities=[],
                raw_response=raw_response,
                error=f"JSON parse error: {e}"
            )

    def extract_token_confidence(self, response_data: Any, entity_name: str) -> Optional[Dict[str, float]]:
        """Extract token-level confidence scores for entity.

        Args:
            response_data: OpenAI response object with logprobs
            entity_name: Entity name to find confidence for

        Returns:
            Confidence dict or None
        """
        if not hasattr(response_data, 'logprobs') or not response_data.logprobs:
            return None

        logprobs_data = response_data.logprobs
        if not hasattr(logprobs_data, 'content') or not logprobs_data.content:
            return None

        full_text, token_spans = build_token_spans(logprobs_data.content)
        return find_entity_token_probs(token_spans, full_text, entity_name)

    def _get_section_prompt(self, section_name: str) -> Optional[str]:
        """Get prompt for section."""
        section_config = SECTION_PROMPTS.get(section_name)
        if not section_config:
            return None
        return section_config.get("instruction", "")

    def _get_entity_key(self, section_name: str) -> Optional[str]:
        """Get the entity key for a section (e.g., 'condition', 'event', 'interacting_drug')."""
        entity_type_map = {
            "indications_and_usage": "condition",
            "adverse_reactions": "event",
            "drug_interactions": "interacting_drug",
            "contraindications": "condition",
            "warnings_and_precautions": "warning",
            "pregnancy": "risk_summary",
            "pediatric_use": "age_group",
            "geriatric_use": "recommendation",
        }
        return entity_type_map.get(section_name)
