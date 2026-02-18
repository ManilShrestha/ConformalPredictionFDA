"""Together AI provider implementation for LLM extraction.

Supports both sync and batch extraction via Together AI API.
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from together import Together

from .base import BaseProvider, ExtractionRequest, ExtractionResponse, register_provider
from ..prompts import SYSTEM_PROMPT, SECTION_PROMPTS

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
from ..utils.token_confidence import normalize_logprobs, build_token_spans, find_entity_token_probs


def _serialize_together_logprobs(logprobs_data) -> Optional[List[Dict[str, Any]]]:
    """Serialize Together AI logprobs into JSON-safe list."""
    normalized = normalize_logprobs(logprobs_data)
    if not normalized:
        return None
    result = []
    for tok in normalized:
        if isinstance(tok, dict):
            result.append(tok)
        elif hasattr(tok, "token"):
            result.append({"token": tok.token, "logprob": tok.logprob})
        else:
            result.append({"token": str(tok), "logprob": None})
    return result


def _extract_together_usage(response) -> Optional[Dict[str, Any]]:
    """Extract token usage from Together AI response."""
    if not hasattr(response, "usage") or not response.usage:
        return None
    u = response.usage
    return {
        "prompt_tokens": getattr(u, "prompt_tokens", None),
        "completion_tokens": getattr(u, "completion_tokens", None),
        "total_tokens": getattr(u, "total_tokens", None),
    }


@register_provider("together")
class TogetherProvider(BaseProvider):
    """Together AI provider for extraction.

    Supports models like Mistral-Small, Llama, etc. via Together AI.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "mistralai/Mistral-Small-24B-Instruct-2501",
        max_retries: int = 3,
        retry_delay: float = 1.0
    ):
        """Initialize Together AI provider.

        Args:
            api_key: Together AI API key
            model: Model name (e.g., 'mistralai/Mistral-Small-24B-Instruct-2501')
            max_retries: Maximum number of retries for sync extraction
            retry_delay: Initial delay between retries (exponential backoff)
        """
        super().__init__(api_key, model)
        self.client = Together(api_key=api_key)
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    @property
    def provider_name(self) -> str:
        """Return provider name."""
        return "together"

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

            # Together AI batch format
            task = {
                "custom_id": req.custom_id or f"{req.drug_id}_{req.section_name}",
                "body": {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"{prompt}\n\n---\n\nFDA Label Section:\n{req.section_text}"}
                    ],
                    "temperature": 0,
                    "logprobs": 1,
                    "response_format": {"type": "json_object"}
                }
            }
            batch_tasks.append(task)

        # Write to temporary JSONL file
        batch_file = Path("checkpoints") / f"together_batch_{int(time.time())}.jsonl"
        batch_file.parent.mkdir(exist_ok=True)

        with open(batch_file, "w") as f:
            for task in batch_tasks:
                f.write(json.dumps(task) + "\n")

        # Upload file
        file_resp = self.client.files.upload(
            file=str(batch_file),
            purpose="batch-api",
            check=False
        )
        file_id = file_resp.id

        # Submit batch job
        batch_resp = self.client.batches.create(
            input_file_id=file_id,
            endpoint="/v1/chat/completions"
        )

        # Together AI response structure: BatchCreateResponse(job=BatchJob(id=...))
        batch_id = batch_resp.job.id if hasattr(batch_resp, 'job') else batch_resp.id

        return batch_id

    def check_batch_status(self, batch_id: str) -> Dict[str, Any]:
        """Check batch job status.

        Args:
            batch_id: Batch job identifier

        Returns:
            Status dict with 'status', 'completed', 'total', 'failed' keys
        """
        batch = self.client.batches.retrieve(batch_id)

        # Together AI uses 'job' attribute
        if hasattr(batch, 'job'):
            job = batch.job
            status = job.status if hasattr(job, 'status') else 'unknown'
            total = job.total_requests if hasattr(job, 'total_requests') else 0
            completed = job.completed_requests if hasattr(job, 'completed_requests') else 0
            failed = job.failed_requests if hasattr(job, 'failed_requests') else 0
        else:
            # Fallback to direct attributes
            status = batch.status if hasattr(batch, 'status') else 'unknown'
            total = batch.total_requests if hasattr(batch, 'total_requests') else 0
            completed = batch.completed_requests if hasattr(batch, 'completed_requests') else 0
            failed = batch.failed_requests if hasattr(batch, 'failed_requests') else 0

        return {
            "status": status,
            "completed": completed,
            "total": total,
            "failed": failed,
        }

    def retrieve_batch_results(self, batch_id: str) -> List[ExtractionResponse]:
        """Retrieve completed batch results.

        Args:
            batch_id: Batch job identifier

        Returns:
            List of extraction responses
        """
        batch = self.client.batches.retrieve(batch_id)

        # Check if batch is completed
        job = batch.job if hasattr(batch, 'job') else batch
        status = job.status if hasattr(job, 'status') else 'unknown'

        if status.lower() != "completed":
            raise ValueError(f"Batch {batch_id} is not completed (status: {status})")

        # Get output file ID
        output_file_id = job.output_file_id if hasattr(job, 'output_file_id') else None
        if not output_file_id:
            raise ValueError(f"Batch {batch_id} has no output file")

        # Download results
        result_content = self.client.files.content(output_file_id)

        # Together AI returns BinaryAPIResponse — use .text() or .read()
        if hasattr(result_content, 'text') and callable(result_content.text):
            result_text = result_content.text()
        elif hasattr(result_content, 'read') and callable(result_content.read):
            result_text = result_content.read().decode('utf-8')
        elif isinstance(result_content, bytes):
            result_text = result_content.decode('utf-8')
        else:
            result_text = str(result_content)

        raw_lines = result_text.strip().split("\n")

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

            # Together AI batch result structure: response.body.choices or response.choices
            if result.get("response"):
                response_data = result["response"]
                body = response_data.get("body", response_data)
                choices = body.get("choices", [])

                if choices:
                    choice = choices[0]
                    message = choice.get("message", {})
                    content = message.get("content", "")
                    logprobs = choice.get("logprobs")

                    # Serialize full logprobs
                    normalized_lp = normalize_logprobs(logprobs)
                    full_lp = None
                    if normalized_lp:
                        full_lp = [
                            t if isinstance(t, dict) else {"token": getattr(t, "token", str(t)), "logprob": getattr(t, "logprob", None)}
                            for t in normalized_lp
                        ]

                    # Batch response metadata
                    metadata = {
                        "batch_id": batch_id,
                        "custom_id": custom_id,
                        "model_id": body.get("model", self.model),
                        "finish_reason": choice.get("finish_reason"),
                        "usage": body.get("usage"),
                        "response_id": body.get("id"),
                        "status_code": response_data.get("status_code"),
                    }

                    # Parse entities from JSON
                    try:
                        extracted = json.loads(content)
                        if isinstance(extracted, dict):
                            entities = extracted.get("extractions", [])
                        elif isinstance(extracted, list):
                            entities = extracted
                        else:
                            entities = []

                        # Add token confidence to each entity
                        if normalized_lp:
                            full_text, token_spans = build_token_spans(normalized_lp)

                            for entity in entities:
                                entity_key = self._get_entity_key(section_name)
                                if entity_key and entity_key in entity:
                                    entity_name = entity[entity_key]
                                    if entity_name and isinstance(entity_name, str):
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
        """Synchronous extraction for single request with retry logic.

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

        # Retry logic with exponential backoff
        for attempt in range(self.max_retries):
            try:
                t0 = time.time()
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"{prompt}\n\n---\n\nFDA Label Section:\n{request.section_text}"}
                    ],
                    temperature=0,
                    logprobs=1,
                    response_format={"type": "json_object"}
                )
                latency_ms = round((time.time() - t0) * 1000)

                choice = response.choices[0]
                message = choice.message
                content = message.content if hasattr(message, 'content') else str(message)
                logprobs_data = choice.logprobs if hasattr(choice, 'logprobs') else None

                # Parse JSON response
                extracted = json.loads(content)
                entities = extracted.get("extractions", [])

                # Add token confidence
                normalized_lp = normalize_logprobs(logprobs_data)
                if normalized_lp:
                    full_text, token_spans = build_token_spans(normalized_lp)

                    for entity in entities:
                        entity_key = self._get_entity_key(request.section_name)
                        if entity_key and entity_key in entity:
                            entity_name = entity[entity_key]
                            if entity_name and isinstance(entity_name, str):
                                confidence = find_entity_token_probs(
                                    token_spans, full_text, entity_name
                                )
                                if confidence:
                                    entity["confidence"] = confidence

                # Build response metadata
                metadata = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "latency_ms": latency_ms,
                    "model_id": getattr(response, "model", self.model),
                    "finish_reason": getattr(choice, "finish_reason", None),
                    "usage": _extract_together_usage(response),
                    "response_id": getattr(response, "id", None),
                    "attempt": attempt + 1,
                }

                return ExtractionResponse(
                    drug_id=request.drug_id,
                    drug_name=request.drug_name,
                    section_name=request.section_name,
                    entities=entities,
                    raw_response=content,
                    full_logprobs=_serialize_together_logprobs(logprobs_data),
                    response_metadata=metadata,
                )

            except Exception as e:
                if attempt < self.max_retries - 1:
                    # Exponential backoff
                    delay = self.retry_delay * (2 ** attempt)
                    time.sleep(delay)
                    continue
                else:
                    # Final attempt failed
                    return ExtractionResponse(
                        drug_id=request.drug_id,
                        drug_name=request.drug_name,
                        section_name=request.section_name,
                        entities=[],
                        error=f"Failed after {self.max_retries} attempts: {str(e)}"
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
            response_data: Together AI response object with logprobs
            entity_name: Entity name to find confidence for

        Returns:
            Confidence dict or None
        """
        if not hasattr(response_data, 'logprobs'):
            return None

        normalized_lp = normalize_logprobs(response_data.logprobs)
        if not normalized_lp:
            return None

        full_text, token_spans = build_token_spans(normalized_lp)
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
