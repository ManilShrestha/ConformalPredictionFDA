"""DeepSeek provider implementation for LLM extraction.

Uses the OpenAI-compatible API at api.deepseek.com.
Supports sync extraction with logprobs. No batch API.
"""

import json
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from openai import OpenAI

from .base import ExtractionRequest, ExtractionResponse, register_provider
from .openai_provider import OpenAIProvider, _serialize_logprobs, _extract_usage
from ..prompts import SYSTEM_PROMPT
from ..utils.token_confidence import build_token_spans, find_entity_token_probs


@register_provider("deepseek")
class DeepSeekProvider(OpenAIProvider):
    """DeepSeek API provider for extraction.

    Uses the OpenAI client with DeepSeek's base_url.
    Inherits logprobs handling from OpenAIProvider.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "deepseek-chat",
    ):
        """Initialize DeepSeek provider.

        Args:
            api_key: DeepSeek API key
            model: Model name (default: 'deepseek-chat')
        """
        # Skip OpenAIProvider.__init__'s client creation, call BaseProvider.__init__
        super(OpenAIProvider, self).__init__(api_key, model)
        self.is_azure = False
        self.client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    @property
    def provider_name(self) -> str:
        return "deepseek"

    @property
    def supports_batch(self) -> bool:
        return False

    def extract_batch(self, requests: List[ExtractionRequest]) -> str:
        raise NotImplementedError("DeepSeek does not support batch API")

    def check_batch_status(self, batch_id: str) -> Dict[str, Any]:
        raise NotImplementedError("DeepSeek does not support batch API")

    def retrieve_batch_results(self, batch_id: str) -> List[ExtractionResponse]:
        raise NotImplementedError("DeepSeek does not support batch API")

    def extract_sync(self, request: ExtractionRequest) -> ExtractionResponse:
        """Synchronous extraction with markdown JSON stripping."""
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

            # DeepSeek wraps JSON in markdown code fences
            clean_content = self._strip_markdown_json(content)

            # Parse JSON response
            extracted = json.loads(clean_content)
            entities = extracted.get("extractions", [])

            # Add token confidence (inherited logprobs format from OpenAI)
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
        """Parse raw LLM response, stripping markdown fences if present."""
        clean = self._strip_markdown_json(raw_response)
        return super().parse_response(clean, request)

    @staticmethod
    def _strip_markdown_json(content: str) -> str:
        """Strip markdown code fences from JSON response.

        Handles patterns like:
            ```json\n{...}\n```
            ```\n{...}\n```
        """
        if content is None:
            return ""
        stripped = content.strip()
        if stripped.startswith("```"):
            # Remove opening fence + optional language tag
            stripped = re.sub(r'^```\w*\n?', '', stripped)
            # Remove closing fence
            stripped = re.sub(r'\n?```\s*$', '', stripped)
        return stripped.strip()
