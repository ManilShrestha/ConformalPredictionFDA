"""Base provider interface for LLM extraction."""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class ExtractionRequest:
    """Single extraction request."""
    drug_id: str
    drug_name: str
    section_name: str
    section_text: str
    custom_id: Optional[str] = None


@dataclass
class ExtractionResponse:
    """Single extraction response with entities and confidence scores."""
    drug_id: str
    drug_name: str
    section_name: str
    entities: List[Dict[str, Any]]
    raw_response: Optional[str] = None
    error: Optional[str] = None


class BaseProvider(ABC):
    """Abstract base class for LLM providers."""

    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model

    @abstractmethod
    def extract_batch(self, requests: List[ExtractionRequest]) -> str:
        """
        Submit batch extraction job.

        Args:
            requests: List of extraction requests

        Returns:
            batch_id: Batch job identifier for polling
        """
        pass

    @abstractmethod
    def check_batch_status(self, batch_id: str) -> Dict[str, Any]:
        """
        Check batch job status.

        Returns:
            {
                'status': 'validating'|'in_progress'|'completed'|'failed',
                'completed': int,
                'total': int,
                'failed': int
            }
        """
        pass

    @abstractmethod
    def retrieve_batch_results(self, batch_id: str) -> List[ExtractionResponse]:
        """
        Retrieve completed batch results.

        Args:
            batch_id: Batch job identifier

        Returns:
            List of extraction responses with entities
        """
        pass

    @abstractmethod
    def extract_sync(self, request: ExtractionRequest) -> ExtractionResponse:
        """
        Synchronous extraction for single request.

        Args:
            request: Single extraction request

        Returns:
            Extraction response with entities
        """
        pass

    @abstractmethod
    def parse_response(self, raw_response: str, request: ExtractionRequest) -> ExtractionResponse:
        """
        Parse raw LLM response into structured entities.

        Args:
            raw_response: Raw JSON string from LLM
            request: Original request for context

        Returns:
            Parsed extraction response
        """
        pass

    @abstractmethod
    def extract_token_confidence(self, response_data: Any, entity_name: str) -> Optional[Dict[str, float]]:
        """
        Extract token-level confidence scores for entity.

        Args:
            response_data: Provider-specific response object with logprobs
            entity_name: Entity name to find confidence for

        Returns:
            {
                'prob_avg': float,
                'prob_min': float,
                'joint_prob': float,
                'token_count': int,
                ...
            }
        """
        pass
