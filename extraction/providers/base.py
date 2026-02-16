"""Base provider interface for LLM extraction.

Provides abstract base class and common utilities for all LLM providers.
New providers can be added by subclassing BaseProvider and implementing
the abstract methods.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Type
from dataclasses import dataclass, field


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
    # Full logprobs data (all tokens, not just entity-level summaries)
    full_logprobs: Optional[List[Dict[str, Any]]] = None
    # API response metadata
    response_metadata: Optional[Dict[str, Any]] = field(default_factory=lambda: None)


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

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return the provider name (e.g., 'openai', 'together')."""
        pass

    @property
    def supports_batch(self) -> bool:
        """Whether this provider supports batch API. Override if needed."""
        return True

    @property
    def supports_logprobs(self) -> bool:
        """Whether this provider supports token logprobs. Override if needed."""
        return True


# Provider Registry
_PROVIDER_REGISTRY: Dict[str, Type[BaseProvider]] = {}


def register_provider(name: str):
    """Decorator to register a provider class.

    Usage:
        @register_provider("openai")
        class OpenAIProvider(BaseProvider):
            ...
    """
    def decorator(cls: Type[BaseProvider]):
        _PROVIDER_REGISTRY[name.lower()] = cls
        return cls
    return decorator


def get_provider(name: str, **kwargs) -> BaseProvider:
    """Factory function to get a provider instance by name.

    Args:
        name: Provider name (e.g., 'openai', 'together')
        **kwargs: Arguments to pass to provider constructor

    Returns:
        Provider instance

    Raises:
        ValueError: If provider name not registered
    """
    name_lower = name.lower()
    if name_lower not in _PROVIDER_REGISTRY:
        available = ", ".join(_PROVIDER_REGISTRY.keys())
        raise ValueError(
            f"Unknown provider: {name}. Available providers: {available}"
        )

    provider_class = _PROVIDER_REGISTRY[name_lower]
    return provider_class(**kwargs)


def list_providers() -> List[str]:
    """Get list of registered provider names."""
    return list(_PROVIDER_REGISTRY.keys())
