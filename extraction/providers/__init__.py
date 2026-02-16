"""Provider modules for LLM extraction.

Provides modular provider system for different LLM APIs (OpenAI, Together AI, etc.).
New providers can be added by:
1. Subclassing BaseProvider
2. Decorating with @register_provider("name")
3. Importing in this file to auto-register

Example:
    from extraction.providers import get_provider

    # Get OpenAI provider
    provider = get_provider("openai", api_key="...", model="gpt-4o-mini")

    # Get Together AI provider
    provider = get_provider("together", api_key="...", model="mistralai/Mistral-Small-24B-Instruct-2501")
"""

from .base import (
    BaseProvider,
    ExtractionRequest,
    ExtractionResponse,
    get_provider,
    list_providers,
    register_provider,
)

# Import providers to trigger registration
from .openai_provider import OpenAIProvider
from .together_provider import TogetherProvider
from .deepseek_provider import DeepSeekProvider

__all__ = [
    # Base classes and dataclasses
    "BaseProvider",
    "ExtractionRequest",
    "ExtractionResponse",
    # Provider registry functions
    "get_provider",
    "list_providers",
    "register_provider",
    # Concrete providers
    "OpenAIProvider",
    "TogetherProvider",
    "DeepSeekProvider",
]
