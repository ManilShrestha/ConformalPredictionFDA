"""LLM-based extraction module for FDA drug labels."""

from .llm_extractor import LLMExtractor, get_llm_client
from .prompts import SECTION_PROMPTS
from .schemas import (
    TokenProbability,
    TokenProbabilities,
    Extraction,
    ExtractionResult,
)

__all__ = [
    "LLMExtractor",
    "get_llm_client",
    "SECTION_PROMPTS",
    "TokenProbability",
    "TokenProbabilities",
    "Extraction",
    "ExtractionResult",
]
