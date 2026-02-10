"""Pydantic schemas for extraction output with token probabilities."""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


class TokenProbability(BaseModel):
    """Single token with its probability."""
    token: str
    prob: float = Field(ge=0.0, le=1.0)
    logprob: float


class TokenProbabilities(BaseModel):
    """Token probability information for an extracted entity."""
    token_count: int
    tokens: list[TokenProbability]
    min_prob: float = Field(ge=0.0, le=1.0, description="Minimum token probability")
    mean_prob: float = Field(ge=0.0, le=1.0, description="Mean token probability")
    joint_prob: float = Field(ge=0.0, le=1.0, description="Product of all token probabilities")


class OntologyReference(BaseModel):
    """Reference to an ontology concept."""
    ontology: str  # e.g., "SNOMEDCT_US", "MedDRA", "RxNorm"
    concept_id: str
    preferred_term: str
    semantic_type: Optional[str] = None
    hierarchy: Optional[list[str]] = None
    version: Optional[str] = None


class GroundingMetadata(BaseModel):
    """Metadata about the grounding process."""
    grounded: bool
    match_type: str  # "exact", "case_insensitive", "synonym", "fuzzy", "semantic", "none"
    grounding_confidence: float = Field(ge=0.0, le=1.0)
    alternatives: Optional[list[OntologyReference]] = None
    reason: Optional[str] = None  # For ungrounded entities
    grounding_source: Optional[str] = None  # "local_cache" or "api_lookup"
    grounding_timestamp: Optional[datetime] = None


class Extraction(BaseModel):
    """A single extracted entity with token probabilities."""
    entity: str = Field(description="The extracted entity text")
    entity_type: str = Field(description="Type of entity (e.g., adverse_event, indication)")
    text_span: str = Field(description="Original text span from source")

    # Token probabilities for conformal calibration
    token_probabilities: Optional[TokenProbabilities] = None

    # Additional extracted attributes (section-specific)
    attributes: dict = Field(default_factory=dict)

    # Extraction metadata
    extraction_model: str
    extraction_timestamp: datetime = Field(default_factory=datetime.utcnow)

    # Grounding (populated after grounding stage)
    grounding: Optional[GroundingMetadata] = None
    ontology_refs: Optional[list[OntologyReference]] = None


class ExtractionResult(BaseModel):
    """Complete extraction result for a drug label section."""
    drug_label_id: str
    drug_name: str
    rxcui: Optional[list[str]] = None
    unii: Optional[list[str]] = None
    section: str
    section_text: str
    extractions: list[Extraction]

    # Extraction metadata
    extraction_model: str
    extraction_timestamp: datetime = Field(default_factory=datetime.utcnow)

    # Raw API response for debugging
    raw_response: Optional[dict] = None
    raw_logprobs: Optional[list] = None


class DrugKnowledgeGraph(BaseModel):
    """Complete knowledge graph for a drug."""
    drug_label_id: str
    drug_name: str
    brand_names: Optional[list[str]] = None
    generic_names: Optional[list[str]] = None
    rxcui: Optional[list[str]] = None
    unii: Optional[list[str]] = None
    manufacturer: Optional[str] = None

    # Extractions by section
    extractions: dict[str, list[Extraction]] = Field(default_factory=dict)

    # Metadata
    source_file: Optional[str] = None
    extraction_timestamp: datetime = Field(default_factory=datetime.utcnow)
    grounding_timestamp: Optional[datetime] = None
