"""Grounding pipeline for extracted entities."""

from datetime import datetime
from typing import Optional

from extraction.schemas import (
    Extraction,
    ExtractionResult,
    GroundingMetadata,
    OntologyReference,
)
from extraction.prompts import get_target_ontology

from .ontology_cache import OntologyCache
from .api_clients import RxNormClient, UMLSClient
from .matchers import EntityMatcher, MatchType


class GroundingPipeline:
    """Pipeline for grounding extracted entities to ontologies."""

    def __init__(self, config: dict):
        """
        Initialize the grounding pipeline.

        Args:
            config: Configuration dict
        """
        self.config = config
        grounding_config = config.get("grounding", {})

        # Initialize cache
        cache_path = grounding_config.get("cache_path", "./cache/ontologies.db")
        self.cache = OntologyCache(cache_path)

        # Initialize API clients
        rate_limits = grounding_config.get("rate_limits", {})
        self.rxnorm_client = RxNormClient(rate_limit=rate_limits.get("rxnorm", 20))
        self.umls_client = UMLSClient(rate_limit=rate_limits.get("umls", 1))

        # Initialize matcher
        self.matcher = EntityMatcher(
            cache=self.cache,
            rxnorm_client=self.rxnorm_client,
            umls_client=self.umls_client,
            config=config,
        )

        # Strategy
        self.strategy = grounding_config.get("strategy", "cache_first")

    def ground_extraction(self, extraction: Extraction, section: str) -> Extraction:
        """
        Ground a single extraction.

        Args:
            extraction: The extraction to ground
            section: The section the extraction came from

        Returns:
            Updated Extraction with grounding info
        """
        # Get target ontologies for this section
        target_ontologies = get_target_ontology(section)

        if not target_ontologies:
            extraction.grounding = GroundingMetadata(
                grounded=False,
                match_type="none",
                grounding_confidence=0.0,
                reason="No target ontology for this section"
            )
            return extraction

        # Determine API fallback based on strategy
        use_api = self.strategy in ["cache_first", "api_first"]

        # Try to match the entity
        result = self.matcher.match_with_fallback_ontologies(
            entity_text=extraction.entity,
            ontologies=target_ontologies,
            use_api_fallback=use_api,
        )

        # Build grounding metadata
        alternatives = None
        if result.alternatives:
            alternatives = [
                OntologyReference(
                    ontology=result.ontology or "",
                    concept_id=alt["concept_id"],
                    preferred_term=alt["preferred_term"],
                )
                for alt in result.alternatives
            ]

        extraction.grounding = GroundingMetadata(
            grounded=result.grounded,
            match_type=result.match_type.value,
            grounding_confidence=result.confidence,
            alternatives=alternatives,
            reason=result.reason,
            grounding_source=result.source,
            grounding_timestamp=datetime.utcnow(),
        )

        if result.grounded:
            extraction.ontology_refs = [
                OntologyReference(
                    ontology=result.ontology or "",
                    concept_id=result.concept_id or "",
                    preferred_term=result.preferred_term or "",
                    semantic_type=result.semantic_type,
                    hierarchy=result.hierarchy,
                )
            ]

        return extraction

    def ground_extraction_result(self, result: ExtractionResult) -> ExtractionResult:
        """
        Ground all extractions in an ExtractionResult.

        Args:
            result: The ExtractionResult to ground

        Returns:
            Updated ExtractionResult with grounded extractions
        """
        grounded_extractions = []

        for extraction in result.extractions:
            grounded = self.ground_extraction(extraction, result.section)
            grounded_extractions.append(grounded)

        result.extractions = grounded_extractions
        return result

    def ground_all_results(
        self,
        results: dict[str, ExtractionResult]
    ) -> dict[str, ExtractionResult]:
        """
        Ground all extractions across multiple sections.

        Args:
            results: Dict mapping section name to ExtractionResult

        Returns:
            Updated dict with grounded extractions
        """
        grounded_results = {}

        for section, result in results.items():
            grounded_results[section] = self.ground_extraction_result(result)

        return grounded_results

    def get_grounding_stats(
        self,
        results: dict[str, ExtractionResult]
    ) -> dict:
        """
        Get statistics about grounding success.

        Args:
            results: Dict of grounded ExtractionResults

        Returns:
            Statistics dict
        """
        stats = {
            "total_extractions": 0,
            "grounded": 0,
            "ungrounded": 0,
            "by_match_type": {},
            "by_section": {},
            "by_ontology": {},
        }

        for section, result in results.items():
            section_stats = {
                "total": len(result.extractions),
                "grounded": 0,
                "ungrounded": 0,
            }

            for extraction in result.extractions:
                stats["total_extractions"] += 1

                if extraction.grounding and extraction.grounding.grounded:
                    stats["grounded"] += 1
                    section_stats["grounded"] += 1

                    # Track match type
                    match_type = extraction.grounding.match_type
                    stats["by_match_type"][match_type] = stats["by_match_type"].get(match_type, 0) + 1

                    # Track ontology
                    if extraction.ontology_refs:
                        ontology = extraction.ontology_refs[0].ontology
                        stats["by_ontology"][ontology] = stats["by_ontology"].get(ontology, 0) + 1
                else:
                    stats["ungrounded"] += 1
                    section_stats["ungrounded"] += 1

            stats["by_section"][section] = section_stats

        # Calculate rates
        if stats["total_extractions"] > 0:
            stats["grounding_rate"] = stats["grounded"] / stats["total_extractions"]
        else:
            stats["grounding_rate"] = 0.0

        return stats

    def close(self):
        """Clean up resources."""
        if self.rxnorm_client:
            self.rxnorm_client.close()
        if self.umls_client:
            self.umls_client.close()
