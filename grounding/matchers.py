"""Entity matching strategies for ontology grounding."""

from enum import Enum
from dataclasses import dataclass
from typing import Optional

from rapidfuzz import fuzz, process

from .ontology_cache import OntologyCache, CachedConcept
from .api_clients import RxNormClient, UMLSClient, OntologyMatch


class MatchType(Enum):
    """Types of matches for grounding."""
    EXACT = "exact"
    CASE_INSENSITIVE = "case_insensitive"
    SYNONYM = "synonym"
    FUZZY = "fuzzy"
    SEMANTIC = "semantic"
    NONE = "none"


@dataclass
class GroundingResult:
    """Result of grounding an entity."""
    grounded: bool
    concept_id: Optional[str] = None
    preferred_term: Optional[str] = None
    ontology: Optional[str] = None
    match_type: MatchType = MatchType.NONE
    confidence: float = 0.0
    semantic_type: Optional[str] = None
    hierarchy: Optional[list[str]] = None
    alternatives: Optional[list[dict]] = None
    reason: Optional[str] = None
    source: str = "none"  # "local_cache" or "api_lookup"
    flagged: bool = False  # True if match needs human review
    flag_reason: Optional[str] = None  # Explanation for flagging


class EntityMatcher:
    """Multi-strategy entity matcher for ontology grounding."""

    def __init__(
        self,
        cache: OntologyCache,
        rxnorm_client: Optional[RxNormClient] = None,
        umls_client: Optional[UMLSClient] = None,
        config: Optional[dict] = None,
        vector_store=None,
        embedder=None,
    ):
        """
        Initialize the matcher.

        Args:
            cache: OntologyCache instance
            rxnorm_client: Optional RxNormClient for API lookups
            umls_client: Optional UMLSClient for API lookups
            config: Optional config dict with thresholds
            vector_store: Optional OntologyVectorStore for semantic search
            embedder: Optional OpenAIEmbedder for generating query embeddings
        """
        self.cache = cache
        self.rxnorm_client = rxnorm_client
        self.umls_client = umls_client
        self.vector_store = vector_store
        self.embedder = embedder

        # Default thresholds
        self.fuzzy_threshold = 0.85
        self.semantic_threshold = 0.70  # Minimum similarity to consider a match
        self.semantic_flag_threshold = 0.85  # Below this, flag for review
        self.semantic_high_confidence = 0.95  # Above this, high confidence

        if config:
            grounding_config = config.get("grounding", {})
            thresholds = grounding_config.get("match_thresholds", {})
            self.fuzzy_threshold = thresholds.get("fuzzy", 0.85)
            self.semantic_threshold = thresholds.get("semantic", 0.70)
            self.semantic_flag_threshold = thresholds.get("semantic_flag", 0.85)
            self.semantic_high_confidence = thresholds.get("semantic_high_confidence", 0.95)

    def match(
        self,
        entity_text: str,
        target_ontology: str,
        use_api_fallback: bool = True,
    ) -> GroundingResult:
        """
        Match an entity to an ontology concept.

        Tries matching strategies in order:
        1. Exact match
        2. Case-insensitive match
        3. Semantic vector search (if vector store available)
        4. Fuzzy match (fallback if no vector store)
        5. API lookup (if enabled)

        Args:
            entity_text: The entity text to match
            target_ontology: Target ontology (e.g., "SNOMEDCT_US", "MedDRA", "RxNorm")
            use_api_fallback: Whether to use API if cache miss

        Returns:
            GroundingResult with match details
        """
        # Normalize input
        entity_text = entity_text.strip()

        if not entity_text:
            return GroundingResult(
                grounded=False,
                match_type=MatchType.NONE,
                reason="Empty entity text"
            )

        # Check for cached mapping first
        cached_mapping = self.cache.get_mapping(entity_text, target_ontology)
        if cached_mapping and cached_mapping.get("concept_id"):
            match_type_str = cached_mapping.get("match_type", "exact")
            confidence = cached_mapping.get("confidence", 1.0)

            # Compute flagging for semantic matches based on stored confidence
            flagged = False
            flag_reason = None
            if match_type_str == "semantic" and confidence < self.semantic_flag_threshold:
                flagged = True
                flag_reason = f"Similarity {confidence:.3f} < {self.semantic_flag_threshold} (needs review)"

            return GroundingResult(
                grounded=True,
                concept_id=cached_mapping["concept_id"],
                preferred_term=cached_mapping.get("normalized_term"),
                ontology=target_ontology,
                match_type=MatchType(match_type_str),
                confidence=confidence,
                source="local_cache",
                flagged=flagged,
                flag_reason=flag_reason
            )

        # Stage 1: Exact match
        result = self._exact_match(entity_text, target_ontology)
        if result.grounded:
            self._cache_result(entity_text, result)
            return result

        # Stage 2: Case-insensitive match
        result = self._case_insensitive_match(entity_text, target_ontology)
        if result.grounded:
            self._cache_result(entity_text, result)
            return result

        # Stage 3: Semantic vector search (preferred over fuzzy)
        if self.vector_store and self.embedder:
            result = self._semantic_match(entity_text, target_ontology)
            if result.grounded:
                self._cache_result(entity_text, result)
                return result
        else:
            # Stage 3 (fallback): Fuzzy match when no vector store
            result = self._fuzzy_match(entity_text, target_ontology)
            if result.grounded:
                self._cache_result(entity_text, result)
                return result

        # Stage 4: API fallback
        if use_api_fallback:
            result = self._api_lookup(entity_text, target_ontology)
            if result.grounded:
                self._cache_result(entity_text, result)
                return result

        # No match found
        return GroundingResult(
            grounded=False,
            match_type=MatchType.NONE,
            confidence=0.0,
            reason=f"No match found above threshold ({self.semantic_threshold})"
        )

    def _exact_match(self, entity_text: str, ontology: str) -> GroundingResult:
        """Try exact string match."""
        concept = self.cache.lookup_exact(entity_text, ontology)

        if concept:
            return GroundingResult(
                grounded=True,
                concept_id=concept.concept_id,
                preferred_term=concept.preferred_term,
                ontology=ontology,
                match_type=MatchType.EXACT,
                confidence=1.0,
                semantic_type=concept.semantic_type,
                source="local_cache"
            )

        return GroundingResult(grounded=False, match_type=MatchType.NONE)

    def _case_insensitive_match(self, entity_text: str, ontology: str) -> GroundingResult:
        """Try case-insensitive match."""
        concept = self.cache.lookup_case_insensitive(entity_text, ontology)

        if concept:
            return GroundingResult(
                grounded=True,
                concept_id=concept.concept_id,
                preferred_term=concept.preferred_term,
                ontology=ontology,
                match_type=MatchType.CASE_INSENSITIVE,
                confidence=0.98,
                semantic_type=concept.semantic_type,
                source="local_cache"
            )

        return GroundingResult(grounded=False, match_type=MatchType.NONE)

    def _semantic_match(self, entity_text: str, ontology: str) -> GroundingResult:
        """
        Try semantic vector similarity matching.

        Uses the vector store to find semantically similar concepts based on
        cosine similarity of embeddings. Applies threshold-based flagging.

        Args:
            entity_text: The entity text to match
            ontology: Target ontology to filter by

        Returns:
            GroundingResult with semantic match and flagging info
        """
        if not self.vector_store or not self.embedder:
            return GroundingResult(grounded=False, match_type=MatchType.NONE)

        try:
            # Generate embedding for the query
            query_embedding = self.embedder.embed_single(entity_text)

            # Search vector store
            matches = self.vector_store.search(
                query_embedding=query_embedding,
                ontology=ontology,
                top_k=5,
                min_similarity=self.semantic_threshold
            )

            if not matches:
                return GroundingResult(
                    grounded=False,
                    match_type=MatchType.NONE,
                    reason=f"No semantic match above threshold ({self.semantic_threshold})"
                )

            best = matches[0]

            # Determine if flagging is needed based on similarity
            flagged = best.similarity < self.semantic_flag_threshold
            flag_reason = None
            if flagged:
                flag_reason = f"Similarity {best.similarity:.3f} < {self.semantic_flag_threshold} (needs review)"

            # Build alternatives list
            alternatives = None
            if len(matches) > 1:
                alternatives = [
                    {
                        "concept_id": m.concept_id,
                        "preferred_term": m.preferred_term,
                        "score": m.similarity
                    }
                    for m in matches[1:4]  # Up to 3 alternatives
                ]

            return GroundingResult(
                grounded=True,
                concept_id=best.concept_id,
                preferred_term=best.preferred_term,
                ontology=best.ontology,
                match_type=MatchType.SEMANTIC,
                confidence=best.similarity,
                semantic_type=best.semantic_type,
                alternatives=alternatives,
                source="vector_store",
                flagged=flagged,
                flag_reason=flag_reason
            )

        except Exception as e:
            # Log error but don't crash - fall back to other methods
            import logging
            logging.getLogger(__name__).warning(f"Semantic match failed: {e}")
            return GroundingResult(
                grounded=False,
                match_type=MatchType.NONE,
                reason=f"Semantic search error: {str(e)}"
            )

    def _fuzzy_match(self, entity_text: str, ontology: str) -> GroundingResult:
        """Try fuzzy string matching."""
        # Get all terms for this ontology
        all_terms = self.cache.get_all_terms(ontology)

        if not all_terms:
            return GroundingResult(grounded=False, match_type=MatchType.NONE)

        # Find best fuzzy match
        match = process.extractOne(
            entity_text,
            all_terms,
            scorer=fuzz.token_sort_ratio,
            score_cutoff=self.fuzzy_threshold * 100
        )

        if match:
            matched_term, score, _ = match
            confidence = score / 100.0

            # Look up the concept for this term
            concept = self.cache.lookup_exact(matched_term, ontology)
            if not concept:
                concept = self.cache.lookup_case_insensitive(matched_term, ontology)

            if concept:
                # Get alternatives
                alternatives = self._get_fuzzy_alternatives(entity_text, all_terms, matched_term)

                return GroundingResult(
                    grounded=True,
                    concept_id=concept.concept_id,
                    preferred_term=concept.preferred_term,
                    ontology=ontology,
                    match_type=MatchType.FUZZY,
                    confidence=confidence,
                    semantic_type=concept.semantic_type,
                    alternatives=alternatives,
                    source="local_cache"
                )

        return GroundingResult(grounded=False, match_type=MatchType.NONE)

    def _get_fuzzy_alternatives(
        self,
        entity_text: str,
        all_terms: list[str],
        best_match: str,
        max_alternatives: int = 3
    ) -> list[dict]:
        """Get alternative fuzzy matches."""
        matches = process.extract(
            entity_text,
            all_terms,
            scorer=fuzz.token_sort_ratio,
            limit=max_alternatives + 1
        )

        alternatives = []
        for term, score, _ in matches:
            if term != best_match and score >= self.fuzzy_threshold * 100:
                concept = self.cache.lookup_exact(term, "")  # Will match any ontology
                if concept:
                    alternatives.append({
                        "concept_id": concept.concept_id,
                        "preferred_term": concept.preferred_term,
                        "score": score / 100.0
                    })

        return alternatives[:max_alternatives]

    def _api_lookup(self, entity_text: str, ontology: str) -> GroundingResult:
        """Look up entity via API."""
        matches = []

        if ontology == "RxNorm" and self.rxnorm_client:
            # Try exact first
            exact = self.rxnorm_client.search_exact(entity_text)
            if exact:
                return GroundingResult(
                    grounded=True,
                    concept_id=exact.concept_id,
                    preferred_term=exact.preferred_term,
                    ontology="RxNorm",
                    match_type=MatchType.EXACT,
                    confidence=1.0,
                    semantic_type=exact.semantic_type,
                    source="api_lookup"
                )

            # Try approximate
            matches = self.rxnorm_client.search_approximate(entity_text)

        elif self.umls_client:
            if ontology == "SNOMEDCT_US":
                matches = self.umls_client.search_snomed(entity_text)
            elif ontology == "ICD10CM":
                matches = self.umls_client.search_icd10(entity_text)
            elif ontology in ["MedDRA", "MDR"]:
                matches = self.umls_client.search_meddra(entity_text)
            else:
                matches = self.umls_client.search(entity_text, ontology)

        if matches:
            best = matches[0]
            alternatives = [
                {
                    "concept_id": m.concept_id,
                    "preferred_term": m.preferred_term,
                    "score": m.score or 0.8
                }
                for m in matches[1:4]  # Up to 3 alternatives
            ]

            return GroundingResult(
                grounded=True,
                concept_id=best.concept_id,
                preferred_term=best.preferred_term,
                ontology=ontology,
                match_type=MatchType.FUZZY,
                confidence=best.score or 0.85,
                semantic_type=best.semantic_type,
                alternatives=alternatives if alternatives else None,
                source="api_lookup"
            )

        return GroundingResult(grounded=False, match_type=MatchType.NONE)

    def _cache_result(self, entity_text: str, result: GroundingResult) -> None:
        """Cache a successful grounding result."""
        if result.grounded and result.concept_id:
            self.cache.store_mapping(
                raw_term=entity_text,
                ontology=result.ontology or "",
                concept_id=result.concept_id,
                match_type=result.match_type.value,
                confidence=result.confidence,
                normalized_term=result.preferred_term,
            )

    def match_with_fallback_ontologies(
        self,
        entity_text: str,
        ontologies: list[str],
        use_api_fallback: bool = True,
    ) -> GroundingResult:
        """
        Try matching against multiple ontologies in order.

        Args:
            entity_text: The entity text to match
            ontologies: List of ontologies to try in order
            use_api_fallback: Whether to use API if cache miss

        Returns:
            Best GroundingResult found
        """
        best_result = GroundingResult(grounded=False, match_type=MatchType.NONE)

        for ontology in ontologies:
            result = self.match(entity_text, ontology, use_api_fallback)
            if result.grounded:
                if result.confidence > best_result.confidence:
                    best_result = result
                if result.confidence >= 0.95:
                    # High confidence match, no need to try other ontologies
                    break

        return best_result
