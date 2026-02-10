"""
Qdrant vector store for semantic ontology search.

Uses local file persistence (no Docker required).
"""

from dataclasses import dataclass
from typing import Optional, List, Dict, Any
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


@dataclass
class SemanticMatch:
    """Result from semantic vector search."""
    concept_id: str
    preferred_term: str
    ontology: str
    similarity: float  # cosine similarity 0.0-1.0
    code: Optional[str] = None
    semantic_type: Optional[str] = None


class OntologyVectorStore:
    """
    Qdrant-based vector store for ontology concepts.

    Uses local file persistence - no Docker required.
    Stores embeddings and metadata for fast semantic similarity search.
    """

    COLLECTION_NAME = "ontology_concepts"

    def __init__(
        self,
        data_path: str = "./cache/qdrant_data",
        embedding_dim: int = 1536,  # OpenAI text-embedding-3-small
    ):
        """
        Initialize the vector store.

        Args:
            data_path: Path for local Qdrant data storage
            embedding_dim: Dimension of embeddings (1536 for OpenAI)
        """
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        self.data_path = Path(data_path)
        self.data_path.mkdir(parents=True, exist_ok=True)
        self.embedding_dim = embedding_dim

        # Initialize Qdrant with local file persistence
        self.client = QdrantClient(path=str(self.data_path))

        # Ensure collection exists
        self._ensure_collection()

    def _ensure_collection(self):
        """Create collection if it doesn't exist."""
        from qdrant_client.models import Distance, VectorParams

        collections = self.client.get_collections().collections
        exists = any(c.name == self.COLLECTION_NAME for c in collections)

        if not exists:
            self.client.create_collection(
                collection_name=self.COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=self.embedding_dim,
                    distance=Distance.COSINE
                )
            )
            logger.info(f"Created collection '{self.COLLECTION_NAME}' with dim={self.embedding_dim}")

    def add_concepts(
        self,
        concepts: List[Dict[str, Any]],
        embeddings: List[List[float]],
        batch_size: int = 1000,
        start_id: int = 0
    ) -> int:
        """
        Add concepts with their embeddings to the store.

        Args:
            concepts: List of concept dicts with keys:
                - concept_id: UMLS CUI or RxNorm ID
                - preferred_term: Canonical name
                - ontology: Source ontology (SNOMEDCT_US, MDR, RxNorm, ICD10CM)
                - code: Optional ontology-specific code
                - semantic_type: Optional semantic type
            embeddings: List of embedding vectors (same length as concepts)
            batch_size: Number of points per upsert operation
            start_id: Starting point ID for this batch

        Returns:
            Number of concepts added
        """
        from qdrant_client.models import PointStruct

        if len(concepts) != len(embeddings):
            raise ValueError(f"Concepts ({len(concepts)}) and embeddings ({len(embeddings)}) must have same length")

        points = []
        added = 0

        for i, (concept, embedding) in enumerate(zip(concepts, embeddings)):
            point_id = start_id + i

            points.append(PointStruct(
                id=point_id,
                vector=embedding if isinstance(embedding, list) else embedding.tolist(),
                payload={
                    "concept_id": concept["concept_id"],
                    "preferred_term": concept["preferred_term"],
                    "ontology": concept["ontology"],
                    "code": concept.get("code"),
                    "semantic_type": concept.get("semantic_type"),
                }
            ))

            # Batch upsert
            if len(points) >= batch_size:
                self.client.upsert(
                    collection_name=self.COLLECTION_NAME,
                    points=points
                )
                added += len(points)
                points = []

        # Final batch
        if points:
            self.client.upsert(
                collection_name=self.COLLECTION_NAME,
                points=points
            )
            added += len(points)

        return added

    def search(
        self,
        query_embedding: List[float],
        ontology: Optional[str] = None,
        ontologies: Optional[List[str]] = None,
        top_k: int = 5,
        min_similarity: float = 0.0
    ) -> List[SemanticMatch]:
        """
        Search for semantically similar concepts.

        Args:
            query_embedding: Query vector
            ontology: Single ontology to filter by (e.g., "SNOMEDCT_US")
            ontologies: List of ontologies to filter by (takes precedence over ontology)
            top_k: Number of results to return
            min_similarity: Minimum cosine similarity threshold

        Returns:
            List of SemanticMatch objects sorted by similarity (descending)
        """
        from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny

        # Build filter
        filter_condition = None
        if ontologies:
            filter_condition = Filter(
                must=[
                    FieldCondition(
                        key="ontology",
                        match=MatchAny(any=ontologies)
                    )
                ]
            )
        elif ontology:
            filter_condition = Filter(
                must=[
                    FieldCondition(
                        key="ontology",
                        match=MatchValue(value=ontology)
                    )
                ]
            )

        results = self.client.search(
            collection_name=self.COLLECTION_NAME,
            query_vector=query_embedding,
            query_filter=filter_condition,
            limit=top_k,
            score_threshold=min_similarity
        )

        matches = []
        for r in results:
            matches.append(SemanticMatch(
                concept_id=r.payload["concept_id"],
                preferred_term=r.payload["preferred_term"],
                ontology=r.payload["ontology"],
                similarity=r.score,
                code=r.payload.get("code"),
                semantic_type=r.payload.get("semantic_type")
            ))

        return matches

    def search_with_fallback(
        self,
        query_embedding: List[float],
        ontologies: List[str],
        top_k: int = 5,
        min_similarity: float = 0.7,
        high_confidence: float = 0.95
    ) -> List[SemanticMatch]:
        """
        Search with multi-ontology fallback strategy.

        Tries ontologies in order, returns first high-confidence match
        or best overall match if none exceed high_confidence threshold.

        Args:
            query_embedding: Query vector
            ontologies: List of ontologies to try in priority order
            top_k: Number of results per ontology
            min_similarity: Minimum similarity to consider
            high_confidence: Threshold for early return

        Returns:
            List of SemanticMatch objects
        """
        all_matches = []

        for ontology in ontologies:
            matches = self.search(
                query_embedding=query_embedding,
                ontology=ontology,
                top_k=top_k,
                min_similarity=min_similarity
            )

            if matches:
                # Early return if high confidence match found
                if matches[0].similarity >= high_confidence:
                    return matches

                all_matches.extend(matches)

        # Sort all matches by similarity and return top_k
        all_matches.sort(key=lambda m: m.similarity, reverse=True)
        return all_matches[:top_k]

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection."""
        info = self.client.get_collection(self.COLLECTION_NAME)
        # Handle different qdrant-client versions (vectors_count vs points_count)
        vectors_count = getattr(info, 'vectors_count', None) or info.points_count
        return {
            "vectors_count": vectors_count,
            "points_count": info.points_count,
            "status": str(info.status),
            "embedding_dim": self.embedding_dim,
            "data_path": str(self.data_path)
        }

    def count_by_ontology(self) -> Dict[str, int]:
        """Count concepts per ontology."""
        # Use scroll to count - more efficient than search
        counts = {}
        ontologies = ["SNOMEDCT_US", "MDR", "ICD10CM", "RxNorm"]

        for ontology in ontologies:
            from qdrant_client.models import Filter, FieldCondition, MatchValue

            result = self.client.count(
                collection_name=self.COLLECTION_NAME,
                count_filter=Filter(
                    must=[
                        FieldCondition(
                            key="ontology",
                            match=MatchValue(value=ontology)
                        )
                    ]
                )
            )
            counts[ontology] = result.count

        return counts

    def delete_collection(self):
        """Delete the entire collection (use with caution)."""
        self.client.delete_collection(self.COLLECTION_NAME)
        logger.warning(f"Deleted collection '{self.COLLECTION_NAME}'")

    def recreate_collection(self):
        """Delete and recreate the collection."""
        self.delete_collection()
        self._ensure_collection()


# Convenience function
def get_vector_store(
    data_path: str = "./cache/qdrant_data",
    embedding_dim: int = 1536
) -> OntologyVectorStore:
    """Get a configured vector store instance."""
    return OntologyVectorStore(data_path=data_path, embedding_dim=embedding_dim)
