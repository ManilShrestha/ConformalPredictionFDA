#!/usr/bin/env python3
"""
One-time script to index ontology concepts into Qdrant vector store.

This script:
1. Loads concepts from UMLS SQLite database (SNOMEDCT_US, MDR, ICD10CM)
2. Loads concepts from RxNorm SQLite database
3. Generates embeddings using OpenAI text-embedding-3-small
4. Stores concepts and embeddings in Qdrant for semantic search

Estimated time: ~30 min with OpenAI batch API
Estimated cost: ~$0.05 one-time

Usage:
    python scripts/index_ontologies.py
    python scripts/index_ontologies.py --ontologies SNOMEDCT_US MDR  # Specific ontologies
    python scripts/index_ontologies.py --max-concepts 10000  # Limit for testing
    python scripts/index_ontologies.py --skip-existing  # Resume interrupted indexing
"""

import argparse
import sqlite3
import sys
from pathlib import Path
from typing import List, Dict, Any
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from grounding.embedder import OpenAIEmbedder
from grounding.vector_store import OntologyVectorStore


# Default paths
DEFAULT_UMLS_DB = "/storage/ms5267@drexel.edu/ontologies/sqlite/umls.db"
DEFAULT_RXNORM_DB = "/storage/ms5267@drexel.edu/ontologies/sqlite/rxnorm.db"
DEFAULT_OUTPUT_DIR = "./cache/qdrant_data"

# Ontologies to index
UMLS_ONTOLOGIES = ["SNOMEDCT_US", "MDR", "ICD10CM"]


def load_umls_concepts(
    db_path: str,
    ontologies: List[str],
    max_concepts: int = None
) -> List[Dict[str, Any]]:
    """
    Load concepts from UMLS SQLite database.

    Args:
        db_path: Path to umls.db
        ontologies: List of ontology codes (sab) to load
        max_concepts: Optional limit per ontology

    Returns:
        List of concept dicts
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    all_concepts = []

    for ontology in ontologies:
        print(f"Loading {ontology} concepts...")

        # Get preferred terms (ispref='Y') or all if not enough preferred
        query = """
            SELECT DISTINCT cui, str, sab, code, tty
            FROM concepts
            WHERE sab = ?
            AND ispref = 'Y'
            ORDER BY cui
        """
        if max_concepts:
            query += f" LIMIT {max_concepts}"

        cursor = conn.execute(query, (ontology,))
        concepts = []

        for row in cursor:
            concepts.append({
                "concept_id": row["cui"],
                "preferred_term": row["str"],
                "ontology": row["sab"],
                "code": row["code"],
                "semantic_type": row["tty"]
            })

        print(f"  Loaded {len(concepts)} concepts from {ontology}")
        all_concepts.extend(concepts)

    conn.close()
    return all_concepts


def load_rxnorm_concepts(
    db_path: str,
    max_concepts: int = None
) -> List[Dict[str, Any]]:
    """
    Load concepts from RxNorm SQLite database.

    Args:
        db_path: Path to rxnorm.db
        max_concepts: Optional limit

    Returns:
        List of concept dicts
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    print("Loading RxNorm concepts...")

    # Get preferred terms from RXNORM source
    query = """
        SELECT DISTINCT rxcui, str, sab, code, tty
        FROM concepts
        WHERE sab = 'RXNORM'
        AND ispref = 'Y'
        ORDER BY rxcui
    """
    if max_concepts:
        query += f" LIMIT {max_concepts}"

    cursor = conn.execute(query)
    concepts = []

    for row in cursor:
        concepts.append({
            "concept_id": row["rxcui"],
            "preferred_term": row["str"],
            "ontology": "RxNorm",
            "code": row["code"],
            "semantic_type": row["tty"]
        })

    conn.close()
    print(f"  Loaded {len(concepts)} concepts from RxNorm")
    return concepts


def deduplicate_concepts(concepts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Remove duplicate concepts based on (concept_id, ontology).

    Keeps first occurrence (preferred term).
    """
    seen = set()
    unique = []

    for c in concepts:
        key = (c["concept_id"], c["ontology"])
        if key not in seen:
            seen.add(key)
            unique.append(c)

    return unique


def embed_and_index(
    concepts: List[Dict[str, Any]],
    embedder: OpenAIEmbedder,
    store: OntologyVectorStore,
    batch_size: int = 2000,
    start_id: int = 0
):
    """
    Generate embeddings and index concepts into vector store.

    Args:
        concepts: List of concept dicts
        embedder: OpenAI embedder instance
        store: Qdrant vector store instance
        batch_size: Batch size for embedding API calls
        start_id: Starting point ID
    """
    total = len(concepts)
    print(f"Indexing {total} concepts (batch_size={batch_size})...")

    with tqdm(total=total, desc="Indexing") as pbar:
        for i in range(0, total, batch_size):
            batch_concepts = concepts[i:i + batch_size]
            texts = [c["preferred_term"] for c in batch_concepts]

            # Generate embeddings
            embeddings = embedder.embed(texts, batch_size=batch_size)

            # Add to vector store
            store.add_concepts(
                concepts=batch_concepts,
                embeddings=embeddings.tolist(),
                batch_size=1000,
                start_id=start_id + i
            )

            pbar.update(len(batch_concepts))


def main():
    parser = argparse.ArgumentParser(
        description="Index ontology concepts into Qdrant vector store"
    )
    parser.add_argument(
        "--umls-db",
        default=DEFAULT_UMLS_DB,
        help=f"Path to UMLS SQLite database (default: {DEFAULT_UMLS_DB})"
    )
    parser.add_argument(
        "--rxnorm-db",
        default=DEFAULT_RXNORM_DB,
        help=f"Path to RxNorm SQLite database (default: {DEFAULT_RXNORM_DB})"
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for Qdrant data (default: {DEFAULT_OUTPUT_DIR})"
    )
    parser.add_argument(
        "--ontologies",
        nargs="+",
        default=UMLS_ONTOLOGIES + ["RxNorm"],
        help=f"Ontologies to index (default: {UMLS_ONTOLOGIES + ['RxNorm']})"
    )
    parser.add_argument(
        "--max-concepts",
        type=int,
        default=None,
        help="Limit concepts per ontology (for testing)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2000,
        help="Batch size for embedding API calls (default: 2000)"
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the vector store collection"
    )
    args = parser.parse_args()

    # Check database files exist
    if not Path(args.umls_db).exists():
        print(f"ERROR: UMLS database not found: {args.umls_db}")
        sys.exit(1)
    if not Path(args.rxnorm_db).exists():
        print(f"ERROR: RxNorm database not found: {args.rxnorm_db}")
        sys.exit(1)

    print("=" * 60)
    print("ONTOLOGY INDEXING")
    print("=" * 60)
    print(f"UMLS DB: {args.umls_db}")
    print(f"RxNorm DB: {args.rxnorm_db}")
    print(f"Output: {args.output_dir}")
    print(f"Ontologies: {args.ontologies}")
    if args.max_concepts:
        print(f"Max concepts per ontology: {args.max_concepts}")
    print()

    # Initialize embedder and store
    print("Initializing embedder...")
    embedder = OpenAIEmbedder()

    print("Initializing vector store...")
    store = OntologyVectorStore(
        data_path=args.output_dir,
        embedding_dim=embedder.embedding_dim
    )

    if args.recreate:
        print("Recreating collection...")
        store.recreate_collection()

    # Load concepts
    all_concepts = []

    # UMLS ontologies
    umls_ontologies = [o for o in args.ontologies if o in UMLS_ONTOLOGIES]
    if umls_ontologies:
        umls_concepts = load_umls_concepts(
            args.umls_db,
            umls_ontologies,
            args.max_concepts
        )
        all_concepts.extend(umls_concepts)

    # RxNorm
    if "RxNorm" in args.ontologies:
        rxnorm_concepts = load_rxnorm_concepts(
            args.rxnorm_db,
            args.max_concepts
        )
        all_concepts.extend(rxnorm_concepts)

    # Deduplicate
    print(f"\nTotal concepts before dedup: {len(all_concepts)}")
    all_concepts = deduplicate_concepts(all_concepts)
    print(f"Total concepts after dedup: {len(all_concepts)}")

    # Index
    print()
    embed_and_index(
        concepts=all_concepts,
        embedder=embedder,
        store=store,
        batch_size=args.batch_size
    )

    # Print stats
    print()
    print("=" * 60)
    print("INDEXING COMPLETE")
    print("=" * 60)
    stats = store.get_collection_stats()
    print(f"Total vectors: {stats['vectors_count']}")
    print(f"Total points: {stats['points_count']}")
    print(f"Status: {stats['status']}")
    print(f"Data path: {stats['data_path']}")

    print()
    print("Concepts per ontology:")
    counts = store.count_by_ontology()
    for ontology, count in counts.items():
        print(f"  {ontology}: {count:,}")


if __name__ == "__main__":
    main()
