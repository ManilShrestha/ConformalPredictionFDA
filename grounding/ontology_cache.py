"""SQLite-based cache for ontology concepts."""

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional
from dataclasses import dataclass


@dataclass
class CachedConcept:
    """A cached ontology concept."""
    concept_id: str
    preferred_term: str
    ontology: str
    semantic_type: Optional[str] = None
    synonyms: Optional[list[str]] = None
    hierarchy_path: Optional[str] = None
    version: Optional[str] = None
    last_updated: Optional[datetime] = None


class OntologyCache:
    """SQLite cache for ontology concepts with full-text search."""

    def __init__(self, db_path: str):
        """
        Initialize the cache.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        """Initialize database schema."""
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript("""
                -- Main concept table
                CREATE TABLE IF NOT EXISTS concepts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    concept_id TEXT NOT NULL,
                    preferred_term TEXT NOT NULL,
                    ontology TEXT NOT NULL,
                    semantic_type TEXT,
                    synonyms TEXT,  -- JSON array
                    hierarchy_path TEXT,
                    version TEXT,
                    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(concept_id, ontology)
                );

                -- Indexes for fast lookup
                CREATE INDEX IF NOT EXISTS idx_concept_id ON concepts(concept_id);
                CREATE INDEX IF NOT EXISTS idx_ontology ON concepts(ontology);
                CREATE INDEX IF NOT EXISTS idx_preferred_term ON concepts(preferred_term);

                -- Full-text search table
                CREATE VIRTUAL TABLE IF NOT EXISTS concepts_fts USING fts5(
                    concept_id,
                    preferred_term,
                    synonyms,
                    content='concepts',
                    content_rowid='id'
                );

                -- Triggers to keep FTS in sync
                CREATE TRIGGER IF NOT EXISTS concepts_ai AFTER INSERT ON concepts BEGIN
                    INSERT INTO concepts_fts(rowid, concept_id, preferred_term, synonyms)
                    VALUES (new.id, new.concept_id, new.preferred_term, new.synonyms);
                END;

                CREATE TRIGGER IF NOT EXISTS concepts_ad AFTER DELETE ON concepts BEGIN
                    INSERT INTO concepts_fts(concepts_fts, rowid, concept_id, preferred_term, synonyms)
                    VALUES('delete', old.id, old.concept_id, old.preferred_term, old.synonyms);
                END;

                CREATE TRIGGER IF NOT EXISTS concepts_au AFTER UPDATE ON concepts BEGIN
                    INSERT INTO concepts_fts(concepts_fts, rowid, concept_id, preferred_term, synonyms)
                    VALUES('delete', old.id, old.concept_id, old.preferred_term, old.synonyms);
                    INSERT INTO concepts_fts(rowid, concept_id, preferred_term, synonyms)
                    VALUES (new.id, new.concept_id, new.preferred_term, new.synonyms);
                END;

                -- Term mapping cache (for frequently looked up terms)
                CREATE TABLE IF NOT EXISTS term_mappings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    raw_term TEXT NOT NULL,
                    normalized_term TEXT,
                    ontology TEXT NOT NULL,
                    concept_id TEXT,
                    match_type TEXT,
                    confidence REAL,
                    verified BOOLEAN DEFAULT FALSE,
                    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(raw_term, ontology)
                );

                CREATE INDEX IF NOT EXISTS idx_raw_term ON term_mappings(raw_term);
            """)

    def store_concept(self, concept: CachedConcept) -> None:
        """
        Store or update a concept in the cache.

        Args:
            concept: The concept to store
        """
        import json

        synonyms_json = json.dumps(concept.synonyms) if concept.synonyms else None

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO concepts
                (concept_id, preferred_term, ontology, semantic_type, synonyms, hierarchy_path, version, last_updated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                concept.concept_id,
                concept.preferred_term,
                concept.ontology,
                concept.semantic_type,
                synonyms_json,
                concept.hierarchy_path,
                concept.version,
                datetime.utcnow()
            ))

    def lookup_exact(self, term: str, ontology: str) -> Optional[CachedConcept]:
        """
        Look up a concept by exact term match.

        Args:
            term: The term to look up
            ontology: The target ontology

        Returns:
            CachedConcept if found, None otherwise
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("""
                SELECT * FROM concepts
                WHERE preferred_term = ? AND ontology = ?
            """, (term, ontology))
            row = cursor.fetchone()

            if row:
                return self._row_to_concept(row)

        return None

    def lookup_case_insensitive(self, term: str, ontology: str) -> Optional[CachedConcept]:
        """
        Look up a concept by case-insensitive term match.

        Args:
            term: The term to look up
            ontology: The target ontology

        Returns:
            CachedConcept if found, None otherwise
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("""
                SELECT * FROM concepts
                WHERE LOWER(preferred_term) = LOWER(?) AND ontology = ?
            """, (term, ontology))
            row = cursor.fetchone()

            if row:
                return self._row_to_concept(row)

        return None

    def search_fts(self, term: str, ontology: Optional[str] = None, limit: int = 10) -> list[CachedConcept]:
        """
        Full-text search for concepts.

        Args:
            term: The search term
            ontology: Optional ontology filter
            limit: Maximum results to return

        Returns:
            List of matching CachedConcepts
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row

            if ontology:
                cursor = conn.execute("""
                    SELECT c.* FROM concepts c
                    JOIN concepts_fts fts ON c.id = fts.rowid
                    WHERE concepts_fts MATCH ? AND c.ontology = ?
                    ORDER BY rank
                    LIMIT ?
                """, (term, ontology, limit))
            else:
                cursor = conn.execute("""
                    SELECT c.* FROM concepts c
                    JOIN concepts_fts fts ON c.id = fts.rowid
                    WHERE concepts_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                """, (term, limit))

            return [self._row_to_concept(row) for row in cursor.fetchall()]

    def get_all_terms(self, ontology: str) -> list[str]:
        """
        Get all preferred terms for an ontology.

        Args:
            ontology: The ontology to get terms for

        Returns:
            List of preferred terms
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT preferred_term FROM concepts WHERE ontology = ?
            """, (ontology,))
            return [row[0] for row in cursor.fetchall()]

    def store_mapping(
        self,
        raw_term: str,
        ontology: str,
        concept_id: Optional[str],
        match_type: str,
        confidence: float,
        normalized_term: Optional[str] = None,
    ) -> None:
        """
        Store a term mapping in the cache.

        Args:
            raw_term: Original term
            ontology: Target ontology
            concept_id: Matched concept ID (None if not matched)
            match_type: Type of match
            confidence: Confidence score
            normalized_term: Normalized version of the term
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO term_mappings
                (raw_term, normalized_term, ontology, concept_id, match_type, confidence, last_updated)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                raw_term,
                normalized_term,
                ontology,
                concept_id,
                match_type,
                confidence,
                datetime.utcnow()
            ))

    def get_mapping(self, raw_term: str, ontology: str) -> Optional[dict]:
        """
        Get a cached term mapping.

        Args:
            raw_term: The term to look up
            ontology: The target ontology

        Returns:
            Mapping dict if found, None otherwise
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute("""
                SELECT * FROM term_mappings
                WHERE raw_term = ? AND ontology = ?
            """, (raw_term, ontology))
            row = cursor.fetchone()

            if row:
                return dict(row)

        return None

    def get_concept_count(self, ontology: Optional[str] = None) -> int:
        """Get the number of cached concepts."""
        with sqlite3.connect(self.db_path) as conn:
            if ontology:
                cursor = conn.execute(
                    "SELECT COUNT(*) FROM concepts WHERE ontology = ?",
                    (ontology,)
                )
            else:
                cursor = conn.execute("SELECT COUNT(*) FROM concepts")
            return cursor.fetchone()[0]

    def _row_to_concept(self, row: sqlite3.Row) -> CachedConcept:
        """Convert a database row to CachedConcept."""
        import json

        synonyms = None
        if row["synonyms"]:
            try:
                synonyms = json.loads(row["synonyms"])
            except json.JSONDecodeError:
                pass

        return CachedConcept(
            concept_id=row["concept_id"],
            preferred_term=row["preferred_term"],
            ontology=row["ontology"],
            semantic_type=row["semantic_type"],
            synonyms=synonyms,
            hierarchy_path=row["hierarchy_path"],
            version=row["version"],
            last_updated=row["last_updated"],
        )
