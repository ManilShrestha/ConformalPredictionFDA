"""Local SQLite-based ontology lookup - fast, no API rate limits."""

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class LocalMatch:
    """Result from local ontology lookup."""
    concept_id: str
    preferred_term: str
    ontology: str
    code: Optional[str] = None
    score: float = 1.0


def escape_fts_query(term: str) -> str:
    """Escape special characters for FTS5 queries."""
    # FTS5 special characters that need escaping: " ( ) * - :
    # Wrap each word in double quotes to treat as literal
    escaped = term.replace('"', '""')
    return f'"{escaped}"'


class LocalOntologyLookup:
    """Fast local lookup using SQLite databases."""

    def __init__(
        self,
        rxnorm_db: str = "/storage/ms5267@drexel.edu/ontologies/sqlite/rxnorm.db",
        umls_db: str = "/storage/ms5267@drexel.edu/ontologies/sqlite/umls.db"
    ):
        self.rxnorm_db = Path(rxnorm_db)
        self.umls_db = Path(umls_db)

        self._rxnorm_conn = None
        self._umls_conn = None

    @property
    def rxnorm_conn(self):
        if self._rxnorm_conn is None and self.rxnorm_db.exists():
            self._rxnorm_conn = sqlite3.connect(str(self.rxnorm_db))
        return self._rxnorm_conn

    @property
    def umls_conn(self):
        if self._umls_conn is None and self.umls_db.exists():
            self._umls_conn = sqlite3.connect(str(self.umls_db))
        return self._umls_conn

    def search_rxnorm(self, term: str, max_results: int = 5) -> list[LocalMatch]:
        """Search RxNorm for drug names."""
        if not self.rxnorm_conn:
            return []

        cursor = self.rxnorm_conn.cursor()
        results = []

        # Try exact match first (case-insensitive)
        cursor.execute("""
            SELECT DISTINCT rxcui, str, tty
            FROM concepts
            WHERE lower(str) = lower(?)
            AND sab = 'RXNORM'
            LIMIT ?
        """, (term, max_results))

        for row in cursor.fetchall():
            results.append(LocalMatch(
                concept_id=row[0],
                preferred_term=row[1],
                ontology="RxNorm",
                code=row[2],
                score=1.0
            ))

        # If no exact match, try FTS with escaped query
        if not results:
            try:
                escaped_term = escape_fts_query(term)
                cursor.execute("""
                    SELECT DISTINCT rxcui, str, sab
                    FROM concepts_fts
                    WHERE concepts_fts MATCH ?
                    LIMIT ?
                """, (escaped_term, max_results))
            except sqlite3.OperationalError:
                pass  # FTS query failed, skip

            for row in cursor.fetchall():
                results.append(LocalMatch(
                    concept_id=row[0],
                    preferred_term=row[1],
                    ontology="RxNorm",
                    score=0.8
                ))

        return results

    def search_umls(
        self,
        term: str,
        source_vocab: str = "SNOMEDCT_US",
        max_results: int = 5
    ) -> list[LocalMatch]:
        """Search UMLS for medical concepts."""
        if not self.umls_conn:
            return []

        cursor = self.umls_conn.cursor()
        results = []

        # Map common ontology names
        sab_map = {
            "SNOMEDCT_US": "SNOMEDCT_US",
            "SNOMED": "SNOMEDCT_US",
            "MDR": "MDR",
            "MedDRA": "MDR",
            "ICD10CM": "ICD10CM",
            "ICD10": "ICD10",
        }
        sab = sab_map.get(source_vocab, source_vocab)

        # Try exact match first (case-insensitive)
        cursor.execute("""
            SELECT DISTINCT cui, str, sab, code
            FROM concepts
            WHERE lower(str) = lower(?)
            AND sab = ?
            LIMIT ?
        """, (term, sab, max_results))

        for row in cursor.fetchall():
            results.append(LocalMatch(
                concept_id=row[0],
                preferred_term=row[1],
                ontology=row[2],
                code=row[3],
                score=1.0
            ))

        # If no exact match, try prefix match
        if not results:
            cursor.execute("""
                SELECT DISTINCT cui, str, sab, code
                FROM concepts
                WHERE lower(str) LIKE lower(?) || '%'
                AND sab = ?
                LIMIT ?
            """, (term, sab, max_results))

            for row in cursor.fetchall():
                results.append(LocalMatch(
                    concept_id=row[0],
                    preferred_term=row[1],
                    ontology=row[2],
                    code=row[3],
                    score=0.9
                ))

        # If still no match, try FTS with escaped query
        if not results:
            try:
                escaped_term = escape_fts_query(term)
                cursor.execute("""
                    SELECT DISTINCT cui, str, sab, code
                    FROM concepts_fts
                    WHERE concepts_fts MATCH ?
                    AND sab = ?
                    LIMIT ?
                """, (escaped_term, sab, max_results))

                for row in cursor.fetchall():
                    results.append(LocalMatch(
                        concept_id=row[0],
                        preferred_term=row[1],
                        ontology=row[2],
                        code=row[3] if len(row) > 3 else None,
                        score=0.7
                    ))
            except sqlite3.OperationalError:
                pass  # FTS query failed, skip

        return results

    def search_snomed(self, term: str, max_results: int = 5) -> list[LocalMatch]:
        """Convenience method for SNOMED-CT."""
        return self.search_umls(term, "SNOMEDCT_US", max_results)

    def search_meddra(self, term: str, max_results: int = 5) -> list[LocalMatch]:
        """Convenience method for MedDRA."""
        return self.search_umls(term, "MDR", max_results)

    def search_icd10(self, term: str, max_results: int = 5) -> list[LocalMatch]:
        """Convenience method for ICD-10-CM."""
        return self.search_umls(term, "ICD10CM", max_results)

    def close(self):
        """Close database connections."""
        if self._rxnorm_conn:
            self._rxnorm_conn.close()
            self._rxnorm_conn = None
        if self._umls_conn:
            self._umls_conn.close()
            self._umls_conn = None


# Quick test
if __name__ == "__main__":
    lookup = LocalOntologyLookup()

    print("Testing RxNorm...")
    for term in ["aspirin", "prednisone", "theophylline"]:
        results = lookup.search_rxnorm(term)
        if results:
            print(f"  {term}: {results[0].preferred_term} ({results[0].concept_id})")
        else:
            print(f"  {term}: NOT FOUND")

    print("\nTesting SNOMED-CT...")
    for term in ["asthma", "hypersensitivity", "diabetes", "bronchospasm"]:
        results = lookup.search_snomed(term)
        if results:
            print(f"  {term}: {results[0].preferred_term} ({results[0].concept_id})")
        else:
            print(f"  {term}: NOT FOUND")

    print("\nTesting MedDRA...")
    for term in ["headache", "nausea", "tremor", "nervousness"]:
        results = lookup.search_meddra(term)
        if results:
            print(f"  {term}: {results[0].preferred_term} ({results[0].concept_id})")
        else:
            print(f"  {term}: NOT FOUND")

    lookup.close()
