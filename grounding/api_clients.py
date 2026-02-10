"""API clients for RxNorm and UMLS ontology services."""

import os
import time
from dataclasses import dataclass
from typing import Optional
import httpx
from dotenv import load_dotenv

load_dotenv()


@dataclass
class OntologyMatch:
    """Result from an ontology API lookup."""
    concept_id: str
    preferred_term: str
    ontology: str
    semantic_type: Optional[str] = None
    synonyms: Optional[list[str]] = None
    hierarchy: Optional[list[str]] = None
    score: Optional[float] = None


class RateLimiter:
    """Simple rate limiter for API calls."""

    def __init__(self, requests_per_second: float):
        self.min_interval = 1.0 / requests_per_second
        self.last_request = 0.0

    def wait(self):
        """Wait if needed to respect rate limit."""
        now = time.time()
        elapsed = now - self.last_request
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self.last_request = time.time()


class RxNormClient:
    """Client for RxNorm REST API (free, no key required)."""

    BASE_URL = "https://rxnav.nlm.nih.gov/REST"

    def __init__(self, rate_limit: float = 20.0):
        """
        Initialize the RxNorm client.

        Args:
            rate_limit: Maximum requests per second (default: 20)
        """
        self.client = httpx.Client(timeout=30.0)
        self.rate_limiter = RateLimiter(rate_limit)

    def search_exact(self, term: str) -> Optional[OntologyMatch]:
        """
        Search for an exact drug name match.

        Args:
            term: Drug name to search

        Returns:
            OntologyMatch if found, None otherwise
        """
        self.rate_limiter.wait()

        try:
            response = self.client.get(
                f"{self.BASE_URL}/rxcui.json",
                params={"name": term}
            )
            response.raise_for_status()
            data = response.json()

            id_group = data.get("idGroup", {})
            rxnorm_ids = id_group.get("rxnormId", [])

            if rxnorm_ids:
                rxcui = rxnorm_ids[0]
                # Get concept properties
                props = self._get_concept_properties(rxcui)
                return OntologyMatch(
                    concept_id=rxcui,
                    preferred_term=props.get("name", term),
                    ontology="RxNorm",
                    semantic_type=props.get("tty"),
                    score=1.0
                )
        except Exception as e:
            print(f"RxNorm exact search error: {e}")

        return None

    def search_approximate(self, term: str, max_results: int = 5) -> list[OntologyMatch]:
        """
        Search for approximate drug name matches.

        Args:
            term: Drug name to search
            max_results: Maximum results to return

        Returns:
            List of OntologyMatch objects
        """
        self.rate_limiter.wait()

        try:
            response = self.client.get(
                f"{self.BASE_URL}/approximateTerm.json",
                params={"term": term, "maxEntries": max_results}
            )
            response.raise_for_status()
            data = response.json()

            candidates = data.get("approximateGroup", {}).get("candidate", [])
            results = []

            for candidate in candidates:
                rxcui = candidate.get("rxcui")
                score = float(candidate.get("score", 0)) / 100.0  # Normalize to 0-1

                if rxcui:
                    props = self._get_concept_properties(rxcui)
                    results.append(OntologyMatch(
                        concept_id=rxcui,
                        preferred_term=props.get("name", candidate.get("name", "")),
                        ontology="RxNorm",
                        semantic_type=props.get("tty"),
                        score=score
                    ))

            return results
        except Exception as e:
            print(f"RxNorm approximate search error: {e}")

        return []

    def _get_concept_properties(self, rxcui: str) -> dict:
        """Get properties for an RxNorm concept."""
        self.rate_limiter.wait()

        try:
            response = self.client.get(
                f"{self.BASE_URL}/rxcui/{rxcui}/properties.json"
            )
            response.raise_for_status()
            data = response.json()
            return data.get("properties", {})
        except Exception:
            return {}

    def get_related_concepts(self, rxcui: str) -> dict:
        """Get related concepts for an RxNorm concept."""
        self.rate_limiter.wait()

        try:
            response = self.client.get(
                f"{self.BASE_URL}/rxcui/{rxcui}/allrelated.json"
            )
            response.raise_for_status()
            return response.json()
        except Exception:
            return {}

    def close(self):
        """Close the HTTP client."""
        self.client.close()


class UMLSClient:
    """Client for UMLS REST API (requires API key)."""

    BASE_URL = "https://uts-ws.nlm.nih.gov/rest"

    def __init__(self, api_key: Optional[str] = None, rate_limit: float = 1.0):
        """
        Initialize the UMLS client.

        Args:
            api_key: UMLS API key (defaults to UMLS_API_KEY env var)
            rate_limit: Maximum requests per second (default: 1)
        """
        self.api_key = api_key or os.environ.get("UMLS_API_KEY")
        if not self.api_key:
            print("Warning: UMLS API key not set. UMLS lookups will fail.")

        self.client = httpx.Client(timeout=30.0)
        self.rate_limiter = RateLimiter(rate_limit)

    def search(
        self,
        term: str,
        source_vocab: str = "SNOMEDCT_US",
        max_results: int = 10
    ) -> list[OntologyMatch]:
        """
        Search for a term in UMLS.

        Args:
            term: Term to search
            source_vocab: Source vocabulary (e.g., "SNOMEDCT_US", "ICD10CM", "MedDRA")
            max_results: Maximum results to return

        Returns:
            List of OntologyMatch objects
        """
        if not self.api_key:
            return []

        self.rate_limiter.wait()

        try:
            response = self.client.get(
                f"{self.BASE_URL}/search/current",
                params={
                    "string": term,
                    "sabs": source_vocab,
                    "returnIdType": "sourceUi",
                    "pageSize": max_results,
                    "apiKey": self.api_key
                }
            )
            response.raise_for_status()
            data = response.json()

            results = []
            for result in data.get("result", {}).get("results", []):
                results.append(OntologyMatch(
                    concept_id=result.get("ui", ""),
                    preferred_term=result.get("name", ""),
                    ontology=source_vocab,
                    semantic_type=result.get("semanticTypes", [None])[0] if result.get("semanticTypes") else None,
                ))

            return results
        except Exception as e:
            print(f"UMLS search error: {e}")

        return []

    def get_concept(self, cui: str) -> Optional[dict]:
        """
        Get details for a UMLS concept.

        Args:
            cui: Concept Unique Identifier

        Returns:
            Concept details dict or None
        """
        if not self.api_key:
            return None

        self.rate_limiter.wait()

        try:
            response = self.client.get(
                f"{self.BASE_URL}/content/current/CUI/{cui}",
                params={"apiKey": self.api_key}
            )
            response.raise_for_status()
            return response.json().get("result")
        except Exception as e:
            print(f"UMLS concept lookup error: {e}")

        return None

    def get_atoms(self, cui: str, source_vocab: Optional[str] = None) -> list[dict]:
        """
        Get atoms (source-specific representations) for a concept.

        Args:
            cui: Concept Unique Identifier
            source_vocab: Optional source vocabulary filter

        Returns:
            List of atom dicts
        """
        if not self.api_key:
            return []

        self.rate_limiter.wait()

        try:
            params = {"apiKey": self.api_key}
            if source_vocab:
                params["sabs"] = source_vocab

            response = self.client.get(
                f"{self.BASE_URL}/content/current/CUI/{cui}/atoms",
                params=params
            )
            response.raise_for_status()
            return response.json().get("result", [])
        except Exception as e:
            print(f"UMLS atoms lookup error: {e}")

        return []

    def search_snomed(self, term: str, max_results: int = 10) -> list[OntologyMatch]:
        """Convenience method to search SNOMED-CT."""
        return self.search(term, "SNOMEDCT_US", max_results)

    def search_icd10(self, term: str, max_results: int = 10) -> list[OntologyMatch]:
        """Convenience method to search ICD-10-CM."""
        return self.search(term, "ICD10CM", max_results)

    def search_meddra(self, term: str, max_results: int = 10) -> list[OntologyMatch]:
        """Convenience method to search MedDRA."""
        return self.search(term, "MDR", max_results)  # MDR is MedDRA in UMLS

    def close(self):
        """Close the HTTP client."""
        self.client.close()
