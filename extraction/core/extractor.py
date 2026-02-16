"""Base extractor orchestration for drug extraction workflows.

Provides abstract base class for coordinating multi-section extraction
across drugs with progress tracking and error handling.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from ..providers.base import BaseProvider, ExtractionRequest, ExtractionResponse
from ..utils.checkpoint import CheckpointManager
from ..prompts import SECTION_PROMPTS

logger = logging.getLogger(__name__)


class BaseExtractor(ABC):
    """Abstract base class for extraction orchestration.

    Coordinates extraction across multiple drugs and sections,
    with checkpoint management and progress tracking.
    """

    def __init__(
        self,
        provider: BaseProvider,
        checkpoint_manager: Optional[CheckpointManager] = None,
        sections: Optional[List[str]] = None
    ):
        """Initialize base extractor.

        Args:
            provider: LLM provider instance
            checkpoint_manager: Optional checkpoint manager for resumable runs
            sections: List of section names to extract (default: all sections)
        """
        self.provider = provider
        self.checkpoint_manager = checkpoint_manager
        self.sections = sections or list(SECTION_PROMPTS.keys())

        # Validate sections
        invalid_sections = [s for s in self.sections if s not in SECTION_PROMPTS]
        if invalid_sections:
            raise ValueError(f"Invalid sections: {invalid_sections}")

    @abstractmethod
    def extract(self, drugs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract entities from drugs.

        Args:
            drugs: List of drug dicts with FDA label data

        Returns:
            List of extraction result dicts
        """
        pass

    def _prepare_extraction_request(
        self,
        drug: Dict[str, Any],
        section_name: str,
        drug_idx: int
    ) -> Optional[ExtractionRequest]:
        """Prepare extraction request for a drug section.

        Args:
            drug: Drug dict with FDA label data
            section_name: Section name (e.g., 'indications_and_usage')
            drug_idx: Index of drug in list

        Returns:
            ExtractionRequest or None if section not available
        """
        # Extract drug metadata
        drug_id = self._get_drug_id(drug)
        drug_name = self._get_drug_name(drug)

        # Get section text
        section_text = drug.get(section_name, [])
        if not section_text:
            return None

        # Convert to string if needed
        if isinstance(section_text, list):
            section_text = " ".join(section_text)
        else:
            section_text = str(section_text)

        # Truncate if too long (8000 char limit)
        if len(section_text) > 8000:
            section_text = section_text[:8000] + "..."

        # Create custom_id for tracking
        custom_id = f"{drug_id}_{section_name}"

        return ExtractionRequest(
            drug_id=drug_id,
            drug_name=drug_name,
            section_name=section_name,
            section_text=section_text,
            custom_id=custom_id
        )

    def _get_drug_id(self, drug: Dict[str, Any]) -> str:
        """Extract drug ID from drug data.

        Args:
            drug: Drug dict

        Returns:
            Drug ID string
        """
        # Try direct ID field
        if "id" in drug:
            return str(drug["id"])

        # Try openfda application number
        openfda = drug.get("openfda", {})
        if openfda.get("application_number"):
            app_numbers = openfda["application_number"]
            if isinstance(app_numbers, list) and app_numbers:
                return str(app_numbers[0])

        return "unknown"

    def _get_drug_name(self, drug: Dict[str, Any]) -> str:
        """Extract drug name from drug data.

        Args:
            drug: Drug dict

        Returns:
            Drug name string
        """
        openfda = drug.get("openfda", {})

        # Try brand name first
        brand_names = openfda.get("brand_name", [])
        if brand_names and isinstance(brand_names, list):
            brand_name = brand_names[0]
            if brand_name and brand_name != "Unknown":
                return brand_name

        # Try generic name
        generic_names = openfda.get("generic_name", [])
        if generic_names and isinstance(generic_names, list):
            generic_name = generic_names[0]
            if generic_name:
                return generic_name

        # Try extracting from SPL data
        spl_data = drug.get("spl_product_data_elements", "")
        if isinstance(spl_data, list):
            spl_data = " ".join(spl_data)

        if spl_data:
            # Simple extraction: first word is often brand name
            words = str(spl_data).strip().split()
            if words:
                return words[0]

        return "Unknown"

    def _format_extraction_result(
        self,
        response: ExtractionResponse,
        drug: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Format extraction response into result dict.

        Args:
            response: Extraction response from provider
            drug: Original drug dict

        Returns:
            Formatted result dict
        """
        result = {
            "drug_id": response.drug_id,
            "drug_name": response.drug_name,
            "section": response.section_name,
            "entities": response.entities,
            "error": response.error,
            "raw_response": response.raw_response,
            "full_logprobs": response.full_logprobs,
            "response_metadata": response.response_metadata,
            "provider": self.provider.provider_name,
            "model": self.provider.model,
        }

        # Add drug metadata
        openfda = drug.get("openfda", {})
        result["generic_name"] = (openfda.get("generic_name", []) or [""])[0] if isinstance(openfda.get("generic_name"), list) else ""

        return result

    def _should_skip_drug(self, drug_id: str) -> bool:
        """Check if drug should be skipped (already processed).

        Args:
            drug_id: Drug identifier

        Returns:
            True if drug should be skipped
        """
        if self.checkpoint_manager:
            return self.checkpoint_manager.is_drug_processed(drug_id)
        return False

    def _mark_drug_complete(self, drug_id: str, drug_idx: int):
        """Mark drug as successfully processed.

        Args:
            drug_id: Drug identifier
            drug_idx: Index of drug in list
        """
        if self.checkpoint_manager:
            self.checkpoint_manager.mark_drug_complete(drug_id, drug_idx)

    def _mark_drug_failed(self, drug_id: str):
        """Mark drug as failed.

        Args:
            drug_id: Drug identifier
        """
        if self.checkpoint_manager:
            self.checkpoint_manager.mark_drug_failed(drug_id)

    def _save_results(self, results: List[Dict[str, Any]]):
        """Save results to checkpoint file.

        Args:
            results: List of extraction results
        """
        if self.checkpoint_manager:
            self.checkpoint_manager.append_results(results)
