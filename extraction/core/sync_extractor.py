"""Synchronous extraction orchestration.

Handles sequential drug-by-drug extraction with checkpointing.
"""

import logging
from typing import Any, Dict, List, Optional

from .extractor import BaseExtractor
from ..providers.base import BaseProvider
from ..utils.checkpoint import CheckpointManager

logger = logging.getLogger(__name__)


class SyncExtractor(BaseExtractor):
    """Synchronous extraction orchestrator.

    Extracts drugs sequentially with periodic checkpointing.
    """

    def __init__(
        self,
        provider: BaseProvider,
        checkpoint_manager: Optional[CheckpointManager] = None,
        sections: Optional[List[str]] = None,
        checkpoint_interval: int = 10
    ):
        """Initialize sync extractor.

        Args:
            provider: LLM provider instance
            checkpoint_manager: Optional checkpoint manager
            sections: List of section names to extract
            checkpoint_interval: Save checkpoint every N drugs (default: 10)
        """
        super().__init__(provider, checkpoint_manager, sections)
        self.checkpoint_interval = checkpoint_interval

    def extract(self, drugs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract entities from drugs synchronously.

        Args:
            drugs: List of drug dicts with FDA label data

        Returns:
            List of extraction result dicts
        """
        all_results = []
        start_idx = 0

        # Resume from checkpoint if available
        if self.checkpoint_manager:
            state = self.checkpoint_manager.load_state()
            if state:
                start_idx = self.checkpoint_manager.get_resume_index()
                logger.info(f"Resuming from drug index {start_idx}")

        # Process each drug
        for drug_idx in range(start_idx, len(drugs)):
            drug = drugs[drug_idx]
            drug_id = self._get_drug_id(drug)
            drug_name = self._get_drug_name(drug)

            # Skip if already processed
            if self._should_skip_drug(drug_id):
                logger.debug(f"Skipping already processed drug: {drug_id}")
                continue

            logger.info(f"Processing drug {drug_idx + 1}/{len(drugs)}: {drug_name} ({drug_id})")

            # Extract all sections for this drug
            drug_results = self._extract_drug(drug, drug_idx)
            all_results.extend(drug_results)

            # Mark drug as complete
            if drug_results:
                self._mark_drug_complete(drug_id, drug_idx)
            else:
                # No results extracted (might be error or no sections available)
                self._mark_drug_failed(drug_id)

            # Periodic checkpointing
            if (drug_idx + 1) % self.checkpoint_interval == 0:
                self._save_results(all_results)
                logger.info(f"Checkpoint saved: {drug_idx + 1} drugs, {len(all_results)} entities")
                all_results = []  # Clear after saving

        # Final save
        if all_results:
            self._save_results(all_results)
            logger.info(f"Final save: {len(all_results)} entities")

        # Return all results (empty if we've been saving incrementally)
        return all_results

    def _extract_drug(self, drug: Dict[str, Any], drug_idx: int) -> List[Dict[str, Any]]:
        """Extract all sections for a single drug.

        Args:
            drug: Drug dict with FDA label data
            drug_idx: Index of drug in list

        Returns:
            List of extraction results for this drug
        """
        drug_results = []

        for section_name in self.sections:
            # Prepare request
            request = self._prepare_extraction_request(drug, section_name, drug_idx)
            if not request:
                continue

            logger.debug(f"  Extracting section: {section_name}")

            try:
                # Call provider sync extraction
                response = self.provider.extract_sync(request)

                # Format result
                result = self._format_extraction_result(response, drug)
                drug_results.append(result)

                # Log extraction
                if response.error:
                    logger.warning(f"    Error: {response.error}")
                else:
                    logger.debug(f"    Extracted {len(response.entities)} entities")

            except Exception as e:
                logger.error(f"    Exception extracting {section_name}: {e}")
                # Continue with next section rather than failing entire drug

        return drug_results
