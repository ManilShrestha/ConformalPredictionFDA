"""Batch extraction orchestration.

Handles batch API workflows: submit → poll → retrieve → parse.
"""

import logging
import time
from typing import Any, Dict, List, Optional

from .extractor import BaseExtractor
from ..providers.base import BaseProvider
from ..utils.checkpoint import CheckpointManager

logger = logging.getLogger(__name__)


class BatchExtractor(BaseExtractor):
    """Batch API extraction orchestrator.

    Submits batch jobs, polls for completion, and retrieves results.
    """

    def __init__(
        self,
        provider: BaseProvider,
        checkpoint_manager: Optional[CheckpointManager] = None,
        sections: Optional[List[str]] = None,
        poll_interval: int = 30,
        max_poll_time: int = 86400  # 24 hours
    ):
        """Initialize batch extractor.

        Args:
            provider: LLM provider instance (must support batch API)
            checkpoint_manager: Optional checkpoint manager
            sections: List of section names to extract
            poll_interval: Seconds between status polls (default: 30)
            max_poll_time: Maximum time to poll in seconds (default: 24 hours)
        """
        super().__init__(provider, checkpoint_manager, sections)

        if not self.provider.supports_batch:
            raise ValueError(f"Provider {self.provider.provider_name} does not support batch API")

        self.poll_interval = poll_interval
        self.max_poll_time = max_poll_time

    def extract(self, drugs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract entities from drugs using batch API.

        Args:
            drugs: List of drug dicts with FDA label data

        Returns:
            List of extraction result dicts
        """
        # Check if we can resume from checkpoint
        if self.checkpoint_manager:
            state = self.checkpoint_manager.load_state()
            if state and state.get("batch_job_id"):
                logger.info(f"Resuming from batch job: {state['batch_job_id']}")
                return self._resume_batch(state["batch_job_id"], drugs)

        # Create new batch job
        logger.info(f"Creating batch job for {len(drugs)} drugs × {len(self.sections)} sections")
        return self._create_and_poll_batch(drugs)

    def _create_and_poll_batch(self, drugs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Create batch job, poll for completion, and retrieve results.

        Args:
            drugs: List of drug dicts

        Returns:
            List of extraction results
        """
        # Prepare all extraction requests
        requests = []
        drug_metadata = {}  # Map custom_id -> drug data

        for drug_idx, drug in enumerate(drugs):
            drug_id = self._get_drug_id(drug)

            # Skip if already processed
            if self._should_skip_drug(drug_id):
                logger.debug(f"Skipping already processed drug: {drug_id}")
                continue

            for section_name in self.sections:
                request = self._prepare_extraction_request(drug, section_name, drug_idx)
                if request:
                    requests.append(request)
                    drug_metadata[request.custom_id] = drug

        if not requests:
            logger.warning("No requests to process (all drugs already processed)")
            return []

        logger.info(f"Submitting batch with {len(requests)} requests")

        # Submit batch job
        batch_id = self.provider.extract_batch(requests)
        logger.info(f"Batch job submitted: {batch_id}")

        # Save batch ID to checkpoint
        if self.checkpoint_manager:
            self.checkpoint_manager.set_batch_job_id(batch_id)

        # Poll for completion
        results = self._poll_and_retrieve(batch_id, drug_metadata)

        return results

    def _resume_batch(self, batch_id: str, drugs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Resume polling an existing batch job.

        Args:
            batch_id: Batch job identifier
            drugs: List of drug dicts (for metadata)

        Returns:
            List of extraction results
        """
        # Rebuild drug metadata map
        drug_metadata = {}
        for drug_idx, drug in enumerate(drugs):
            drug_id = self._get_drug_id(drug)
            for section_name in self.sections:
                custom_id = f"{drug_id}_{section_name}"
                drug_metadata[custom_id] = drug

        logger.info(f"Resuming batch job: {batch_id}")
        return self._poll_and_retrieve(batch_id, drug_metadata)

    def _poll_and_retrieve(
        self,
        batch_id: str,
        drug_metadata: Dict[str, Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Poll batch status and retrieve results when complete.

        Args:
            batch_id: Batch job identifier
            drug_metadata: Map of custom_id -> drug dict

        Returns:
            List of extraction results
        """
        start_time = time.time()
        last_status = None

        while True:
            # Check timeout
            elapsed = time.time() - start_time
            if elapsed > self.max_poll_time:
                raise TimeoutError(f"Batch job {batch_id} exceeded max poll time ({self.max_poll_time}s)")

            # Check status
            status_dict = self.provider.check_batch_status(batch_id)
            status = status_dict["status"].lower() if status_dict["status"] else "unknown"

            # Log progress if changed
            if status != last_status:
                completed = status_dict.get("completed", 0)
                total = status_dict.get("total", 0)
                failed = status_dict.get("failed", 0)

                logger.info(f"Batch {batch_id} status: {status}")
                logger.info(f"  Progress: {completed}/{total} completed, {failed} failed")
                last_status = status

            # Handle different statuses
            if status == "completed":
                completed_count = status_dict.get("completed", 0)
                failed_count = status_dict.get("failed", 0)
                total_count = status_dict.get("total", 0)

                if completed_count == 0 and failed_count > 0:
                    raise RuntimeError(
                        f"Batch {batch_id} finished but all {failed_count}/{total_count} "
                        f"requests failed. Check error file for details."
                    )

                logger.info(f"Batch {batch_id} completed! ({completed_count} succeeded, {failed_count} failed)")
                return self._retrieve_and_format_results(batch_id, drug_metadata)

            elif status == "failed":
                error = status_dict.get("error", "Unknown error")
                raise RuntimeError(f"Batch {batch_id} failed: {error}")

            elif status in ["validating", "in_progress", "finalizing"]:
                # Still processing, continue polling
                time.sleep(self.poll_interval)

            else:
                logger.warning(f"Unknown batch status: {status}. Continuing to poll...")
                time.sleep(self.poll_interval)

    def _retrieve_and_format_results(
        self,
        batch_id: str,
        drug_metadata: Dict[str, Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Retrieve batch results and format them.

        Args:
            batch_id: Batch job identifier
            drug_metadata: Map of custom_id -> drug dict

        Returns:
            List of formatted extraction results
        """
        # Retrieve results from provider
        responses = self.provider.retrieve_batch_results(batch_id)

        logger.info(f"Retrieved {len(responses)} results from batch")

        # Format results
        formatted_results = []
        drugs_processed = set()

        for response in responses:
            custom_id = f"{response.drug_id}_{response.section_name}"
            drug = drug_metadata.get(custom_id)

            if not drug:
                logger.warning(f"No drug metadata for custom_id: {custom_id}")
                continue

            # Fill in drug_name from metadata if missing (batch API doesn't return it)
            if not response.drug_name:
                response.drug_name = self._get_drug_name(drug)

            # Format result
            result = self._format_extraction_result(response, drug)
            formatted_results.append(result)

            # Track which drugs we've processed
            drugs_processed.add(response.drug_id)

        # Mark drugs as complete in checkpoint
        for drug_id in drugs_processed:
            # We don't have drug_idx here, so use -1 as placeholder
            self._mark_drug_complete(drug_id, -1)

        # Save results
        if formatted_results:
            self._save_results(formatted_results)
            logger.info(f"Saved {len(formatted_results)} extraction results")

        return formatted_results
