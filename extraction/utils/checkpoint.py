"""Checkpoint management for resumable extraction runs.

Provides unified checkpoint format (v1) with backward compatibility for
existing checkpoint formats from test_extraction_with_grounding.py and
extract_mistral_100drugs.py.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


CHECKPOINT_VERSION = "v1"


class CheckpointManager:
    """Manages checkpointing for resumable extraction runs.

    Supports both new v1 format and legacy formats from existing scripts.
    """

    def __init__(self, checkpoint_dir: str = "checkpoints"):
        """Initialize checkpoint manager.

        Args:
            checkpoint_dir: Directory to store checkpoint files
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.state_file = self.checkpoint_dir / "extraction_state.json"
        self.state = None
        self.run_id = None

    def load_state(self) -> Optional[Dict[str, Any]]:
        """Load existing checkpoint state or return None.

        Returns:
            Checkpoint state dict or None if no checkpoint exists
        """
        if self.state_file.exists():
            with open(self.state_file) as f:
                self.state = json.load(f)
                self.run_id = self.state.get("run_id")

                # Migrate legacy format if needed
                if "version" not in self.state:
                    self.state = self._migrate_legacy_checkpoint(self.state)

                return self.state
        return None

    def init_new_run(
        self,
        total_drugs: int,
        config: Dict[str, Any],
        run_id: Optional[str] = None
    ):
        """Initialize a new run.

        Args:
            total_drugs: Total number of drugs to process
            config: Configuration dict for this run
            run_id: Optional run ID (auto-generated if not provided)
        """
        self.run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.state = {
            "version": CHECKPOINT_VERSION,
            "run_id": self.run_id,
            "started_at": datetime.now().isoformat(),
            "last_checkpoint": None,
            "total_drugs": total_drugs,
            "processed_drug_ids": [],
            "last_drug_index": -1,
            "failed_drug_ids": [],
            "batch_job_id": None,
            "config": config,
        }
        self._save_state()

    def _save_state(self):
        """Save current state to file."""
        if self.state is None:
            raise ValueError("Cannot save state: state is None. Call init_new_run() first.")

        self.state["last_checkpoint"] = datetime.now().isoformat()
        with open(self.state_file, "w") as f:
            json.dump(self.state, f, indent=2)

    def mark_drug_complete(self, drug_id: str, drug_index: int):
        """Mark a drug as successfully processed.

        Args:
            drug_id: Unique drug identifier
            drug_index: Index of drug in processing order
        """
        if self.state is None:
            raise ValueError("Cannot mark drug complete: state is None")

        if drug_id not in self.state["processed_drug_ids"]:
            self.state["processed_drug_ids"].append(drug_id)
        self.state["last_drug_index"] = drug_index
        self._save_state()

    def mark_drug_failed(self, drug_id: str):
        """Mark a drug as failed (for batch retry).

        Args:
            drug_id: Unique drug identifier
        """
        if self.state is None:
            raise ValueError("Cannot mark drug failed: state is None")

        if drug_id not in self.state["failed_drug_ids"]:
            self.state["failed_drug_ids"].append(drug_id)
        self._save_state()

    def set_batch_job_id(self, batch_id: str):
        """Store batch job ID for later retrieval.

        Args:
            batch_id: Batch job ID from provider API
        """
        if self.state is None:
            raise ValueError("Cannot set batch job ID: state is None")

        self.state["batch_job_id"] = batch_id
        self._save_state()

    def get_resume_index(self) -> int:
        """Get index to resume from.

        Returns:
            Index to resume processing from (0 if no checkpoint)
        """
        if self.state:
            return self.state.get("last_drug_index", -1) + 1
        return 0

    def get_results_file(self) -> Path:
        """Get path to results file for current run.

        Returns:
            Path to results JSON file
        """
        if self.run_id is None:
            raise ValueError("Cannot get results file: run_id is None")

        return self.checkpoint_dir / f"extraction_results_{self.run_id}.json"

    def append_results(self, results: List[Dict[str, Any]]):
        """Append results to the results file.

        Args:
            results: List of extraction result dicts to append
        """
        results_file = self.get_results_file()

        # Load existing results
        existing = {"results": []}
        if results_file.exists():
            with open(results_file) as f:
                existing = json.load(f)

        # Append new results
        if "results" not in existing:
            existing["results"] = []
        existing["results"].extend(results)

        # Save back
        with open(results_file, "w") as f:
            json.dump(existing, f, indent=2)

    def get_processed_count(self) -> int:
        """Get number of successfully processed drugs.

        Returns:
            Count of processed drugs
        """
        if self.state:
            return len(self.state.get("processed_drug_ids", []))
        return 0

    def get_failed_count(self) -> int:
        """Get number of failed drugs.

        Returns:
            Count of failed drugs
        """
        if self.state:
            return len(self.state.get("failed_drug_ids", []))
        return 0

    def is_drug_processed(self, drug_id: str) -> bool:
        """Check if a drug has already been processed.

        Args:
            drug_id: Unique drug identifier

        Returns:
            True if drug was already processed
        """
        if self.state:
            return drug_id in self.state.get("processed_drug_ids", [])
        return False

    def _migrate_legacy_checkpoint(self, old_state: Dict[str, Any]) -> Dict[str, Any]:
        """Migrate legacy checkpoint format to v1.

        Args:
            old_state: Legacy checkpoint state dict

        Returns:
            Migrated v1 format state dict
        """
        # Add version marker
        old_state["version"] = CHECKPOINT_VERSION

        # Ensure all required fields exist with defaults
        defaults = {
            "processed_drug_ids": [],
            "last_drug_index": -1,
            "failed_drug_ids": [],
            "batch_job_id": None,
            "config": {},
        }

        for key, default_value in defaults.items():
            if key not in old_state:
                old_state[key] = default_value

        return old_state


def load_legacy_mistral_checkpoint(checkpoint_file: str) -> Optional[Dict[str, Any]]:
    """Load legacy checkpoint from extract_mistral_100drugs.py format.

    Legacy format: {"results": [...], "processed_drugs": N}

    Args:
        checkpoint_file: Path to legacy checkpoint file

    Returns:
        Dict with extracted data or None if file doesn't exist
    """
    checkpoint_path = Path(checkpoint_file)
    if not checkpoint_path.exists():
        return None

    with open(checkpoint_path) as f:
        data = json.load(f)

    return {
        "results": data.get("results", []),
        "processed_count": data.get("processed_drugs", 0),
    }
