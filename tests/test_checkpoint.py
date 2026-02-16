"""Unit tests for checkpoint management."""

import json
import tempfile
import shutil
from pathlib import Path
import pytest

from extraction.utils.checkpoint import CheckpointManager, load_legacy_mistral_checkpoint


class TestCheckpointManager:
    """Test CheckpointManager class."""

    def setup_method(self):
        """Create temporary checkpoint directory for each test."""
        self.temp_dir = tempfile.mkdtemp()
        self.checkpoint_mgr = CheckpointManager(self.temp_dir)

    def teardown_method(self):
        """Clean up temporary directory after each test."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_init_new_run(self):
        """Test initializing a new run."""
        config = {"provider": "openai", "model": "gpt-4o-mini"}
        self.checkpoint_mgr.init_new_run(total_drugs=100, config=config)

        assert self.checkpoint_mgr.run_id is not None
        assert self.checkpoint_mgr.state is not None
        assert self.checkpoint_mgr.state["version"] == "v1"
        assert self.checkpoint_mgr.state["total_drugs"] == 100
        assert self.checkpoint_mgr.state["config"] == config
        assert self.checkpoint_mgr.state["processed_drug_ids"] == []
        assert self.checkpoint_mgr.state["failed_drug_ids"] == []

    def test_save_and_load_state(self):
        """Test saving and loading state."""
        config = {"provider": "together"}
        self.checkpoint_mgr.init_new_run(total_drugs=50, config=config)
        run_id = self.checkpoint_mgr.run_id

        # Create new manager and load state
        new_mgr = CheckpointManager(self.temp_dir)
        loaded_state = new_mgr.load_state()

        assert loaded_state is not None
        assert loaded_state["run_id"] == run_id
        assert loaded_state["total_drugs"] == 50
        assert loaded_state["config"]["provider"] == "together"

    def test_mark_drug_complete(self):
        """Test marking drugs as complete."""
        self.checkpoint_mgr.init_new_run(total_drugs=10, config={})

        self.checkpoint_mgr.mark_drug_complete("drug_001", 0)
        self.checkpoint_mgr.mark_drug_complete("drug_002", 1)

        assert len(self.checkpoint_mgr.state["processed_drug_ids"]) == 2
        assert "drug_001" in self.checkpoint_mgr.state["processed_drug_ids"]
        assert "drug_002" in self.checkpoint_mgr.state["processed_drug_ids"]
        assert self.checkpoint_mgr.state["last_drug_index"] == 1

    def test_mark_drug_failed(self):
        """Test marking drugs as failed."""
        self.checkpoint_mgr.init_new_run(total_drugs=10, config={})

        self.checkpoint_mgr.mark_drug_failed("drug_001")
        self.checkpoint_mgr.mark_drug_failed("drug_003")

        assert len(self.checkpoint_mgr.state["failed_drug_ids"]) == 2
        assert "drug_001" in self.checkpoint_mgr.state["failed_drug_ids"]
        assert "drug_003" in self.checkpoint_mgr.state["failed_drug_ids"]

    def test_set_batch_job_id(self):
        """Test setting batch job ID."""
        self.checkpoint_mgr.init_new_run(total_drugs=10, config={})

        self.checkpoint_mgr.set_batch_job_id("batch_abc123")

        assert self.checkpoint_mgr.state["batch_job_id"] == "batch_abc123"

    def test_get_resume_index(self):
        """Test getting resume index."""
        self.checkpoint_mgr.init_new_run(total_drugs=10, config={})

        # Initially should be 0
        assert self.checkpoint_mgr.get_resume_index() == 0

        # After marking some drugs complete
        self.checkpoint_mgr.mark_drug_complete("drug_001", 0)
        self.checkpoint_mgr.mark_drug_complete("drug_002", 1)
        self.checkpoint_mgr.mark_drug_complete("drug_003", 2)

        # Should resume at index 3 (last_drug_index + 1)
        assert self.checkpoint_mgr.get_resume_index() == 3

    def test_get_results_file(self):
        """Test getting results file path."""
        self.checkpoint_mgr.init_new_run(total_drugs=10, config={})
        run_id = self.checkpoint_mgr.run_id

        results_file = self.checkpoint_mgr.get_results_file()

        assert str(results_file).endswith(f"extraction_results_{run_id}.json")
        assert results_file.parent == Path(self.temp_dir)

    def test_append_results(self):
        """Test appending results to file."""
        self.checkpoint_mgr.init_new_run(total_drugs=10, config={})

        # Append first batch of results
        results1 = [{"drug_id": "001", "entities": ["A", "B"]}]
        self.checkpoint_mgr.append_results(results1)

        # Append second batch
        results2 = [{"drug_id": "002", "entities": ["C", "D"]}]
        self.checkpoint_mgr.append_results(results2)

        # Read results file
        results_file = self.checkpoint_mgr.get_results_file()
        with open(results_file) as f:
            data = json.load(f)

        assert "results" in data
        assert len(data["results"]) == 2
        assert data["results"][0]["drug_id"] == "001"
        assert data["results"][1]["drug_id"] == "002"

    def test_get_processed_count(self):
        """Test getting processed drug count."""
        self.checkpoint_mgr.init_new_run(total_drugs=10, config={})

        assert self.checkpoint_mgr.get_processed_count() == 0

        self.checkpoint_mgr.mark_drug_complete("drug_001", 0)
        self.checkpoint_mgr.mark_drug_complete("drug_002", 1)

        assert self.checkpoint_mgr.get_processed_count() == 2

    def test_get_failed_count(self):
        """Test getting failed drug count."""
        self.checkpoint_mgr.init_new_run(total_drugs=10, config={})

        assert self.checkpoint_mgr.get_failed_count() == 0

        self.checkpoint_mgr.mark_drug_failed("drug_001")
        self.checkpoint_mgr.mark_drug_failed("drug_002")

        assert self.checkpoint_mgr.get_failed_count() == 2

    def test_is_drug_processed(self):
        """Test checking if drug is processed."""
        self.checkpoint_mgr.init_new_run(total_drugs=10, config={})

        assert not self.checkpoint_mgr.is_drug_processed("drug_001")

        self.checkpoint_mgr.mark_drug_complete("drug_001", 0)

        assert self.checkpoint_mgr.is_drug_processed("drug_001")
        assert not self.checkpoint_mgr.is_drug_processed("drug_002")

    def test_no_duplicate_processed_drugs(self):
        """Test that marking same drug twice doesn't create duplicates."""
        self.checkpoint_mgr.init_new_run(total_drugs=10, config={})

        self.checkpoint_mgr.mark_drug_complete("drug_001", 0)
        self.checkpoint_mgr.mark_drug_complete("drug_001", 0)

        assert self.checkpoint_mgr.get_processed_count() == 1

    def test_no_duplicate_failed_drugs(self):
        """Test that marking same drug failed twice doesn't create duplicates."""
        self.checkpoint_mgr.init_new_run(total_drugs=10, config={})

        self.checkpoint_mgr.mark_drug_failed("drug_001")
        self.checkpoint_mgr.mark_drug_failed("drug_001")

        assert self.checkpoint_mgr.get_failed_count() == 1

    def test_migrate_legacy_checkpoint(self):
        """Test migrating legacy checkpoint format."""
        # Create legacy checkpoint without version field
        legacy_state = {
            "run_id": "20240101_120000",
            "total_drugs": 100,
        }

        # Save legacy checkpoint
        state_file = Path(self.temp_dir) / "extraction_state.json"
        with open(state_file, "w") as f:
            json.dump(legacy_state, f)

        # Load with checkpoint manager (should migrate)
        mgr = CheckpointManager(self.temp_dir)
        loaded_state = mgr.load_state()

        assert loaded_state is not None
        assert loaded_state["version"] == "v1"
        assert loaded_state["run_id"] == "20240101_120000"
        assert "processed_drug_ids" in loaded_state
        assert "failed_drug_ids" in loaded_state

    def test_custom_run_id(self):
        """Test initializing with custom run_id."""
        custom_id = "my_custom_run_123"
        self.checkpoint_mgr.init_new_run(
            total_drugs=10,
            config={},
            run_id=custom_id
        )

        assert self.checkpoint_mgr.run_id == custom_id
        assert self.checkpoint_mgr.state["run_id"] == custom_id

    def test_error_without_init(self):
        """Test that operations fail without initialization."""
        mgr = CheckpointManager(self.temp_dir)

        with pytest.raises(ValueError, match="Cannot save state"):
            mgr._save_state()

        with pytest.raises(ValueError, match="Cannot mark drug complete"):
            mgr.mark_drug_complete("drug_001", 0)

        with pytest.raises(ValueError, match="Cannot mark drug failed"):
            mgr.mark_drug_failed("drug_001")

        with pytest.raises(ValueError, match="Cannot set batch job ID"):
            mgr.set_batch_job_id("batch_123")


class TestLoadLegacyMistralCheckpoint:
    """Test loading legacy Mistral checkpoint format."""

    def test_load_legacy_checkpoint(self):
        """Test loading legacy Mistral checkpoint."""
        # Create temporary legacy checkpoint
        temp_dir = tempfile.mkdtemp()
        try:
            checkpoint_file = Path(temp_dir) / "mistral_checkpoint_10.json"
            legacy_data = {
                "results": [
                    {"drug_id": "001", "entities": ["A"]},
                    {"drug_id": "002", "entities": ["B"]},
                ],
                "processed_drugs": 10
            }

            with open(checkpoint_file, "w") as f:
                json.dump(legacy_data, f)

            # Load legacy checkpoint
            loaded = load_legacy_mistral_checkpoint(str(checkpoint_file))

            assert loaded is not None
            assert "results" in loaded
            assert "processed_count" in loaded
            assert len(loaded["results"]) == 2
            assert loaded["processed_count"] == 10

        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_load_nonexistent_file(self):
        """Test loading from nonexistent file."""
        result = load_legacy_mistral_checkpoint("nonexistent_file.json")

        assert result is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
