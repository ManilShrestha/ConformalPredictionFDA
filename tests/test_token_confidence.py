"""Unit tests for token confidence utilities."""

import math
import pytest
from extraction.utils.token_confidence import (
    build_token_spans,
    find_entity_token_probs,
    compute_confidence_metrics,
)


class TestBuildTokenSpans:
    """Test build_token_spans function."""

    def test_openai_format(self):
        """Test with OpenAI-style token objects."""
        class Token:
            def __init__(self, token, logprob):
                self.token = token
                self.logprob = logprob

        tokens = [
            Token("Hello", -0.5),
            Token(" world", -0.3),
            Token("!", -0.1),
        ]

        full_text, spans = build_token_spans(tokens)

        assert full_text == "Hello world!"
        assert len(spans) == 3
        assert spans[0] == {"start": 0, "end": 5, "token": "Hello", "logprob": -0.5}
        assert spans[1] == {"start": 5, "end": 11, "token": " world", "logprob": -0.3}
        assert spans[2] == {"start": 11, "end": 12, "token": "!", "logprob": -0.1}

    def test_together_dict_format(self):
        """Test with Together AI-style dict format."""
        tokens = [
            {"token": "The", "logprob": -0.2},
            {"token": " drug", "logprob": -0.4},
            {"token": " works", "logprob": -0.3},
        ]

        full_text, spans = build_token_spans(tokens)

        assert full_text == "The drug works"
        assert len(spans) == 3
        assert spans[0]["token"] == "The"
        assert spans[1]["token"] == " drug"
        assert spans[2]["token"] == " works"

    def test_empty_tokens(self):
        """Test with empty token list."""
        full_text, spans = build_token_spans([])

        assert full_text == ""
        assert spans == []

    def test_mixed_dict_missing_keys(self):
        """Test dict format with missing keys (defaults to empty/0)."""
        tokens = [
            {"token": "test"},  # Missing logprob
            {},  # Missing both
        ]

        full_text, spans = build_token_spans(tokens)

        assert full_text == "test"
        assert len(spans) == 2
        assert spans[0]["logprob"] == 0
        assert spans[1]["token"] == ""


class TestFindEntityTokenProbs:
    """Test find_entity_token_probs function."""

    def setup_method(self):
        """Setup test data."""
        self.full_text = 'The drug treats {"condition": "hypertension"} effectively.'
        self.spans = [
            {"start": 0, "end": 3, "token": "The", "logprob": -0.1},
            {"start": 3, "end": 8, "token": " drug", "logprob": -0.2},
            {"start": 8, "end": 15, "token": " treats", "logprob": -0.15},
            {"start": 15, "end": 17, "token": ' {"', "logprob": -0.25},
            {"start": 17, "end": 26, "token": 'condition', "logprob": -0.3},
            {"start": 26, "end": 30, "token": '": "', "logprob": -0.05},
            {"start": 30, "end": 42, "token": "hypertension", "logprob": -0.4},
            {"start": 42, "end": 44, "token": '"}', "logprob": -0.1},
            {"start": 44, "end": 57, "token": " effectively.", "logprob": -0.2},
        ]

    def test_exact_match(self):
        """Test finding entity with exact match."""
        result = find_entity_token_probs(self.spans, self.full_text, "hypertension")

        assert result is not None
        # Token spans may include overlapping tokens like quotes
        assert result["token_count"] >= 1
        assert "hypertension" in result["tokens"]
        assert len(result["token_logprobs"]) >= 1

    def test_case_insensitive_match(self):
        """Test case-insensitive matching."""
        result = find_entity_token_probs(self.spans, self.full_text, "HYPERTENSION")

        assert result is not None
        assert result["token_count"] >= 1

    def test_multi_token_entity(self):
        """Test entity spanning multiple tokens."""
        full_text = "The condition is heart failure."
        spans = [
            {"start": 0, "end": 3, "token": "The", "logprob": -0.1},
            {"start": 3, "end": 13, "token": " condition", "logprob": -0.2},
            {"start": 13, "end": 16, "token": " is", "logprob": -0.05},
            {"start": 16, "end": 22, "token": " heart", "logprob": -0.3},
            {"start": 22, "end": 30, "token": " failure", "logprob": -0.35},
            {"start": 30, "end": 31, "token": ".", "logprob": -0.1},
        ]

        result = find_entity_token_probs(spans, full_text, "heart failure")

        assert result is not None
        assert result["token_count"] == 2
        assert result["tokens"] == [" heart", " failure"]
        assert len(result["token_logprobs"]) == 2

    def test_entity_not_found(self):
        """Test entity that doesn't exist in text."""
        result = find_entity_token_probs(self.spans, self.full_text, "diabetes")

        assert result is None

    def test_quoted_entity(self):
        """Test entity in JSON quoted format."""
        # The function tries to find "condition" which appears in quotes
        result = find_entity_token_probs(self.spans, self.full_text, "condition")

        assert result is not None
        assert result["token_count"] >= 1

    def test_confidence_calculations(self):
        """Test that confidence metrics are calculated correctly."""
        full_text = "pain"
        spans = [
            {"start": 0, "end": 4, "token": "pain", "logprob": -0.5},
        ]

        result = find_entity_token_probs(spans, full_text, "pain")

        assert result is not None
        # Check all required keys
        assert "token_count" in result
        assert "tokens" in result
        assert "token_logprobs" in result
        assert "token_probs" in result
        assert "joint_prob" in result
        assert "prob_avg" in result
        assert "prob_min" in result
        assert "logprob_sum" in result
        assert "logprob_avg" in result

        # Verify calculations
        assert result["prob_avg"] == pytest.approx(math.exp(-0.5), abs=0.01)
        assert result["prob_min"] == pytest.approx(math.exp(-0.5), abs=0.01)
        assert result["joint_prob"] == pytest.approx(math.exp(-0.5), abs=0.01)


class TestComputeConfidenceMetrics:
    """Test compute_confidence_metrics function."""

    def test_single_logprob(self):
        """Test with single log probability."""
        result = compute_confidence_metrics([-0.5])

        assert result is not None
        assert result["token_count"] == 1
        assert result["logprob_sum"] == pytest.approx(-0.5, abs=0.01)
        assert result["logprob_avg"] == pytest.approx(-0.5, abs=0.01)
        assert result["prob_avg"] == pytest.approx(math.exp(-0.5), abs=0.01)
        assert result["prob_min"] == pytest.approx(math.exp(-0.5), abs=0.01)
        assert result["prob_joint"] == pytest.approx(math.exp(-0.5), abs=0.01)

    def test_multiple_logprobs(self):
        """Test with multiple log probabilities."""
        logprobs = [-0.3, -0.5, -0.2]
        result = compute_confidence_metrics(logprobs)

        assert result is not None
        assert result["token_count"] == 3
        assert result["logprob_sum"] == pytest.approx(-1.0, abs=0.01)
        assert result["logprob_avg"] == pytest.approx(-1.0 / 3, abs=0.01)
        assert result["prob_min"] == pytest.approx(math.exp(-0.5), abs=0.01)  # Min of probs
        assert result["prob_joint"] == pytest.approx(math.exp(-1.0), abs=0.01)

    def test_empty_logprobs(self):
        """Test with empty logprobs list."""
        result = compute_confidence_metrics([])

        assert result is None

    def test_none_input(self):
        """Test with None input."""
        result = compute_confidence_metrics(None)

        assert result is None

    def test_high_confidence(self):
        """Test with very high confidence (logprobs close to 0)."""
        logprobs = [-0.01, -0.02, -0.01]
        result = compute_confidence_metrics(logprobs)

        assert result is not None
        assert result["prob_avg"] > 0.96  # Should be very high
        assert result["prob_min"] > 0.96

    def test_low_confidence(self):
        """Test with low confidence (very negative logprobs)."""
        logprobs = [-5.0, -4.5, -6.0]
        result = compute_confidence_metrics(logprobs)

        assert result is not None
        assert result["prob_avg"] < 0.01  # Should be very low
        assert result["prob_min"] < 0.01


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
