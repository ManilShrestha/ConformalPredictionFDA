"""Unit tests for provider implementations."""

import pytest
from unittest.mock import Mock, MagicMock, patch

from extraction.providers import get_provider, list_providers
from extraction.providers.base import ExtractionRequest, ExtractionResponse
from extraction.providers.openai_provider import OpenAIProvider
from extraction.providers.together_provider import TogetherProvider


class TestProviderRegistry:
    """Test provider registry functions."""

    def test_list_providers(self):
        """Test listing registered providers."""
        providers = list_providers()

        assert "openai" in providers
        assert "together" in providers
        assert len(providers) >= 2

    def test_get_openai_provider(self):
        """Test getting OpenAI provider from registry."""
        provider = get_provider("openai", api_key="test_key", model="gpt-4o-mini")

        assert isinstance(provider, OpenAIProvider)
        assert provider.provider_name == "openai"
        assert provider.model == "gpt-4o-mini"

    def test_get_together_provider(self):
        """Test getting Together provider from registry."""
        provider = get_provider("together", api_key="test_key")

        assert isinstance(provider, TogetherProvider)
        assert provider.provider_name == "together"

    def test_get_unknown_provider(self):
        """Test that unknown provider raises ValueError."""
        with pytest.raises(ValueError, match="Unknown provider"):
            get_provider("unknown_provider", api_key="test")

    def test_case_insensitive(self):
        """Test that provider names are case-insensitive."""
        provider1 = get_provider("openai", api_key="test")
        provider2 = get_provider("OPENAI", api_key="test")
        provider3 = get_provider("OpenAI", api_key="test")

        assert all(isinstance(p, OpenAIProvider) for p in [provider1, provider2, provider3])


class TestOpenAIProvider:
    """Test OpenAI provider implementation."""

    def test_initialization(self):
        """Test provider initialization."""
        provider = OpenAIProvider(api_key="test_key", model="gpt-4o")

        assert provider.api_key == "test_key"
        assert provider.model == "gpt-4o"
        assert provider.provider_name == "openai"
        assert provider.supports_batch
        assert provider.supports_logprobs

    def test_azure_initialization(self):
        """Test Azure OpenAI initialization."""
        provider = OpenAIProvider(
            api_key="test_key",
            model="gpt-4o",
            is_azure=True,
            azure_endpoint="https://test.openai.azure.com",
            api_version="2024-02-01"
        )

        assert provider.is_azure
        assert provider.provider_name == "azure_openai"

    def test_azure_missing_params(self):
        """Test that Azure initialization fails without required params."""
        with pytest.raises(ValueError, match="azure_endpoint and api_version required"):
            OpenAIProvider(
                api_key="test_key",
                model="gpt-4o",
                is_azure=True
            )

    def test_get_section_prompt(self):
        """Test getting section prompt."""
        provider = OpenAIProvider(api_key="test")

        prompt = provider._get_section_prompt("indications_and_usage")
        assert prompt is not None
        assert len(prompt) > 0

        # Unknown section
        prompt = provider._get_section_prompt("unknown_section")
        assert prompt is None

    def test_get_entity_key(self):
        """Test getting entity key for sections."""
        provider = OpenAIProvider(api_key="test")

        assert provider._get_entity_key("indications_and_usage") == "condition"
        assert provider._get_entity_key("adverse_reactions") == "event"
        assert provider._get_entity_key("drug_interactions") == "interacting_drug"
        assert provider._get_entity_key("unknown") is None

    @patch('extraction.providers.openai_provider.OpenAI')
    def test_parse_response(self, mock_openai):
        """Test parsing raw response."""
        provider = OpenAIProvider(api_key="test")

        raw_response = '{"extractions": [{"condition": "hypertension"}]}'
        request = ExtractionRequest(
            drug_id="001",
            drug_name="Test Drug",
            section_name="indications_and_usage",
            section_text="Treats hypertension"
        )

        result = provider.parse_response(raw_response, request)

        assert isinstance(result, ExtractionResponse)
        assert result.drug_id == "001"
        assert result.drug_name == "Test Drug"
        assert len(result.entities) == 1
        assert result.entities[0]["condition"] == "hypertension"
        assert result.error is None

    @patch('extraction.providers.openai_provider.OpenAI')
    def test_parse_invalid_json(self, mock_openai):
        """Test parsing invalid JSON response."""
        provider = OpenAIProvider(api_key="test")

        raw_response = '{invalid json}'
        request = ExtractionRequest(
            drug_id="001",
            drug_name="Test Drug",
            section_name="indications_and_usage",
            section_text="Test"
        )

        result = provider.parse_response(raw_response, request)

        assert result.error is not None
        assert "JSON parse error" in result.error
        assert len(result.entities) == 0


class TestTogetherProvider:
    """Test Together AI provider implementation."""

    def test_initialization(self):
        """Test provider initialization."""
        provider = TogetherProvider(
            api_key="test_key",
            model="mistralai/Mistral-Small-24B-Instruct-2501"
        )

        assert provider.api_key == "test_key"
        assert provider.model == "mistralai/Mistral-Small-24B-Instruct-2501"
        assert provider.provider_name == "together"
        assert provider.max_retries == 3
        assert provider.retry_delay == 1.0

    def test_custom_retry_params(self):
        """Test initialization with custom retry parameters."""
        provider = TogetherProvider(
            api_key="test_key",
            max_retries=5,
            retry_delay=2.0
        )

        assert provider.max_retries == 5
        assert provider.retry_delay == 2.0

    @patch('extraction.providers.together_provider.Together')
    def test_parse_response(self, mock_together):
        """Test parsing raw response."""
        provider = TogetherProvider(api_key="test")

        raw_response = '{"extractions": [{"event": "nausea", "frequency": "common"}]}'
        request = ExtractionRequest(
            drug_id="002",
            drug_name="Test Drug 2",
            section_name="adverse_reactions",
            section_text="Common side effects include nausea"
        )

        result = provider.parse_response(raw_response, request)

        assert isinstance(result, ExtractionResponse)
        assert result.drug_id == "002"
        assert len(result.entities) == 1
        assert result.entities[0]["event"] == "nausea"
        assert result.error is None


class TestExtractionRequest:
    """Test ExtractionRequest dataclass."""

    def test_creation(self):
        """Test creating extraction request."""
        request = ExtractionRequest(
            drug_id="001",
            drug_name="Aspirin",
            section_name="indications_and_usage",
            section_text="Treats pain and fever",
            custom_id="aspirin_indications"
        )

        assert request.drug_id == "001"
        assert request.drug_name == "Aspirin"
        assert request.section_name == "indications_and_usage"
        assert request.section_text == "Treats pain and fever"
        assert request.custom_id == "aspirin_indications"

    def test_optional_custom_id(self):
        """Test that custom_id is optional."""
        request = ExtractionRequest(
            drug_id="001",
            drug_name="Aspirin",
            section_name="indications_and_usage",
            section_text="Treats pain"
        )

        assert request.custom_id is None


class TestExtractionResponse:
    """Test ExtractionResponse dataclass."""

    def test_creation(self):
        """Test creating extraction response."""
        response = ExtractionResponse(
            drug_id="001",
            drug_name="Aspirin",
            section_name="indications_and_usage",
            entities=[{"condition": "pain"}],
            raw_response='{"extractions": [...]}',
            error=None
        )

        assert response.drug_id == "001"
        assert response.drug_name == "Aspirin"
        assert len(response.entities) == 1
        assert response.error is None

    def test_with_error(self):
        """Test response with error."""
        response = ExtractionResponse(
            drug_id="001",
            drug_name="Aspirin",
            section_name="indications_and_usage",
            entities=[],
            error="API timeout"
        )

        assert response.error == "API timeout"
        assert len(response.entities) == 0

    def test_optional_fields(self):
        """Test that raw_response and error are optional."""
        response = ExtractionResponse(
            drug_id="001",
            drug_name="Aspirin",
            section_name="indications_and_usage",
            entities=[]
        )

        assert response.raw_response is None
        assert response.error is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
