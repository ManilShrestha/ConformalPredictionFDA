"""LLM-based extraction with token probability capture."""

import json
import math
import os
import statistics
from datetime import datetime
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI, AzureOpenAI

from .prompts import get_extraction_prompt, get_entity_type, SECTION_PROMPTS
from .schemas import (
    TokenProbability,
    TokenProbabilities,
    Extraction,
    ExtractionResult,
)

load_dotenv()


def get_llm_client(config: dict):
    """
    Factory function to create the appropriate LLM client.

    Args:
        config: Configuration dict with llm settings

    Returns:
        OpenAI or AzureOpenAI client
    """
    provider = config["llm"]["provider"]

    if provider == "azure":
        azure_config = config["llm"]["azure"]
        return AzureOpenAI(
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            azure_endpoint=azure_config["endpoint"],
            api_version=azure_config["api_version"]
        )
    else:
        return OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def get_model_name(config: dict) -> str:
    """Get the model/deployment name based on provider."""
    provider = config["llm"]["provider"]

    if provider == "azure":
        return config["llm"]["azure"]["deployment"]
    else:
        return config["llm"]["openai"]["model"]


class LLMExtractor:
    """Extract structured information from FDA drug label sections."""

    def __init__(self, config: dict):
        """
        Initialize the extractor.

        Args:
            config: Configuration dict with llm settings
        """
        self.config = config
        self.client = get_llm_client(config)
        self.model = get_model_name(config)
        self.provider = config["llm"]["provider"]

    def extract_section(
        self,
        drug_label_id: str,
        drug_name: str,
        section: str,
        section_text: str,
        rxcui: Optional[list[str]] = None,
        unii: Optional[list[str]] = None,
    ) -> ExtractionResult:
        """
        Extract entities from a drug label section.

        Args:
            drug_label_id: Unique ID of the drug label
            drug_name: Name of the drug
            section: Section name (e.g., "adverse_reactions")
            section_text: The text content of the section
            rxcui: Optional RxNorm concept IDs
            unii: Optional UNII identifiers

        Returns:
            ExtractionResult with extractions and token probabilities
        """
        if section not in SECTION_PROMPTS:
            raise ValueError(f"Unknown section: {section}")

        # Build messages
        messages = get_extraction_prompt(section, section_text)

        # Call API with logprobs (REQUIRED for conformal calibration)
        # Models that support logprobs: gpt-4o, gpt-4o-mini, gpt-4-turbo
        # Models that do NOT support logprobs: gpt-5-mini-2025-08-07
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            response_format={"type": "json_object"},
            logprobs=True,
            top_logprobs=5,
            temperature=0.0,  # Deterministic for reproducibility
        )

        # Parse response
        content = response.choices[0].message.content
        logprobs_data = response.choices[0].logprobs.content if response.choices[0].logprobs else []

        # Parse JSON response
        try:
            parsed = json.loads(content)
            raw_extractions = parsed.get("extractions", [])
        except json.JSONDecodeError:
            raw_extractions = []

        # Convert to Extraction objects with token probabilities
        extractions = []
        entity_type = get_entity_type(section)

        for raw_ext in raw_extractions:
            # Get the main entity field based on section type
            entity = self._get_entity_from_extraction(raw_ext, section)

            if not entity:
                continue

            # Compute token probabilities for this entity
            token_probs = self._compute_entity_token_probs(
                entity, content, logprobs_data
            )

            # Build attributes dict (all fields except entity)
            attributes = {k: v for k, v in raw_ext.items()
                         if k not in ["entity", "event", "condition", "interacting_drug", "warning"]}

            extraction = Extraction(
                entity=entity,
                entity_type=entity_type,
                text_span=raw_ext.get("text_span", ""),
                token_probabilities=token_probs,
                attributes=attributes,
                extraction_model=self.model,
            )
            extractions.append(extraction)

        return ExtractionResult(
            drug_label_id=drug_label_id,
            drug_name=drug_name,
            rxcui=rxcui,
            unii=unii,
            section=section,
            section_text=section_text,
            extractions=extractions,
            extraction_model=self.model,
            raw_response=parsed if 'parsed' in dir() else None,
            raw_logprobs=[
                {"token": t.token, "logprob": t.logprob}
                for t in logprobs_data
            ] if logprobs_data else None,
        )

    def _get_entity_from_extraction(self, raw_ext: dict, section: str) -> Optional[str]:
        """Extract the main entity field based on section type."""
        # Map section to primary entity field
        entity_field_map = {
            "indications_and_usage": "condition",
            "adverse_reactions": "event",
            "drug_interactions": "interacting_drug",
            "contraindications": "condition",
            "warnings": "warning",
            "pregnancy": "risk_summary",
            "pediatric_use": "age_group",
            "geriatric_use": "recommendation",
        }

        field = entity_field_map.get(section, "entity")
        return raw_ext.get(field) or raw_ext.get("entity")

    def _compute_entity_token_probs(
        self,
        entity_text: str,
        full_response: str,
        logprobs_data: list,
    ) -> Optional[TokenProbabilities]:
        """
        Compute token probabilities for an extracted entity.

        Args:
            entity_text: The entity string to find
            full_response: The full response content
            logprobs_data: List of token logprob objects from API

        Returns:
            TokenProbabilities object or None if entity not found
        """
        if not logprobs_data or not entity_text:
            return None

        # Find tokens that comprise this entity in the response
        entity_tokens = self._find_entity_tokens(entity_text, full_response, logprobs_data)

        if not entity_tokens:
            return None

        # Compute aggregations
        probs = [math.exp(t.logprob) for t in entity_tokens]

        return TokenProbabilities(
            token_count=len(entity_tokens),
            tokens=[
                TokenProbability(
                    token=t.token,
                    prob=math.exp(t.logprob),
                    logprob=t.logprob
                )
                for t in entity_tokens
            ],
            min_prob=min(probs),
            mean_prob=statistics.mean(probs),
            joint_prob=math.exp(sum(t.logprob for t in entity_tokens)),
        )

    def _find_entity_tokens(
        self,
        entity_text: str,
        full_response: str,
        logprobs_data: list,
    ) -> list:
        """
        Find the tokens that correspond to an entity in the response.

        This handles the case where tokens may not align exactly with
        word boundaries.

        Args:
            entity_text: The entity string to find
            full_response: The full response content
            logprobs_data: List of token logprob objects

        Returns:
            List of token objects that comprise the entity
        """
        # Build cumulative token positions
        token_positions = []
        current_pos = 0

        for token_info in logprobs_data:
            token = token_info.token
            # Find this token in the response starting from current position
            pos = full_response.find(token, current_pos)
            if pos != -1:
                token_positions.append({
                    "token_info": token_info,
                    "start": pos,
                    "end": pos + len(token)
                })
                current_pos = pos + len(token)

        # Find entity in response
        entity_start = full_response.find(entity_text)
        if entity_start == -1:
            # Try case-insensitive
            entity_start = full_response.lower().find(entity_text.lower())

        if entity_start == -1:
            return []

        entity_end = entity_start + len(entity_text)

        # Find overlapping tokens
        entity_tokens = []
        for tp in token_positions:
            # Check if token overlaps with entity span
            if tp["start"] < entity_end and tp["end"] > entity_start:
                entity_tokens.append(tp["token_info"])

        return entity_tokens

    def extract_all_sections(
        self,
        drug_label: dict,
        sections: Optional[list[str]] = None,
    ) -> dict[str, ExtractionResult]:
        """
        Extract from all specified sections of a drug label.

        Args:
            drug_label: The drug label dict from FDA data
            sections: List of sections to extract (defaults to all in config)

        Returns:
            Dict mapping section name to ExtractionResult
        """
        if sections is None:
            sections = self.config["extraction"]["sections"]

        # Get drug identifiers
        drug_label_id = drug_label.get("id", drug_label.get("set_id", "unknown"))
        openfda = drug_label.get("openfda", {})
        drug_name = (openfda.get("brand_name", ["Unknown"]) or ["Unknown"])[0]
        rxcui = openfda.get("rxcui")
        unii = openfda.get("unii")

        results = {}

        for section in sections:
            # Get section text
            section_text_list = drug_label.get(section, [])
            if not section_text_list:
                continue

            section_text = " ".join(section_text_list) if isinstance(section_text_list, list) else str(section_text_list)

            if not section_text.strip():
                continue

            try:
                result = self.extract_section(
                    drug_label_id=drug_label_id,
                    drug_name=drug_name,
                    section=section,
                    section_text=section_text,
                    rxcui=rxcui,
                    unii=unii,
                )
                results[section] = result
            except Exception as e:
                print(f"Error extracting {section} for {drug_name}: {e}")
                continue

        return results
