"""Section-specific prompts for FDA drug label extraction."""

SYSTEM_PROMPT = """You are a medical information extraction system. Your task is to extract structured information from FDA drug label sections.

Rules:
1. Only extract information explicitly stated in the text
2. Use the exact wording from the source when possible
3. If information is not present, return an empty extractions list
4. Return valid JSON matching the requested schema"""


SECTION_PROMPTS = {
    "indications_and_usage": {
        "instruction": """Extract all medical conditions and indications from this FDA drug label section.

For each indication, extract:
- condition: The disease, symptom, or condition the drug treats
- indication_type: "treatment" | "prevention" | "management" | "relief"
- population: Any specific patient population mentioned (e.g., "adults", "children 12 and older")
- text_span: The exact text from which this was extracted

Return JSON:
{
  "extractions": [
    {
      "condition": "string",
      "indication_type": "string",
      "population": "string or null",
      "text_span": "string"
    }
  ]
}""",
        "entity_type": "indication",
        "target_ontology": ["SNOMEDCT_US", "ICD10CM"]
    },

    "adverse_reactions": {
        "instruction": """Extract all adverse reactions/events from this FDA drug label section.

For each adverse event, extract:
- event: The adverse reaction name
- frequency: "very_common" (>10%) | "common" (1-10%) | "uncommon" (0.1-1%) | "rare" (<0.1%) | "unknown"
- severity: "mild" | "moderate" | "severe" | "unknown"
- body_system: The organ system affected (e.g., "Cardiovascular", "Nervous System")
- text_span: The exact text from which this was extracted

Return JSON:
{
  "extractions": [
    {
      "event": "string",
      "frequency": "string",
      "severity": "string",
      "body_system": "string or null",
      "text_span": "string"
    }
  ]
}""",
        "entity_type": "adverse_event",
        "target_ontology": ["MedDRA"]
    },

    "drug_interactions": {
        "instruction": """Extract all drug interactions from this FDA drug label section.

For each interaction, extract:
- interacting_drug: The drug name or drug class that interacts
- interaction_type: "contraindicated" | "major" | "moderate" | "minor"
- mechanism: Brief description of the interaction mechanism if mentioned
- clinical_effect: The clinical consequence of the interaction
- recommendation: Any dosing or monitoring recommendation
- text_span: The exact text from which this was extracted

Return JSON:
{
  "extractions": [
    {
      "interacting_drug": "string",
      "interaction_type": "string",
      "mechanism": "string or null",
      "clinical_effect": "string",
      "recommendation": "string or null",
      "text_span": "string"
    }
  ]
}""",
        "entity_type": "drug_interaction",
        "target_ontology": ["RxNorm", "DrugBank"]
    },

    "contraindications": {
        "instruction": """Extract all contraindications from this FDA drug label section.

For each contraindication, extract:
- condition: The condition, situation, or patient characteristic that contraindicates use
- contraindication_type: "absolute" | "relative"
- reason: Why this is a contraindication if stated
- text_span: The exact text from which this was extracted

Return JSON:
{
  "extractions": [
    {
      "condition": "string",
      "contraindication_type": "string",
      "reason": "string or null",
      "text_span": "string"
    }
  ]
}""",
        "entity_type": "contraindication",
        "target_ontology": ["SNOMEDCT_US"]
    },

    "warnings": {
        "instruction": """Extract all warnings and precautions from this FDA drug label section.

For each warning, extract:
- warning: The warning or precaution
- category: "boxed_warning" | "warning" | "precaution"
- condition: Any associated medical condition
- risk: The specific risk being warned about
- text_span: The exact text from which this was extracted

Return JSON:
{
  "extractions": [
    {
      "warning": "string",
      "category": "string",
      "condition": "string or null",
      "risk": "string",
      "text_span": "string"
    }
  ]
}""",
        "entity_type": "warning",
        "target_ontology": ["MedDRA", "SNOMEDCT_US"]
    },

    "pregnancy": {
        "instruction": """Extract pregnancy-related information from this FDA drug label section.

Extract:
- pregnancy_category: FDA pregnancy category if mentioned (A, B, C, D, X) or null
- risk_summary: Summary of pregnancy risks
- recommendations: Any recommendations for pregnant patients
- lactation_info: Information about breastfeeding if mentioned
- text_span: The exact text from which this was extracted

Return JSON:
{
  "extractions": [
    {
      "pregnancy_category": "string or null",
      "risk_summary": "string",
      "recommendations": "string or null",
      "lactation_info": "string or null",
      "text_span": "string"
    }
  ]
}""",
        "entity_type": "pregnancy_info",
        "target_ontology": ["SNOMEDCT_US"]
    },

    "pediatric_use": {
        "instruction": """Extract pediatric use information from this FDA drug label section.

For each pediatric recommendation, extract:
- age_group: The age range (e.g., "under 2 years", "2-12 years", "12-17 years")
- indication: The specific condition or use the recommendation applies to (e.g., "asthma", "allergic rhinitis", "exercise-induced bronchoconstriction"). Use "general" only if the recommendation applies to ALL indications for this drug.
- recommendation: Whether use is approved, not recommended, or contraindicated
- dosing_info: Any pediatric-specific dosing if mentioned
- safety_info: Any safety considerations for this age group
- text_span: The exact text from which this was extracted

IMPORTANT: A single drug may have DIFFERENT age cutoffs for different indications. Extract each indication-age combination as a SEPARATE entry. Do NOT collapse them.

Return JSON:
{
  "extractions": [
    {
      "age_group": "string",
      "indication": "string",
      "recommendation": "approved" | "not_recommended" | "contraindicated" | "not_established",
      "dosing_info": "string or null",
      "safety_info": "string or null",
      "text_span": "string"
    }
  ]
}""",
        "entity_type": "pediatric_use",
        "target_ontology": ["SNOMEDCT_US", "NCIT"]
    },

    "geriatric_use": {
        "instruction": """Extract geriatric use information from this FDA drug label section.

Extract:
- recommendation: General recommendation for elderly patients
- age_threshold: Age cutoff if mentioned (e.g., "65 years and older")
- dosing_adjustment: Any dose adjustments for elderly
- monitoring: Any special monitoring required
- risks: Any increased risks in elderly population
- text_span: The exact text from which this was extracted

Return JSON:
{
  "extractions": [
    {
      "recommendation": "string",
      "age_threshold": "string or null",
      "dosing_adjustment": "string or null",
      "monitoring": "string or null",
      "risks": "string or null",
      "text_span": "string"
    }
  ]
}""",
        "entity_type": "geriatric_use",
        "target_ontology": ["SNOMEDCT_US", "NCIT"]
    }
}


def get_extraction_prompt(section: str, text: str) -> list:
    """
    Build the messages list for extraction.

    Args:
        section: The FDA label section name
        text: The section text content

    Returns:
        List of message dicts for the API call
    """
    if section not in SECTION_PROMPTS:
        raise ValueError(f"Unknown section: {section}. Valid sections: {list(SECTION_PROMPTS.keys())}")

    prompt_config = SECTION_PROMPTS[section]

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{prompt_config['instruction']}\n\n---\n\nFDA Label Section ({section}):\n{text}"}
    ]


def get_target_ontology(section: str) -> list:
    """Get the target ontology for a section."""
    if section not in SECTION_PROMPTS:
        return []
    return SECTION_PROMPTS[section].get("target_ontology", [])


def get_entity_type(section: str) -> str:
    """Get the entity type for a section."""
    if section not in SECTION_PROMPTS:
        return "unknown"
    return SECTION_PROMPTS[section].get("entity_type", "unknown")
