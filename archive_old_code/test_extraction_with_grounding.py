"""
Robust extraction + grounding pipeline with:
- Checkpointing and resume capability
- Azure Provisioned API with adaptive rate limiting
- Parallel section extraction via asyncio
- Automatic fallback to OpenAI Batch API (50% cheaper)
"""

import argparse
import asyncio
import json
import logging
import math
import os
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, AzureOpenAI, RateLimitError

load_dotenv()

# -------------------------
# LOGGING SETUP
# -------------------------
def setup_logging(log_dir: str = "logs") -> logging.Logger:
    """
    Set up logging with both file and console handlers.
    Log filename format: extraction_{YYMMDD}_{unix_timestamp}.log
    """
    Path(log_dir).mkdir(exist_ok=True)

    # Generate log filename with date and unix timestamp
    now = datetime.now()
    date_str = now.strftime("%y%m%d")
    unix_ts = int(now.timestamp())
    log_filename = f"{log_dir}/extraction_{date_str}_{unix_ts}.log"

    # Create logger
    logger = logging.getLogger("extraction")
    logger.setLevel(logging.DEBUG)

    # Clear any existing handlers
    logger.handlers = []

    # File handler - detailed logging
    file_handler = logging.FileHandler(log_filename, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_format = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(file_format)

    # Console handler - info and above
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%H:%M:%S'
    )
    console_handler.setFormatter(console_format)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.info(f"Logging to: {log_filename}")
    return logger

# Initialize logger (will be set up in main)
logger = logging.getLogger("extraction")

# Import grounding components - use local lookup for speed
from grounding.local_lookup import LocalOntologyLookup

# -------------------------
# CONFIG
# -------------------------
CHECKPOINT_DIR = "checkpoints"
SECTIONS_TO_TEST = [
    "indications_and_usage",
    "adverse_reactions",
    "drug_interactions",
    "contraindications",
    "dosage_and_administration",
    "warnings_and_precautions",
]

# Provider configurations
PROVIDERS = {
    "azure_provisioned": {
        "type": "azure",
        "endpoint": "https://airandd-azure-ai-studio-2.cognitiveservices.azure.com/",
        "deployment": "gpt-5.1-provisioned",
        "api_version": "2024-12-01-preview",
        "initial_rpm": 60,
    },
    "openai": {
        "type": "openai",
        "model": "gpt-5.1",
        "initial_rpm": None,  # No rate limit
    },
    "openai_batch": {
        "type": "openai_batch",
        "model": "gpt-5.1",
    },
}

# Section to ontology mapping (try multiple in order)
SECTION_ONTOLOGY_MAP = {
    "indications_and_usage": ["SNOMEDCT_US", "ICD10CM", "MDR"],
    "adverse_reactions": ["MDR", "SNOMEDCT_US"],
    "drug_interactions": ["RxNorm"],
    "contraindications": ["SNOMEDCT_US", "MDR", "ICD10CM"],
    "dosage_and_administration": ["RxNorm", "SNOMEDCT_US"],
    "warnings_and_precautions": ["SNOMEDCT_US", "MDR", "ICD10CM"],
}

# -------------------------
# PROMPTS
# -------------------------
SECTION_PROMPTS = {
    "indications_and_usage": """Extract all medical conditions this drug treats, with rich context.

For each indication, extract:
- name: The core medical condition (ontology-mappable term like "asthma", "COPD", "bronchospasm")
- type: "indication"
- text_span: The FULL sentence or phrase from the source that mentions this indication (include surrounding context)
- severity: If mentioned (e.g., "moderate to severe", "acute", "chronic")
- population: If specific population mentioned (e.g., "adults", "pediatric patients ≥4 years")
- qualifier: Any qualifying information (e.g., "as maintenance therapy", "for acute relief", "prophylaxis of")

Return JSON:
{
  "entities": [
    {
      "name": "condition name",
      "type": "indication",
      "text_span": "full sentence or phrase with context",
      "severity": "severity if mentioned or null",
      "population": "target population if specified or null",
      "qualifier": "qualifying context or null"
    }
  ]
}""",

    "adverse_reactions": """Extract all adverse reactions/side effects with frequency and context.

For each adverse event, extract:
- name: The adverse event term (MedDRA-compatible term like "headache", "nausea", "dizziness")
- type: "adverse_event"
- text_span: The FULL sentence or phrase mentioning this adverse event
- frequency: If mentioned (e.g., "common", ">10%", "1-10%", "rare", "<1%")
- severity: If mentioned (e.g., "serious", "severe", "mild")
- body_system: The organ system if categorized (e.g., "cardiovascular", "gastrointestinal", "nervous system")

Return JSON:
{
  "entities": [
    {
      "name": "adverse event name",
      "type": "adverse_event",
      "text_span": "full sentence or phrase with context",
      "frequency": "frequency if mentioned or null",
      "severity": "severity if mentioned or null",
      "body_system": "organ system category or null"
    }
  ]
}""",

    "drug_interactions": """Extract all drug interactions with clinical significance.

For each interaction, extract:
- name: The interacting drug or drug class (RxNorm-compatible term)
- type: "drug_interaction"
- text_span: The FULL sentence or phrase describing this interaction
- effect: What happens when combined (e.g., "increased bleeding risk", "decreased efficacy", "QT prolongation")
- mechanism: How the interaction occurs if mentioned (e.g., "CYP3A4 inhibition", "additive effect")
- severity: Clinical significance (e.g., "contraindicated", "major", "moderate", "minor")
- recommendation: Clinical recommendation if given (e.g., "avoid combination", "monitor closely", "dose adjustment needed")

Return JSON:
{
  "entities": [
    {
      "name": "interacting drug/class",
      "type": "drug_interaction",
      "text_span": "full sentence or phrase with context",
      "effect": "clinical effect or null",
      "mechanism": "mechanism if mentioned or null",
      "severity": "interaction severity or null",
      "recommendation": "clinical recommendation or null"
    }
  ]
}""",

    "contraindications": """Extract all contraindications as atomic medical concepts with context.

For each contraindication, extract:
- name: The ATOMIC medical concept (SNOMED-CT compatible, e.g., "hypersensitivity", "pregnancy", "hepatic impairment")
  - Do NOT include qualifiers like "known", "history of" in the name
  - Extract SINGLE concepts, not compound phrases
- type: "contraindication"
- text_span: The FULL sentence or phrase from the source
- absolute: true if absolute contraindication, false if relative/caution
- reason: Why it's contraindicated if explained

Good name examples:
- "hypersensitivity" (not "known hypersensitivity to any component")
- "fungal infection" (not "systemic fungal infections requiring treatment")
- "pregnancy" (not "use during pregnancy")

Return JSON:
{
  "entities": [
    {
      "name": "atomic medical concept",
      "type": "contraindication",
      "text_span": "full sentence or phrase with context",
      "absolute": true or false,
      "reason": "reason for contraindication or null"
    }
  ]
}""",

    "dosage_and_administration": """Extract all dosing recommendations from this FDA drug label section.

For each dosing recommendation, extract:
- name: The drug form or administration route (e.g., "oral tablet", "inhalation", "injection", "topical")
- type: "dosing_recommendation"
- text_span: The FULL sentence or phrase describing this dosing information
- dose: The dose amount with units (e.g., "5 mg", "2.5 mg three times daily", "0.5 mg/kg")
- frequency: Dosing frequency (e.g., "three times daily", "every 6 hours", "once daily", "as needed")
- population: Target population if specified (e.g., "adults", "children 12-15 years", "elderly", "renal impairment")
- route: Route of administration (e.g., "oral", "subcutaneous", "intravenous", "inhalation")
- max_dose: Maximum dose if specified (e.g., "15 mg/24 hours", "do not exceed 4 doses/day")
- adjustment: Dose adjustment conditions if mentioned (e.g., "reduce to 2.5 mg if side effects occur", "titrate based on response")

Return JSON:
{
  "entities": [
    {
      "name": "drug form or route",
      "type": "dosing_recommendation",
      "text_span": "full sentence or phrase with dosing context",
      "dose": "dose amount with units or null",
      "frequency": "dosing frequency or null",
      "population": "target population or null",
      "route": "route of administration or null",
      "max_dose": "maximum dose or null",
      "adjustment": "dose adjustment conditions or null"
    }
  ]
}""",

    "warnings_and_precautions": """Extract all warnings and precautions from this FDA drug label section.

For each warning/precaution, extract:
- name: The core medical concept being warned about (SNOMED-CT compatible atomic term)
  - Extract ATOMIC concepts like "cardiovascular effects", "seizures", "hypokalemia", "QT prolongation"
  - Do NOT include lengthy descriptions or qualifiers in the name
- type: "warning" or "precaution"
- text_span: The FULL sentence or phrase describing this warning/precaution
- category: One of: "boxed_warning" | "warning" | "precaution" | "contraindication_related"
- severity: "serious" | "important" | "general" based on language used in the label
- condition: The medical condition or situation associated with the warning (e.g., "asthma", "cardiovascular disease", "diabetes")
- population: At-risk population if specified (e.g., "patients with diabetes", "elderly", "pregnant women")
- action: Recommended action (e.g., "discontinue drug", "monitor closely", "use with caution", "avoid in patients with...")

Good name examples:
- "cardiovascular effects" (not "may produce clinically significant cardiovascular effects")
- "hypokalemia" (not "beta-agonist medications may produce significant hypokalemia")
- "paradoxical bronchospasm" (not "inhaled medicines may cause paradoxical bronchospasm")

Return JSON:
{
  "entities": [
    {
      "name": "atomic medical concept",
      "type": "warning or precaution",
      "text_span": "full sentence or phrase with context",
      "category": "boxed_warning | warning | precaution | contraindication_related",
      "severity": "serious | important | general",
      "condition": "associated condition or null",
      "population": "at-risk population or null",
      "action": "recommended action or null"
    }
  ]
}"""
}

SYSTEM_PROMPT = """You are a medical information extraction system. Extract structured information from FDA drug labels.
Rules:
1. Only extract information explicitly stated in the text
2. Use exact wording from the source when possible
3. Return valid JSON"""


def get_section_text(drug: dict, section: str) -> str:
    """
    Get section text from drug data, handling special cases like warnings_and_precautions.

    For warnings_and_precautions, combines the separate 'warnings' and 'precautions' fields
    from FDA data since they are stored separately but logically belong together.
    """
    if section == "warnings_and_precautions":
        # Combine warnings and precautions fields
        warnings = drug.get("warnings", [])
        precautions = drug.get("precautions", [])

        warnings_text = " ".join(warnings) if isinstance(warnings, list) else str(warnings or "")
        precautions_text = " ".join(precautions) if isinstance(precautions, list) else str(precautions or "")

        combined_parts = []
        if warnings_text.strip():
            combined_parts.append(f"WARNINGS:\n{warnings_text}")
        if precautions_text.strip():
            combined_parts.append(f"PRECAUTIONS:\n{precautions_text}")

        return "\n\n".join(combined_parts)
    else:
        # Standard section retrieval
        section_text_list = drug.get(section, [])
        if not section_text_list:
            return ""
        return " ".join(section_text_list) if isinstance(section_text_list, list) else str(section_text_list)


# -------------------------
# CHECKPOINT MANAGER
# -------------------------
class CheckpointManager:
    """Manages checkpointing for resumable extraction runs."""

    def __init__(self, checkpoint_dir: str = CHECKPOINT_DIR):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.state_file = self.checkpoint_dir / "extraction_state.json"
        self.state = None
        self.run_id = None

    def load_state(self) -> dict | None:
        """Load existing checkpoint state or return None."""
        if self.state_file.exists():
            with open(self.state_file) as f:
                self.state = json.load(f)
                self.run_id = self.state.get("run_id")
                return self.state
        return None

    def init_new_run(self, total_drugs: int, config: dict):
        """Initialize a new run."""
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.state = {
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
        self.state["last_checkpoint"] = datetime.now().isoformat()
        with open(self.state_file, "w") as f:
            json.dump(self.state, f, indent=2)

    def mark_drug_complete(self, drug_id: str, drug_index: int):
        """Mark a drug as successfully processed."""
        if drug_id not in self.state["processed_drug_ids"]:
            self.state["processed_drug_ids"].append(drug_id)
        self.state["last_drug_index"] = drug_index
        self._save_state()

    def mark_drug_failed(self, drug_id: str):
        """Mark a drug as failed (for batch retry)."""
        if drug_id not in self.state["failed_drug_ids"]:
            self.state["failed_drug_ids"].append(drug_id)
        self._save_state()

    def set_batch_job_id(self, batch_id: str):
        """Store batch job ID for later retrieval."""
        self.state["batch_job_id"] = batch_id
        self._save_state()

    def get_resume_index(self) -> int:
        """Get index to resume from."""
        if self.state:
            return self.state.get("last_drug_index", -1) + 1
        return 0

    def get_results_file(self) -> Path:
        """Get path to results file for current run."""
        return self.checkpoint_dir / f"extraction_results_{self.run_id}.json"

    def append_results(self, results: list):
        """Append results to the results file."""
        results_file = self.get_results_file()

        # Load existing results
        existing = {"results": []}
        if results_file.exists():
            with open(results_file) as f:
                existing = json.load(f)

        # Append new results
        existing["results"].extend(results)
        existing["last_updated"] = datetime.now().isoformat()

        with open(results_file, "w") as f:
            json.dump(existing, f, indent=2, default=str)

    def clear(self):
        """Clear checkpoint state for fresh run. Does NOT delete previous results files."""
        if self.state_file.exists():
            self.state_file.unlink()
        # NOTE: We intentionally do NOT delete previous extraction_results_*.json files
        # Each run creates a new file with its own run_id timestamp
        self.state = None
        self.run_id = None


# -------------------------
# ADAPTIVE RATE LIMITER
# -------------------------
class AdaptiveRateLimiter:
    """Rate limiter with adaptive backoff for Azure Provisioned API."""

    def __init__(self, initial_rpm: int = 60):
        self.current_rpm = initial_rpm
        self.request_times = deque(maxlen=100)
        self.lock = asyncio.Lock()
        self.fallback_triggered = False

    async def acquire(self) -> bool:
        """
        Wait for rate limit slot.
        Returns True if ok to proceed, False if should fallback to batch.
        """
        if self.fallback_triggered:
            return False

        async with self.lock:
            now = time.time()
            window_start = now - 60

            # Count requests in last minute
            recent = [t for t in self.request_times if t > window_start]

            if len(recent) >= self.current_rpm:
                # Calculate wait time
                oldest_in_window = min(recent)
                wait_time = oldest_in_window - window_start + 0.5
                if wait_time > 0:
                    logger.debug(f"Rate limit: waiting {wait_time:.1f}s...")
                    await asyncio.sleep(wait_time)

            self.request_times.append(time.time())
            return True

    def on_rate_limit_error(self) -> int:
        """
        Called on 429 error.
        Returns wait time in seconds, or -1 to signal fallback to batch.
        """
        if self.current_rpm == 60:
            self.current_rpm = 40
            logger.warning("Rate limit hit. Waiting 60s, dropping to 40 req/min")
            return 60
        elif self.current_rpm == 40:
            self.current_rpm = 20
            logger.warning("Rate limit hit. Waiting 60s, dropping to 20 req/min (floor)")
            return 60
        else:  # Already at 20 req/min
            logger.warning("Rate limit hit at floor (20 req/min). Triggering Batch API fallback.")
            self.fallback_triggered = True
            return -1

    def on_success(self):
        """Reset on successful request (optional - keeps current rpm)."""
        pass


# -------------------------
# HELPERS: Token Probabilities
# -------------------------
def build_token_spans(token_logprobs):
    """Build character spans for each token."""
    full_text = ""
    token_spans = []

    for t in token_logprobs:
        start = len(full_text)
        full_text += t.token
        end = len(full_text)
        token_spans.append({
            "start": start,
            "end": end,
            "token": t.token,
            "logprob": t.logprob
        })

    return full_text, token_spans


def find_entity_logprobs(token_spans, full_text, entity_name):
    """Find logprobs for tokens that overlap with entity name."""
    start = full_text.find(entity_name)
    if start == -1:
        start = full_text.lower().find(entity_name.lower())
    if start == -1:
        return None

    end = start + len(entity_name)

    entity_logprobs = []
    for ts in token_spans:
        if ts["end"] > start and ts["start"] < end:
            entity_logprobs.append(ts["logprob"])

    return entity_logprobs


def compute_confidence(logprobs):
    """Compute confidence metrics from logprobs."""
    if not logprobs:
        return None

    logprob_sum = sum(logprobs)
    logprob_avg = logprob_sum / len(logprobs)
    prob_avg = math.exp(logprob_avg)
    prob_min = math.exp(min(logprobs))
    prob_joint = math.exp(logprob_sum)

    return {
        "token_count": len(logprobs),
        "logprob_sum": round(logprob_sum, 4),
        "logprob_avg": round(logprob_avg, 4),
        "prob_avg": round(prob_avg, 4),
        "prob_min": round(prob_min, 4),
        "prob_joint": round(prob_joint, 6),
    }


# -------------------------
# HELPERS: Grounding
# -------------------------
class SimpleGrounder:
    """Simple grounding using local SQLite databases with optional vector semantic search."""

    def __init__(self, use_semantic: bool = True, qdrant_path: str = "./cache/qdrant_data"):
        """
        Initialize the grounder.

        Args:
            use_semantic: Whether to use semantic vector search (requires indexed Qdrant)
            qdrant_path: Path to Qdrant data directory
        """
        self.lookup = LocalOntologyLookup()
        self.vector_store = None
        self.embedder = None
        self.use_semantic = use_semantic

        # Semantic search thresholds
        self.semantic_threshold = 0.70  # Minimum similarity to accept
        self.semantic_flag_threshold = 0.85  # Below this, flag for review

        if use_semantic:
            try:
                from grounding.vector_store import OntologyVectorStore
                from grounding.embedder import OpenAIEmbedder
                from pathlib import Path

                qdrant_data = Path(qdrant_path)
                if qdrant_data.exists() and any(qdrant_data.iterdir()):
                    self.vector_store = OntologyVectorStore(data_path=qdrant_path)
                    self.embedder = OpenAIEmbedder()
                    logger.info("Using semantic vector search for grounding (Qdrant)")
                else:
                    logger.warning(f"Qdrant data not found at {qdrant_path}, falling back to local lookup")
                    self.use_semantic = False
            except Exception as e:
                logger.warning(f"Failed to initialize semantic search: {e}, falling back to local lookup")
                self.use_semantic = False

        if not self.use_semantic:
            logger.info("Using local SQLite databases for grounding (fast mode)")

    def ground_entity(self, entity_name: str, ontologies: list) -> dict:
        """Try to ground an entity to one of multiple ontologies."""
        result = {
            "grounded": False,
            "grounded_name": None,
            "concept_id": None,
            "ontology": None,
            "match_type": "none",
            "confidence": 0.0,
            "flagged": False,
            "flag_reason": None,
            "alternatives": None
        }

        # Stage 1: Try exact/normalized match via local lookup first (fastest)
        local_result = self._local_lookup(entity_name, ontologies)
        if local_result["grounded"]:
            return local_result

        # Stage 2: Try semantic vector search if available
        if self.use_semantic and self.vector_store and self.embedder:
            semantic_result = self._semantic_lookup(entity_name, ontologies)
            if semantic_result["grounded"]:
                return semantic_result

        return result

    def _local_lookup(self, entity_name: str, ontologies: list) -> dict:
        """Try exact/normalized local lookup (original behavior)."""
        result = {
            "grounded": False,
            "grounded_name": None,
            "concept_id": None,
            "ontology": None,
            "match_type": "none",
            "confidence": 0.0,
            "flagged": False,
            "flag_reason": None,
            "alternatives": None
        }

        # Normalize: try original and simplified versions
        name_variants = [entity_name]
        seen = {entity_name.lower()}

        def add_variant(v):
            v = v.strip()
            if v and v.lower() not in seen:
                name_variants.append(v)
                seen.add(v.lower())

        simplified = entity_name.lower()

        # Remove common qualifiers
        for phrase in [
            "primary or secondary ", "associated with ", "in susceptible patients",
            "loss of ", "acute and subacute ", "acute ", "chronic ", "severe ",
            "mild ", "moderate ", "with possible ", " and hemorrhage", " of long bones",
            "thin fragile ", " compression fractures", "post-traumatic ",
        ]:
            simplified = simplified.replace(phrase, "")
        add_variant(simplified.strip())

        # Try singular forms
        if entity_name.endswith('s') and len(entity_name) > 4:
            add_variant(entity_name[:-1])

        # Common medical synonyms
        synonym_map = {
            "potassium loss": "hypokalemia",
            "sodium retention": "hypernatremia",
            "fluid retention": "edema",
            "abdominal distention": "abdominal distension",
            "vasodilations": "vasodilatation",
            "adrenocortical insufficiency": "adrenal insufficiency",
            "elevations in liver enzymes": "hepatic enzyme increased",
            "liver enzyme elevation": "hepatic enzyme increased",
        }
        lower_name = entity_name.lower()
        if lower_name in synonym_map:
            add_variant(synonym_map[lower_name])

        # Extract core noun
        words = simplified.split()
        if len(words) >= 2:
            add_variant(words[-1])
            add_variant(" ".join(words[-2:]))

        # Try each ontology
        for ontology in ontologies:
            for name in name_variants:
                if ontology == "RxNorm":
                    matches = self.lookup.search_rxnorm(name, max_results=1)
                    if matches:
                        is_exact = name == entity_name and matches[0].score == 1.0
                        result["grounded"] = True
                        result["grounded_name"] = matches[0].preferred_term
                        result["concept_id"] = matches[0].concept_id
                        result["ontology"] = ontology
                        result["match_type"] = "exact" if is_exact else "normalized"
                        result["confidence"] = 1.0 if is_exact else 0.95
                        return result

                elif ontology in ["SNOMEDCT_US", "MDR", "ICD10CM"]:
                    matches = self.lookup.search_umls(name, source_vocab=ontology, max_results=1)
                    if matches:
                        is_exact = name == entity_name and matches[0].score == 1.0
                        result["grounded"] = True
                        result["grounded_name"] = matches[0].preferred_term
                        result["concept_id"] = matches[0].concept_id
                        result["ontology"] = ontology
                        result["match_type"] = "exact" if is_exact else "normalized"
                        result["confidence"] = 1.0 if is_exact else 0.95
                        return result

        return result

    def _semantic_lookup(self, entity_name: str, ontologies: list) -> dict:
        """Try semantic vector search via Qdrant."""
        result = {
            "grounded": False,
            "grounded_name": None,
            "concept_id": None,
            "ontology": None,
            "match_type": "none",
            "confidence": 0.0,
            "flagged": False,
            "flag_reason": None,
            "alternatives": None
        }

        try:
            # Generate embedding for the entity
            query_embedding = self.embedder.embed_single(entity_name)

            # Search across specified ontologies
            matches = self.vector_store.search(
                query_embedding=query_embedding,
                ontologies=ontologies,
                top_k=5,
                min_similarity=self.semantic_threshold
            )

            if not matches:
                return result

            best = matches[0]

            # Determine flagging based on similarity threshold
            flagged = best.similarity < self.semantic_flag_threshold
            flag_reason = None
            if flagged:
                flag_reason = f"Similarity {best.similarity:.3f} < {self.semantic_flag_threshold} (needs review)"

            # Build alternatives
            alternatives = None
            if len(matches) > 1:
                alternatives = [
                    {
                        "concept_id": m.concept_id,
                        "preferred_term": m.preferred_term,
                        "ontology": m.ontology,
                        "similarity": m.similarity
                    }
                    for m in matches[1:4]
                ]

            result["grounded"] = True
            result["grounded_name"] = best.preferred_term
            result["concept_id"] = best.concept_id
            result["ontology"] = best.ontology
            result["match_type"] = "semantic"
            result["confidence"] = best.similarity
            result["flagged"] = flagged
            result["flag_reason"] = flag_reason
            result["alternatives"] = alternatives

            return result

        except Exception as e:
            logger.warning(f"Semantic lookup failed for '{entity_name}': {e}")
            return result

    def close(self):
        self.lookup.close()


# -------------------------
# ASYNC EXTRACTION
# -------------------------
async def extract_section_async(client, section_name: str, section_text: str,
                                  rate_limiter: AdaptiveRateLimiter | None,
                                  is_azure: bool = True) -> dict:
    """Extract entities from a section with logprobs (async)."""
    prompt = SECTION_PROMPTS.get(section_name)
    if not prompt:
        return {"section": section_name, "entities": [], "error": "No prompt"}

    # Rate limiting for Azure
    if rate_limiter:
        can_proceed = await rate_limiter.acquire()
        if not can_proceed:
            return {"section": section_name, "entities": [], "error": "fallback_triggered"}

    try:
        # Run sync API call in executor to not block
        loop = asyncio.get_event_loop()

        def make_request():
            if is_azure:
                return client.chat.completions.create(
                    model="gpt-5.1-provisioned",
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"{prompt}\n\n---\n\nFDA Label Section:\n{section_text}"}
                    ],
                    temperature=0,
                    logprobs=True,
                    top_logprobs=1,
                    response_format={"type": "json_object"}
                )
            else:
                return client.chat.completions.create(
                    model="gpt-5.1",
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"{prompt}\n\n---\n\nFDA Label Section:\n{section_text}"}
                    ],
                    temperature=0,
                    logprobs=True,
                    top_logprobs=1,
                    response_format={"type": "json_object"}
                )

        response = await loop.run_in_executor(None, make_request)

        if rate_limiter:
            rate_limiter.on_success()

        output_text = response.choices[0].message.content
        token_logprobs = response.choices[0].logprobs.content

        full_text, token_spans = build_token_spans(token_logprobs)

        try:
            parsed = json.loads(output_text)
            entities = parsed.get("entities", [])
        except json.JSONDecodeError:
            return {"section": section_name, "entities": [], "error": "JSON parse failed"}

        results = []
        for ent in entities:
            name = ent.get("name", "")
            ent_type = ent.get("type", "")
            text_span = ent.get("text_span", "")

            logprobs = find_entity_logprobs(token_spans, full_text, name)
            confidence = compute_confidence(logprobs)

            results.append({
                "name": name,
                "type": ent_type,
                "text_span": text_span,
                "confidence": confidence,
            })

        return {"section": section_name, "entities": results}

    except RateLimitError as e:
        if rate_limiter:
            wait_time = rate_limiter.on_rate_limit_error()
            if wait_time == -1:
                return {"section": section_name, "entities": [], "error": "fallback_triggered"}
            await asyncio.sleep(wait_time)
            # Retry once
            return await extract_section_async(client, section_name, section_text, rate_limiter, is_azure)
        raise

    except Exception as e:
        return {"section": section_name, "entities": [], "error": str(e)}


async def extract_drug_parallel(client, drug: dict, sections: list,
                                 rate_limiter: AdaptiveRateLimiter | None,
                                 is_azure: bool = True) -> list:
    """Extract all sections for a drug in parallel."""
    tasks = []

    for section in sections:
        section_text = get_section_text(drug, section)
        if not section_text.strip() or len(section_text) < 20:
            continue

        if len(section_text) > 4000:
            section_text = section_text[:4000] + "..."

        tasks.append(extract_section_async(client, section, section_text, rate_limiter, is_azure))

    if not tasks:
        return []

    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Filter out exceptions
    valid_results = []
    for r in results:
        if isinstance(r, Exception):
            logger.error(f"Extraction error: {r}")
        elif isinstance(r, dict):
            valid_results.append(r)

    return valid_results


# -------------------------
# OPENAI BATCH API
# -------------------------
def extract_drug_name_from_spl(spl_data: str) -> tuple[str, str]:
    """
    Extract drug name from spl_product_data_elements field.

    The spl_product_data_elements field typically contains:
    "BRAND_NAME active_ingredient ACTIVE_INGREDIENT ..."

    Examples:
    - "FLOVENT HFA fluticasone propionate FLUTICASONE PROPIONATE..."
    - "XANAX alprazolam ALPRAZOLAM..."
    - "LIPITOR atorvastatin calcium ATORVASTATIN CALCIUM..."

    Returns (brand_name, generic_name) tuple.
    """
    if not spl_data or not isinstance(spl_data, str):
        return "Unknown", ""

    # Clean up the string
    spl_data = spl_data.strip()
    if not spl_data:
        return "Unknown", ""

    # Split into words
    words = spl_data.split()
    if not words:
        return "Unknown", ""

    # Common inactive ingredient words to stop at
    inactive_keywords = {
        'lactose', 'magnesium', 'sodium', 'starch', 'cellulose', 'polyethylene',
        'glycol', 'titanium', 'dioxide', 'gelatin', 'croscarmellose', 'hypromellose',
        'microcrystalline', 'povidone', 'talc', 'silicon', 'hydroxypropyl',
        'monohydrate', 'stearate', 'lauryl', 'sulfate', 'corn', 'potato',
        'cellulose,', 'anhydrous', 'colloidal'  # Handle trailing punctuation
    }

    # Strategy: Find where the pattern changes from MIXED/Title case to lowercase
    # Brand names are typically ALL CAPS or Title Case
    # Active ingredients often appear in lowercase after brand name

    brand_words = []
    generic_words = []
    found_lowercase = False
    seen_brand_words = set()  # Track unique brand words to avoid duplicates

    for i, word in enumerate(words):
        word_lower = word.lower().rstrip(',')  # Remove trailing punctuation

        # Stop if we hit inactive ingredient keywords
        if word_lower in inactive_keywords:
            break

        # Skip very short words that might be articles/prepositions
        if len(word) <= 2 and word_lower in ['of', 'in', 'to', 'for', 'and', 'or']:
            if brand_words and not found_lowercase:
                brand_words.append(word)
            continue

        # Check if word is lowercase (likely start of active ingredient)
        if word.islower() and len(word) > 2:
            found_lowercase = True
            generic_words.append(word)
        elif found_lowercase:
            # After finding lowercase, subsequent ALL CAPS is likely active ingredient repeated
            if word.isupper():
                break  # Stop, we have what we need
            generic_words.append(word)
        else:
            # Still in brand name section
            # Skip duplicate words (handles "Prednisone Prednisone Prednisone" patterns)
            if word_lower in seen_brand_words:
                continue
            seen_brand_words.add(word_lower)

            # Limit brand name to first 3 unique words max
            if len(brand_words) < 3:
                brand_words.append(word)
            else:
                break

    brand_name = " ".join(brand_words) if brand_words else "Unknown"
    generic_name = " ".join(generic_words) if generic_words else ""

    # Clean up: Remove trailing numbers or dosage info from brand name
    # e.g., "FLOVENT HFA 44" -> "FLOVENT HFA"
    if brand_name != "Unknown":
        # Remove trailing numbers/dosage and punctuation
        cleaned_brand = []
        for word in brand_name.split():
            word_clean = word.rstrip(',')
            # Stop if we hit a number (likely dosage)
            if word_clean.replace('.', '').replace(',', '').isdigit():
                break
            # Stop if word contains mg, mcg, ml, etc.
            if any(unit in word_clean.lower() for unit in ['mg', 'mcg', 'ml', 'mg/', '%']):
                break
            cleaned_brand.append(word_clean)
        brand_name = " ".join(cleaned_brand) if cleaned_brand else "Unknown"

    # For generic drugs where brand = generic (e.g., "METFORMIN HYDROCHLORIDE metformin...")
    # The "brand" is actually the generic name in uppercase
    # Keep as-is since it's still a valid identifier

    return brand_name, generic_name


def create_batch_tasks(drugs: list, sections: list) -> tuple[str, dict]:
    """
    Create JSONL batch file for drugs.
    Returns (batch_file_path, drug_metadata) where drug_metadata maps drug_id to drug info.
    """
    tasks = []
    drug_metadata = {}  # Store drug_id -> drug_name mapping
    checkpoint_dir = Path(CHECKPOINT_DIR)
    checkpoint_dir.mkdir(exist_ok=True)

    for drug in drugs:
        openfda = drug.get("openfda", {})
        drug_id = drug.get("id", openfda.get("application_number", ["unknown"])[0] if openfda.get("application_number") else "unknown")

        # Try openfda first for drug name
        drug_name = (openfda.get("brand_name", []) or [])[0] if openfda.get("brand_name") else None
        generic_name = (openfda.get("generic_name", []) or [])[0] if openfda.get("generic_name") else None

        # Fallback to spl_product_data_elements if openfda is empty
        if not drug_name or drug_name == "Unknown":
            spl_data = drug.get("spl_product_data_elements", "")
            if isinstance(spl_data, list):
                spl_data = " ".join(spl_data)
            extracted_brand, extracted_generic = extract_drug_name_from_spl(spl_data)
            drug_name = extracted_brand
            if not generic_name:
                generic_name = extracted_generic

        # Final fallback
        if not drug_name:
            drug_name = "Unknown"
        if not generic_name:
            generic_name = ""

        # Store metadata for later retrieval
        drug_metadata[drug_id] = {
            "drug_name": drug_name,
            "generic_name": generic_name,
        }

        for section in sections:
            section_text = get_section_text(drug, section)
            if not section_text.strip() or len(section_text) < 20:
                continue

            if len(section_text) > 4000:
                section_text = section_text[:4000] + "..."

            prompt = SECTION_PROMPTS.get(section)
            if not prompt:
                continue

            task = {
                "custom_id": f"{drug_id}||{section}",  # Use || as delimiter (safer than -)
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "gpt-5.1",
                    "temperature": 0,
                    "logprobs": True,
                    "top_logprobs": 1,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"{prompt}\n\n---\n\nFDA Label Section:\n{section_text}"}
                    ]
                }
            }
            tasks.append(task)

    batch_file = checkpoint_dir / "batch_tasks.jsonl"
    with open(batch_file, "w") as f:
        for task in tasks:
            f.write(json.dumps(task) + "\n")

    # Save drug metadata for merge step
    metadata_file = checkpoint_dir / "drug_metadata.json"
    with open(metadata_file, "w") as f:
        json.dump(drug_metadata, f, indent=2)

    logger.info(f"Created batch file with {len(tasks)} tasks: {batch_file}")
    logger.info(f"Saved drug metadata for {len(drug_metadata)} drugs: {metadata_file}")
    return str(batch_file), drug_metadata


def submit_batch_job(client, batch_file: str) -> str:
    """Submit batch job and return batch_id."""
    # Upload file
    with open(batch_file, "rb") as f:
        file_obj = client.files.create(file=f, purpose="batch")

    logger.debug(f"Uploaded batch file: {file_obj.id}")

    # Create batch
    batch = client.batches.create(
        input_file_id=file_obj.id,
        endpoint="/v1/chat/completions",
        completion_window="24h"
    )

    logger.info(f"Submitted batch job: {batch.id}")
    return batch.id


def check_batch_status(client, batch_id: str) -> dict:
    """Check batch status and download results if complete."""
    batch = client.batches.retrieve(batch_id)

    logger.info(f"Batch {batch_id} status: {batch.status}")
    logger.info(f"  Completed: {batch.request_counts.completed}/{batch.request_counts.total}")

    if batch.status == "completed":
        # Download results
        result_content = client.files.content(batch.output_file_id)
        return {
            "status": "completed",
            "results": parse_batch_results(result_content.text)
        }
    elif batch.status == "failed":
        return {"status": "failed", "error": batch.errors}
    else:
        return {"status": batch.status, "progress": f"{batch.request_counts.completed}/{batch.request_counts.total}"}


def parse_batch_results(results_text: str) -> list:
    """Parse JSONL batch results."""
    results = []
    for line in results_text.strip().split("\n"):
        if not line:
            continue
        try:
            result = json.loads(line)
            custom_id = result.get("custom_id", "")
            response = result.get("response", {})

            if response.get("status_code") == 200:
                body = response.get("body", {})
                choices = body.get("choices", [])
                if choices:
                    content = choices[0].get("message", {}).get("content", "{}")
                    logprobs_data = choices[0].get("logprobs", {})

                    try:
                        parsed = json.loads(content)
                        entities = parsed.get("entities", [])

                        # Extract token logprobs if available
                        token_logprobs = logprobs_data.get("content", [])

                        results.append({
                            "custom_id": custom_id,
                            "entities": entities,
                            "token_logprobs": token_logprobs
                        })
                    except json.JSONDecodeError:
                        results.append({"custom_id": custom_id, "entities": [], "error": "JSON parse failed"})
            else:
                results.append({"custom_id": custom_id, "entities": [], "error": f"Status {response.get('status_code')}"})
        except Exception as e:
            logger.error(f"Error parsing batch result: {e}")

    return results


# -------------------------
# MAIN
# -------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="FDA Drug Label Extraction Pipeline")
    parser.add_argument("--num-drugs", type=int, default=50, help="Number of drugs to process")
    parser.add_argument("--fresh", action="store_true", help="Start fresh run (clear checkpoint)")
    parser.add_argument("--provider", choices=["azure_provisioned", "openai", "openai_batch"],
                        default="openai_batch", help="LLM provider to use (default: openai_batch - 50%% cheaper)")
    parser.add_argument("--check-batch", action="store_true", help="Check status of pending batch job")
    parser.add_argument("--merge-batch", action="store_true", help="Merge completed batch results and ground entities")
    return parser.parse_args()


def build_token_spans_from_batch(token_logprobs: list) -> tuple[str, list]:
    """
    Build character spans for each token from batch API response format.
    Batch API returns list of dicts with 'token' and 'logprob' keys.
    """
    full_text = ""
    token_spans = []

    for t in token_logprobs:
        token_str = t.get("token", "")
        start = len(full_text)
        full_text += token_str
        end = len(full_text)
        token_spans.append({
            "start": start,
            "end": end,
            "token": token_str,
            "logprob": t.get("logprob", 0)
        })

    return full_text, token_spans


def find_entity_token_probs(token_spans: list, full_text: str, entity_name: str) -> dict | None:
    """
    Find token probabilities for tokens that overlap with entity name.
    Returns dict with token_probs (list), joint_prob (product), and other metrics.
    """
    # Try exact match first
    start = full_text.find(entity_name)
    if start == -1:
        # Try case-insensitive
        start = full_text.lower().find(entity_name.lower())
    if start == -1:
        # Try finding the entity name with quotes (JSON format: "name": "entity_name")
        quoted_name = f'"{entity_name}"'
        start = full_text.find(quoted_name)
        if start != -1:
            start += 1  # Skip opening quote
    if start == -1:
        return None

    end = start + len(entity_name)

    # Collect logprobs for overlapping tokens
    entity_logprobs = []
    entity_tokens = []
    for ts in token_spans:
        if ts["end"] > start and ts["start"] < end:
            entity_logprobs.append(ts["logprob"])
            entity_tokens.append(ts["token"])

    if not entity_logprobs:
        return None

    # Convert logprobs to probs
    token_probs = [math.exp(lp) for lp in entity_logprobs]

    # Compute metrics
    logprob_sum = sum(entity_logprobs)
    logprob_avg = logprob_sum / len(entity_logprobs)

    return {
        "token_count": len(entity_logprobs),
        "tokens": entity_tokens,  # The actual tokens
        "token_logprobs": [round(lp, 6) for lp in entity_logprobs],  # Individual logprobs
        "token_probs": [round(p, 6) for p in token_probs],  # Individual probs (exp of logprobs)
        "joint_prob": round(math.exp(logprob_sum), 10),  # Product of probs = exp(sum of logprobs)
        "prob_avg": round(math.exp(logprob_avg), 6),  # Geometric mean
        "prob_min": round(min(token_probs), 6),
        "logprob_sum": round(logprob_sum, 6),
        "logprob_avg": round(logprob_avg, 6),
    }


def merge_batch_results(checkpoint: CheckpointManager, openai_client, grounder) -> bool:
    """
    Check if there's a completed batch job and merge results into checkpoint.

    Memory-efficient approach:
    1. Download raw batch results to a temp JSONL file immediately
    2. Stream-process line by line (don't load all into memory)
    3. Write grounded results incrementally to avoid memory buildup

    Returns True if batch was merged, False otherwise.
    """
    state = checkpoint.state
    if not state or not state.get("batch_job_id"):
        return False

    batch_id = state["batch_job_id"]
    logger.info(f"Checking batch job: {batch_id}")

    try:
        batch = openai_client.batches.retrieve(batch_id)

        if batch.status != "completed":
            logger.info(f"  Batch status: {batch.status} ({batch.request_counts.completed}/{batch.request_counts.total})")
            return False

        logger.info(f"  Batch completed! Merging {batch.request_counts.total} results...")

        # Load drug metadata if available
        metadata_file = Path(CHECKPOINT_DIR) / "drug_metadata.json"
        drug_metadata = {}
        if metadata_file.exists():
            with open(metadata_file) as f:
                drug_metadata = json.load(f)
            logger.info(f"  Loaded drug metadata for {len(drug_metadata)} drugs")

        # Step 1: Download raw batch results to temp file immediately
        raw_results_file = Path(CHECKPOINT_DIR) / f"raw_batch_results_{batch_id}.jsonl"
        logger.info(f"  Downloading raw results to: {raw_results_file}")

        result_content = openai_client.files.content(batch.output_file_id)
        with open(raw_results_file, "w") as f:
            f.write(result_content.text)

        logger.info(f"  Raw results saved ({raw_results_file.stat().st_size / 1024:.1f} KB)")

        # Step 2: Stream-process from temp file, write results incrementally
        results_file = checkpoint.get_results_file()
        processed_drug_ids = set()
        entities_with_confidence = 0
        entities_without_confidence = 0
        total_entities = 0

        # Load existing results if any
        existing_results = []
        if results_file.exists():
            with open(results_file) as f:
                existing_data = json.load(f)
                existing_results = existing_data.get("results", [])

        # Process line by line from raw results file
        logger.info(f"  Processing and grounding entities...")

        with open(raw_results_file, "r") as f_in:
            for line_num, line in enumerate(f_in, 1):
                if not line.strip():
                    continue

                try:
                    # Parse single batch result line
                    result = json.loads(line)
                    custom_id = result.get("custom_id", "")
                    response = result.get("response", {})

                    if response.get("status_code") != 200:
                        logger.warning(f"  Line {line_num}: Status {response.get('status_code')} for {custom_id}")
                        continue

                    # Extract entities and logprobs from response
                    body = response.get("body", {})
                    choices = body.get("choices", [])
                    if not choices:
                        continue

                    content = choices[0].get("message", {}).get("content", "{}")
                    logprobs_data = choices[0].get("logprobs", {})
                    token_logprobs = logprobs_data.get("content", [])

                    try:
                        parsed = json.loads(content)
                        entities = parsed.get("entities", [])
                    except json.JSONDecodeError:
                        logger.warning(f"  Line {line_num}: JSON parse failed for {custom_id}")
                        continue

                    # Parse custom_id: "{drug_id}||{section}" (new format) or "{drug_id}-{section}" (old format)
                    if "||" in custom_id:
                        parts = custom_id.split("||", 1)
                    else:
                        parts = custom_id.rsplit("-", 1)

                    if len(parts) != 2:
                        logger.warning(f"  Skipping malformed custom_id: {custom_id}")
                        continue
                    drug_id, section = parts

                    processed_drug_ids.add(drug_id)

                    # Get drug name from metadata
                    drug_info = drug_metadata.get(drug_id, {})
                    drug_name = drug_info.get("drug_name", "Unknown")
                    generic_name = drug_info.get("generic_name", "")

                    # Build token spans for per-entity confidence computation
                    full_text, token_spans = build_token_spans_from_batch(token_logprobs)

                    # Ground entities and compute per-entity confidence
                    target_ontologies = SECTION_ONTOLOGY_MAP.get(section, ["SNOMEDCT_US"])
                    section_entities = []

                    for ent in entities:
                        entity_name = ent.get("name", "")

                        # Compute per-entity token probabilities
                        confidence = find_entity_token_probs(token_spans, full_text, entity_name)
                        if confidence:
                            ent["confidence"] = confidence
                            entities_with_confidence += 1
                        else:
                            ent["confidence"] = None
                            entities_without_confidence += 1

                        # Ground entity
                        grounding = grounder.ground_entity(entity_name, target_ontologies)
                        ent["grounded"] = grounding["grounded"]
                        ent["grounded_name"] = grounding["grounded_name"]
                        ent["concept_id"] = grounding["concept_id"]
                        ent["ontology"] = grounding["ontology"]
                        ent["match_type"] = grounding["match_type"]
                        ent["grounding_confidence"] = grounding.get("confidence", 0.0)
                        ent["flagged"] = grounding.get("flagged", False)
                        ent["flag_reason"] = grounding.get("flag_reason")
                        ent["alternatives"] = grounding.get("alternatives")

                        # Add metadata
                        ent["drug_id"] = drug_id
                        ent["drug_name"] = drug_name
                        ent["generic_name"] = generic_name
                        ent["section"] = section
                        ent["source"] = "batch"

                        section_entities.append(ent)

                    # Append to existing results and write incrementally
                    existing_results.extend(section_entities)
                    total_entities += len(section_entities)

                    # Display progress
                    grounded_count = sum(1 for e in section_entities if e.get("grounded"))
                    logger.debug(f"  {drug_name} ({section}): {len(section_entities)} entities, {grounded_count} grounded")

                    # Write checkpoint every 50 lines to avoid data loss
                    if line_num % 50 == 0:
                        with open(results_file, "w") as f_out:
                            json.dump({
                                "results": existing_results,
                                "last_updated": datetime.now().isoformat()
                            }, f_out, indent=2, default=str)
                        logger.info(f"  Checkpoint: processed {line_num} responses, {total_entities} entities")

                except Exception as e:
                    logger.error(f"  Error processing line {line_num}: {e}")
                    continue

        # Final write of all results
        with open(results_file, "w") as f_out:
            json.dump({
                "results": existing_results,
                "last_updated": datetime.now().isoformat()
            }, f_out, indent=2, default=str)

        # Mark drugs as processed
        for drug_id in processed_drug_ids:
            if drug_id not in checkpoint.state["processed_drug_ids"]:
                checkpoint.state["processed_drug_ids"].append(drug_id)

        # Update last_drug_index based on processed count
        checkpoint.state["last_drug_index"] = len(checkpoint.state["processed_drug_ids"]) - 1

        # Clear batch job ID
        checkpoint.state["batch_job_id"] = None
        checkpoint._save_state()

        logger.info(f"Merged {total_entities} entities from {len(processed_drug_ids)} drugs")
        logger.info(f"  Per-entity confidence: {entities_with_confidence} found, {entities_without_confidence} not found")
        logger.info(f"  Raw results preserved at: {raw_results_file}")
        return True

    except Exception as e:
        logger.error(f"Error merging batch: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False


def init_clients():
    """Initialize both Azure and OpenAI clients."""
    azure_client = None
    openai_client = None

    # Azure Provisioned
    azure_key = os.environ.get("AZURE_OPENAI_API_KEY")
    if azure_key:
        azure_client = AzureOpenAI(
            api_key=azure_key,
            api_version="2024-12-01-preview",
            azure_endpoint="https://airandd-azure-ai-studio-2.cognitiveservices.azure.com/"
        )

    # OpenAI (for batch fallback)
    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        openai_client = OpenAI(api_key=openai_key)

    return azure_client, openai_client


async def main_async():
    global logger
    args = parse_args()

    # Setup logging
    logger = setup_logging()
    logger.info(f"Starting extraction pipeline: provider={args.provider}, num_drugs={args.num_drugs}")

    # Initialize checkpoint manager
    checkpoint = CheckpointManager()

    # Check for pending batch job
    if args.check_batch:
        state = checkpoint.load_state()
        if state and state.get("batch_job_id"):
            _, openai_client = init_clients()
            if openai_client:
                result = check_batch_status(openai_client, state["batch_job_id"])
                logger.info(json.dumps(result, indent=2, default=str))
            else:
                logger.error("No OpenAI client available")
        else:
            logger.warning("No pending batch job found")
        return

    # Merge batch results
    if args.merge_batch:
        state = checkpoint.load_state()
        if state and state.get("batch_job_id"):
            _, openai_client = init_clients()
            grounder = SimpleGrounder()
            if openai_client:
                merged = merge_batch_results(checkpoint, openai_client, grounder)
                if merged:
                    logger.info("Batch results merged successfully!")
                else:
                    logger.warning("Could not merge batch results (not completed or error)")
            grounder.close()
        else:
            logger.warning("No pending batch job to merge")
        return

    # Fresh run?
    if args.fresh:
        logger.info("Starting fresh run (clearing checkpoint)...")
        checkpoint.clear()

    # Load data
    with open("asthma_indicated.json", "r") as f:
        data = json.load(f)

    drugs = data["results"][:args.num_drugs]

    # Initialize clients
    azure_client, openai_client = init_clients()

    # Determine start index
    state = checkpoint.load_state()
    if state:
        # Auto-merge batch results if there's a completed batch
        if state.get("batch_job_id") and openai_client:
            grounder_for_merge = SimpleGrounder()
            merged = merge_batch_results(checkpoint, openai_client, grounder_for_merge)
            grounder_for_merge.close()
            if merged:
                # Reload state after merge
                state = checkpoint.load_state()

        start_index = checkpoint.get_resume_index()
        logger.info(f"Resuming from drug {start_index + 1}/{len(drugs)}")
        logger.info(f"  Previously processed: {len(state['processed_drug_ids'])} drugs")
    else:
        start_index = 0
        checkpoint.init_new_run(
            total_drugs=len(drugs),
            config={
                "provider": args.provider,
                "sections": SECTIONS_TO_TEST,
                "num_drugs": args.num_drugs,
            }
        )

    # Initialize grounder
    grounder = SimpleGrounder()

    # Choose provider
    use_batch_only = args.provider == "openai_batch"
    use_azure = args.provider == "azure_provisioned" and azure_client is not None

    if use_batch_only:
        # Direct batch mode - create batch for all remaining drugs
        remaining_drugs = drugs[start_index:]
        if not remaining_drugs:
            logger.info("No remaining drugs to process")
            grounder.close()
            return

        if not openai_client:
            logger.error("No OpenAI client available for batch submission")
            grounder.close()
            return

        batch_file, drug_metadata = create_batch_tasks(remaining_drugs, SECTIONS_TO_TEST)
        batch_id = submit_batch_job(openai_client, batch_file)
        checkpoint.set_batch_job_id(batch_id)
        logger.info(f"Batch job submitted: {batch_id}")
        logger.info(f"Tasks: {len(remaining_drugs)} drugs × {len(SECTIONS_TO_TEST)} sections (metadata saved for {len(drug_metadata)} drugs)")
        logger.info("Polling for completion (checking every 60 seconds)...")

        # Poll for completion
        while True:
            time.sleep(60)
            try:
                batch = openai_client.batches.retrieve(batch_id)
                completed = batch.request_counts.completed
                total = batch.request_counts.total
                failed = batch.request_counts.failed

                logger.info(f"Status: {batch.status} ({completed}/{total} completed, {failed} failed)")

                if batch.status == "completed":
                    logger.info("Batch completed! Merging results...")
                    merged = merge_batch_results(checkpoint, openai_client, grounder)
                    if merged:
                        logger.info("All results merged and grounded!")
                        # Print summary
                        state = checkpoint.load_state()
                        results_file = f"checkpoints/extraction_results_{state['run_id']}.json"
                        if os.path.exists(results_file):
                            with open(results_file, "r") as f:
                                data = json.load(f)
                            results_list = data.get("results", [])
                            logger.info(f"Summary: {len(results_list)} entities extracted")
                            if results_list:
                                grounded = sum(1 for r in results_list if r.get("grounded"))
                                logger.info(f"  Grounded: {grounded} ({100*grounded/len(results_list):.1f}%)")
                    break

                elif batch.status == "failed":
                    logger.error("Batch failed!")
                    if batch.errors:
                        logger.error(f"  Errors: {batch.errors}")
                    break

                elif batch.status in ["expired", "cancelled"]:
                    logger.warning(f"Batch {batch.status}!")
                    break

            except Exception as e:
                logger.error(f"Error checking status: {e}")
                # Continue polling

        grounder.close()
        return

    # Rate limiter for Azure
    rate_limiter = AdaptiveRateLimiter(initial_rpm=60) if use_azure else None

    logger.info(f"Processing {len(drugs)} drugs with {'Azure Provisioned' if use_azure else 'OpenAI'}...")
    logger.info(f"Grounding: Local SQLite (RxNorm + UMLS)")

    failed_drugs = []

    for i in range(start_index, len(drugs)):
        drug = drugs[i]
        openfda = drug.get("openfda", {})
        drug_name = (openfda.get("brand_name", ["Unknown"]) or ["Unknown"])[0]
        drug_id = drug.get("id", openfda.get("application_number", ["unknown"])[0] if openfda.get("application_number") else f"idx_{i}")

        logger.info(f"[{i+1}/{len(drugs)}] {drug_name}")

        # Check if fallback triggered
        if rate_limiter and rate_limiter.fallback_triggered:
            logger.warning("Fallback triggered - adding to batch queue")
            failed_drugs.append(drug)
            checkpoint.mark_drug_failed(drug_id)
            continue

        # Extract all sections in parallel
        client = azure_client if use_azure else openai_client
        is_azure = use_azure

        try:
            section_results = await extract_drug_parallel(client, drug, SECTIONS_TO_TEST, rate_limiter, is_azure)

            # Check for fallback trigger in results
            fallback_needed = any(r.get("error") == "fallback_triggered" for r in section_results)
            if fallback_needed:
                logger.warning("Fallback triggered during extraction - adding to batch queue")
                failed_drugs.append(drug)
                checkpoint.mark_drug_failed(drug_id)
                continue

            # Ground entities and display results
            all_results = []
            for section_result in section_results:
                section = section_result.get("section")
                entities = section_result.get("entities", [])

                if section_result.get("error"):
                    logger.error(f"  {section}: ERROR - {section_result['error']}")
                    continue

                # Ground each entity
                target_ontologies = SECTION_ONTOLOGY_MAP.get(section, ["SNOMEDCT_US"])
                for ent in entities:
                    grounding = grounder.ground_entity(ent["name"], target_ontologies)
                    ent["grounded"] = grounding["grounded"]
                    ent["grounded_name"] = grounding["grounded_name"]
                    ent["concept_id"] = grounding["concept_id"]
                    ent["ontology"] = grounding["ontology"]
                    ent["match_type"] = grounding["match_type"]
                    ent["grounding_confidence"] = grounding.get("confidence", 0.0)
                    ent["flagged"] = grounding.get("flagged", False)
                    ent["flag_reason"] = grounding.get("flag_reason")
                    ent["alternatives"] = grounding.get("alternatives")
                    ent["drug_name"] = drug_name
                    ent["section"] = section

                # Display
                grounded_count = sum(1 for e in entities if e["grounded"])
                flagged_count = sum(1 for e in entities if e.get("flagged"))
                logger.info(f"  {section}: {len(entities)} entities, {grounded_count} grounded, {flagged_count} flagged")

                for ent in entities[:3]:
                    conf = ent.get("confidence", {})
                    prob = conf.get("prob_avg", "N/A") if conf else "N/A"
                    flag_marker = "⚠" if ent.get("flagged") else ""
                    grounded_str = f"✓ {ent['grounded_name'][:25]}{flag_marker}" if ent["grounded"] else "✗"
                    logger.debug(f"    - {ent['name'][:30]:<30} prob={prob:<6} {grounded_str}")

                if len(entities) > 3:
                    logger.debug(f"    ... and {len(entities) - 3} more")

                all_results.extend(entities)

            # Checkpoint
            checkpoint.append_results(all_results)
            checkpoint.mark_drug_complete(drug_id, i)

        except Exception as e:
            logger.error(f"ERROR processing drug: {e}")
            failed_drugs.append(drug)
            checkpoint.mark_drug_failed(drug_id)

    grounder.close()

    # Handle failed drugs via batch API
    if failed_drugs and openai_client:
        logger.info(f"Submitting {len(failed_drugs)} failed drugs to OpenAI Batch API...")
        batch_file, _ = create_batch_tasks(failed_drugs, SECTIONS_TO_TEST)
        batch_id = submit_batch_job(openai_client, batch_file)
        checkpoint.set_batch_job_id(batch_id)
        logger.info(f"Batch job submitted: {batch_id}")
        logger.info("Run with --check-batch to check status")

    # Summary
    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)

    results_file = checkpoint.get_results_file()
    if results_file.exists():
        with open(results_file) as f:
            all_data = json.load(f)

        results = all_data.get("results", [])

        # Group by section
        by_section = {}
        for r in results:
            section = r.get("section", "unknown")
            if section not in by_section:
                by_section[section] = []
            by_section[section].append(r)

        for section, entities in by_section.items():
            probs = [e["confidence"]["prob_avg"] for e in entities if e.get("confidence")]
            grounded = [e for e in entities if e.get("grounded")]

            if probs:
                avg_prob = sum(probs) / len(probs)
                logger.info(f"{section}: {len(entities)} entities, {len(grounded)} grounded ({100*len(grounded)/len(entities):.1f}%), avg_prob={avg_prob:.4f}")

    logger.info(f"Results saved to: {results_file}")

    if checkpoint.state.get("batch_job_id"):
        logger.info(f"Pending batch job: {checkpoint.state['batch_job_id']}")


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
