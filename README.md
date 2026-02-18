# Conformal Prediction for FDA Drug Label Extraction

A pipeline for extracting structured medical entities from FDA drug labels using LLMs, verifying them with FactScore, and calibrating confidence with split conformal prediction to provide distribution-free coverage guarantees.

## Overview

FDA drug labels contain critical safety information across multiple sections (indications, adverse reactions, drug interactions, etc.), but this information is unstructured text. This project:

1. **Extracts** structured entities from 8 FDA label sections using LLMs (GPT-4.1, Llama-4, DeepSeek, etc.) with token-level logprob confidence
2. **Verifies** extractions against source text using FactScore (LLM-as-judge, 0-3 scale)
3. **Calibrates** confidence scores with split conformal prediction to guarantee coverage at a user-specified error rate alpha

The conformal prediction wrapper is model-agnostic and works with any LLM that exposes token logprobs.

## Pipeline

```
FDA Drug Labels (JSON)
        |
        v
+-------------------+
|    Extraction     |  LLM extracts entities from 8 label sections
|   (extract.py)    |  with token-level logprob confidence (prob_min)
+--------+----------+
         |
         v
+-------------------+
|    FactScore      |  Second LLM verifies each entity against
|   Verification    |  the original label text (0=not verified, 3=fully verified)
+--------+----------+
         |
         v
+-------------------+
|    Conformal      |  Split conformal prediction on prob_min
|   Prediction      |  -> threshold guarantees >=(1-alpha) coverage
+-------------------+
```

## Quick Start

### 1. Install

```bash
pip install -r requirements.txt
cp config.yaml.example config.yaml
```

### 2. Set API keys

Create a `.env` file:

```
OPENAI_API_KEY=sk-...
TOGETHER_API_KEY=...       # optional, for Llama/Mistral
DEEPSEEK_API_KEY=...       # optional
UMLS_API_KEY=...           # optional, for ontology grounding
```

### 3. Run the full pipeline

```bash
# End-to-end: extract -> factscore -> conformal
python scripts/run_full_pipeline.py --num-drugs 100

# Or run each step individually:

# Step 1: Extract entities
python extract.py --provider openai --mode batch --num-drugs 100

# Step 2: Verify with FactScore
python scripts/factscore.py \
    --extraction-file checkpoints/*/extraction_results_*.json \
    --source asthma_indicated.json --mode batch

# Step 3: Conformal prediction
python scripts/conformal.py \
    --input checkpoints/*_with_factscore.json --alpha 0.1
```

### 4. Run tests

```bash
pytest tests/ -v
```

## Extraction

Supports multiple LLM providers and extraction modes:

```bash
# OpenAI batch API (fastest for large runs, 50% cost discount)
python extract.py --provider openai --mode batch --num-drugs 1000

# Together AI sync (Llama-4, Mistral)
python extract.py --provider together --mode sync --num-drugs 100

# Resume from checkpoint
python extract.py --provider openai --mode batch --resume

# List available providers and sections
python extract.py --list-providers
python extract.py --list-sections
```

**8 FDA label sections:** `indications_and_usage`, `adverse_reactions`, `drug_interactions`, `contraindications`, `warnings`, `pregnancy`, `pediatric_use`, `geriatric_use`

Each extracted entity includes token-level confidence scores (`prob_min`, `prob_avg`, `joint_prob`) derived from logprobs.

## Conformal Prediction

Provides a distribution-free coverage guarantee:

1. Compute nonconformity score: `s = 1 - prob_min`
2. Split entities into calibration (50%) and test (50%)
3. Find threshold at quantile `ceil((1-alpha)(n+1)) / n` on calibration scores
4. Accept entities where `s <= threshold`
5. **Guarantee:** at least `(1-alpha)` of correct entities are accepted (under exchangeability)

```bash
python scripts/conformal.py \
    --input checkpoints/extraction_results_with_factscore.json \
    --alpha 0.1 --score-key prob_min
```

## RadGraph Module

A parallel pipeline for radiology report entity/relation extraction evaluated against physician-annotated ground truth (PhysioNet RadGraph 1.0.0 dataset):

```bash
python -m radgraph.run_pipeline \
    --provider openai --model gpt-4.1-mini \
    --split dev --alpha 0.1
```

Unlike the FDA pipeline (which uses FactScore as a soft label), RadGraph evaluates against hard physician annotations, providing a complementary validation of the conformal calibration approach.

## Project Structure

```
├── extract.py                    # Main CLI entry point
├── config.yaml.example           # Configuration template
├── requirements.txt              # Dependencies
│
├── extraction/                   # Core extraction module
│   ├── providers/                # LLM provider abstractions (OpenAI, Together, DeepSeek)
│   ├── core/                     # Batch and sync extraction orchestration
│   ├── utils/                    # Checkpointing, token confidence, rate limiting
│   ├── prompts.py                # Section-specific extraction prompts
│   └── schemas.py                # Pydantic data models
│
├── grounding/                    # Ontology grounding (RxNorm, UMLS, SNOMED CT)
│
├── radgraph/                     # RadGraph radiology report pipeline
│   ├── run_pipeline.py           # CLI orchestrator
│   ├── extractor.py              # LLM extraction with entity/relation parsing
│   ├── evaluator.py              # Evaluation against physician ground truth
│   └── conformal.py              # Conformal prediction on match labels
│
├── scripts/
│   ├── run_full_pipeline.py      # Orchestrate extract -> factscore -> conformal
│   ├── factscore.py              # FactScore verification (batch/sync)
│   ├── conformal.py              # Conformal prediction with alpha sweep
│   └── analysis/                 # Plotting and analysis scripts
│
├── tests/                        # Unit tests
├── data/                         # Input datasets (not tracked)
└── checkpoints/                  # Run outputs (not tracked)
```

## Results

**1,000-drug run** (GPT-4.1, all 8 sections):

| Metric | Value |
|--------|-------|
| Drugs processed | 1,000 |
| Entities extracted | 128,906 |
| FactScore verified | 97.9% |
| Conformal precision (alpha=0.10) | 98.1% |
| Conformal coverage (alpha=0.10) | 90.7% |

## Adding a New Provider

```python
# extraction/providers/yourprovider_provider.py
from .base import BaseProvider, register_provider

@register_provider("yourprovider")
class YourProvider(BaseProvider):
    # Implement abstract methods
    ...

# Then use immediately:
# python extract.py --provider yourprovider --mode sync --num-drugs 10
```

## Environment Variables

```bash
OPENAI_API_KEY=sk-...              # OpenAI / Azure OpenAI
AZURE_OPENAI_API_KEY=...           # Azure OpenAI (if using Azure)
TOGETHER_API_KEY=...               # Together AI (Llama, Mistral)
DEEPSEEK_API_KEY=...               # DeepSeek
UMLS_API_KEY=...                   # UMLS ontology lookups
```

## License

MIT
