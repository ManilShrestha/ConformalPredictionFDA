# Archived Old Code

This directory contains the original extraction scripts that were replaced by the refactored modular system.

## Archived Files (Feb 2026)

### Old Extraction Scripts (Replaced by `extract.py`)
- `test_extraction.py` - Original OpenAI sync extraction (294 LOC)
- `test_extraction_together.py` - Together AI sync extraction (237 LOC)
- `test_extraction_with_grounding.py` - Complex batch+sync extraction (1,574 LOC)
- `extract_mistral_100drugs.py` - Together AI sync with checkpointing (385 LOC)
- `extract_together_batch.py` - Together AI batch extraction (296 LOC)
- `extract_asthma_drugs.py` - Data filtering utility (71 LOC)

**Total:** ~2,857 LOC replaced by ~2,900 LOC of modular code

### Old Analysis Scripts
- `compare_gpt_mistral.py` - Compare OpenAI vs Mistral results
- `estimate_recall.py` - Recall estimation analysis
- `recall_audit.py` - Audit recall metrics
- `factscore_verification.py` - FactScore verification

## Why Archived?

These scripts were replaced by a modular refactoring that provides:
- Single unified CLI (`extract.py`)
- Provider-agnostic architecture
- Eliminated 45% code duplication
- 54 unit tests
- Easy to extend (add providers in 10 minutes)

## Migration Path

**Old way:**
```bash
python test_extraction_with_grounding.py  # Hardcoded OpenAI batch
```

**New way:**
```bash
python extract.py --provider openai --mode batch --num-drugs 100
python extract.py --provider together --mode sync --num-drugs 50
```

## If You Need Old Code

These scripts are preserved for reference. Do not modify them - use the new modular system in:
- `extraction/` - Core modules
- `extract.py` - Unified CLI
- `tests/` - Unit tests

Last updated: Feb 12, 2026
