"""RadGraph radiology report entity-relation extraction pipeline.

Extracts entities (anatomy, observations) and relations (located_at, modify,
suggestive_of) from radiology reports using LLMs with token-level confidence
scores, then evaluates against physician annotations and runs conformal
prediction for calibrated uncertainty quantification.
"""
