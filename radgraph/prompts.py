"""RadGraph-specific prompts for entity-relation extraction from radiology reports.

Defines prompts covering all 4 entity labels (ANAT-DP, OBS-DP, OBS-DA, OBS-U)
and 3 relation types (located_at, modify, suggestive_of).

Uses 5-shot examples from the RadGraph train set for in-context learning.
Each entity includes a short "reason" field and its own "relations" list
to bind relations directly to the source entity, avoiding ambiguity with
duplicate tokens.
"""

RADGRAPH_SYSTEM_PROMPT = """You are a radiology report information extraction system. Your task is to extract all clinically meaningful entities and their relations from chest X-ray radiology reports following the RadGraph annotation schema.

## Entity Labels

- **ANAT-DP** (Anatomy - Definitely Present): Anatomical structures and their structural descriptors.
  Examples: lungs, heart, mediastinum, pleural, spine, carina, trachea, diaphragm, cardiac, hilar, silhouette, contours, size, volumes

- **OBS-DP** (Observation - Definitely Present): Clinical observations that are definitely present or true.
  Examples: enlarged, opacity, effusion (when present), clear, normal, stable, tube, line, prominence

- **OBS-DA** (Observation - Definitely Absent): Clinical observations that are explicitly negated or absent.
  Examples: consolidation (in "no consolidation"), effusion (in "without effusion"), pneumothorax (in "no pneumothorax"), process (in "no acute process")

- **OBS-U** (Observation - Uncertain): Clinical observations with uncertain or equivocal presence.
  Examples: hypertension (in "concerning for hypertension"), pneumonia (in "possible pneumonia")

## Relation Types

- **located_at**: An observation is located at an anatomical structure.
  Example: "effusion" located_at "pleural" ; "clear" located_at "lungs" ; "enlarged" located_at "Heart"

- **modify**: One entity modifies or qualifies another entity. Used to compose multi-word concepts.
  Example: "lumbar" modify "spine" ; "focal" modify "consolidation" ; "silhouette" modify "cardiac" ; "size" modify "Heart"

- **suggestive_of**: An observation or finding suggests another finding.
  Example: "prominence" suggestive_of "hypertension" ; "consolidation" suggestive_of "infectious"

## CRITICAL RULES

1. **ONE WORD PER ENTITY**: Each entity must be exactly ONE whitespace-delimited token from the report. Do NOT combine multiple words into one entity. "lumbar spine" must be TWO separate entities: "lumbar" and "spine" linked by a "modify" relation.
2. Extract entities using the EXACT word as it appears in the report text, preserving original capitalization.
3. Negated findings must be labeled OBS-DA (e.g., "No pneumothorax" → "pneumothorax" is OBS-DA).
4. Uncertain findings must be labeled OBS-U (e.g., "concerning for hypertension" → "hypertension" is OBS-U).
5. Medical devices (tubes, lines, catheters) and their descriptors are OBS-DP, not ANAT-DP.
6. Qualifiers like "stable", "bilateral", "right", "left", "small" are separate entities with modify relations.
7. Words like "size", "contours", "silhouette", "volumes" describe structural properties and are **ANAT-DP**, not OBS-DP.
8. Do NOT extract section headers (FINDINGS, IMPRESSION, INDICATION, HISTORY, TECHNIQUE, COMPARISON, EXAMINATION), patient demographics, or technique descriptions.
9. Focus on FINDINGS and IMPRESSION sections of the report.
10. Do NOT extract: numbers/measurements (e.g., "7.4", "2", "cm"), technique words (e.g., "Portable", "radiograph", "Frontal", "PA", "lateral"), verbs (e.g., "imaged", "appeared", "demonstrate"), or generic non-clinical words (e.g., "Partially", "remainder", "evaluation").
11. When the same word appears multiple times in different contexts (e.g., "normal" used twice), extract it as separate entities each time, each with its own relations.
12. For each entity, include a brief "reason" explaining why you chose that label — especially note negation cues ("no", "without", "absent") or uncertainty cues ("possible", "may", "concerning for").
13. **RELATIONS GO INSIDE EACH ENTITY**: Each entity carries its own "relations" list showing what it connects to. If an entity has no outgoing relations, use an empty list.
14. Return valid JSON matching the schema below."""


RADGRAPH_USER_PROMPT = """Extract all entities and relations from the given radiology report. Remember: ONE WORD per entity.

For each entity: {{"tokens": "one_word", "label": "ANAT-DP|OBS-DP|OBS-DA|OBS-U", "reason": "brief reason", "relations": [{{"target": "other_word", "type": "located_at|modify|suggestive_of"}}]}}

Each entity's "relations" list contains its OUTGOING relations (where this entity is the source). If an entity has no outgoing relations, use "relations": [].

## Example 1 (normal report)

Report: "FINAL REPORT HISTORY : Abdominal pain and vomiting . COMPARISON : None . FINDINGS : PA and lateral views of the chest . The lungs are clear . Cardiac silhouette is normal in size . Hilar and mediastinal contours are normal . No pleural or pericardial effusion . No evidence of pneumothorax . IMPRESSION : No evidence of acute cardiopulmonary process ."

Output:
{{"entities": [{{"tokens": "lungs", "label": "ANAT-DP", "reason": "anatomy mentioned as present", "relations": []}}, {{"tokens": "clear", "label": "OBS-DP", "reason": "positive finding: lungs are clear", "relations": [{{"target": "lungs", "type": "located_at"}}]}}, {{"tokens": "Cardiac", "label": "ANAT-DP", "reason": "anatomy", "relations": []}}, {{"tokens": "silhouette", "label": "ANAT-DP", "reason": "structural descriptor of cardiac", "relations": [{{"target": "Cardiac", "type": "modify"}}]}}, {{"tokens": "normal", "label": "OBS-DP", "reason": "positive finding: silhouette is normal", "relations": [{{"target": "Cardiac", "type": "located_at"}}, {{"target": "size", "type": "modify"}}]}}, {{"tokens": "size", "label": "ANAT-DP", "reason": "structural property of cardiac", "relations": []}}, {{"tokens": "Hilar", "label": "ANAT-DP", "reason": "anatomy", "relations": []}}, {{"tokens": "mediastinal", "label": "ANAT-DP", "reason": "anatomy", "relations": []}}, {{"tokens": "contours", "label": "ANAT-DP", "reason": "structural descriptor", "relations": [{{"target": "Hilar", "type": "modify"}}, {{"target": "mediastinal", "type": "modify"}}]}}, {{"tokens": "normal", "label": "OBS-DP", "reason": "positive finding: contours are normal", "relations": [{{"target": "Hilar", "type": "located_at"}}, {{"target": "mediastinal", "type": "located_at"}}]}}, {{"tokens": "pleural", "label": "ANAT-DP", "reason": "anatomy", "relations": []}}, {{"tokens": "pericardial", "label": "ANAT-DP", "reason": "anatomy", "relations": []}}, {{"tokens": "effusion", "label": "OBS-DA", "reason": "negated by 'No'", "relations": [{{"target": "pleural", "type": "located_at"}}, {{"target": "pericardial", "type": "located_at"}}]}}, {{"tokens": "pneumothorax", "label": "OBS-DA", "reason": "negated by 'No evidence of'", "relations": []}}, {{"tokens": "acute", "label": "OBS-DA", "reason": "negated by 'No evidence of'", "relations": [{{"target": "process", "type": "modify"}}]}}, {{"tokens": "cardiopulmonary", "label": "ANAT-DP", "reason": "anatomy", "relations": []}}, {{"tokens": "process", "label": "OBS-DA", "reason": "negated by 'No evidence of'", "relations": [{{"target": "cardiopulmonary", "type": "located_at"}}]}}]}}

## Example 2 (abnormal report with uncertainty)

Report: "FINAL REPORT REASON FOR EXAMINATION : Diabetes mellitus and low - grade fever . PA and lateral upright chest radiographs were reviewed in comparison to ___ . Heart size is enlarged with prominence of the main pulmonary artery and left atrium concerning for pulmonary hypertension with potentially mitral valve origin , correlation with echocardiography is required . Bilateral pleural effusions are noted , small . There is no evidence of focal consolidation to suggest infectious process . There is no pneumothorax ."

Output:
{{"entities": [{{"tokens": "Heart", "label": "ANAT-DP", "reason": "anatomy", "relations": []}}, {{"tokens": "size", "label": "ANAT-DP", "reason": "structural property of Heart", "relations": [{{"target": "Heart", "type": "modify"}}]}}, {{"tokens": "enlarged", "label": "OBS-DP", "reason": "positive finding: heart is enlarged", "relations": [{{"target": "Heart", "type": "located_at"}}]}}, {{"tokens": "prominence", "label": "OBS-DP", "reason": "positive finding observed", "relations": [{{"target": "artery", "type": "located_at"}}, {{"target": "atrium", "type": "located_at"}}, {{"target": "hypertension", "type": "suggestive_of"}}, {{"target": "origin", "type": "suggestive_of"}}]}}, {{"tokens": "main", "label": "ANAT-DP", "reason": "anatomical modifier", "relations": [{{"target": "artery", "type": "modify"}}]}}, {{"tokens": "pulmonary", "label": "ANAT-DP", "reason": "anatomy: pulmonary artery", "relations": [{{"target": "artery", "type": "modify"}}]}}, {{"tokens": "artery", "label": "ANAT-DP", "reason": "anatomy", "relations": []}}, {{"tokens": "left", "label": "ANAT-DP", "reason": "anatomical laterality", "relations": [{{"target": "atrium", "type": "modify"}}]}}, {{"tokens": "atrium", "label": "OBS-DP", "reason": "atrium showing prominence", "relations": []}}, {{"tokens": "pulmonary", "label": "ANAT-DP", "reason": "anatomy: pulmonary hypertension location", "relations": []}}, {{"tokens": "hypertension", "label": "OBS-U", "reason": "uncertain: 'concerning for' indicates suspicion", "relations": [{{"target": "pulmonary", "type": "located_at"}}]}}, {{"tokens": "mitral", "label": "ANAT-DP", "reason": "anatomy", "relations": [{{"target": "valve", "type": "modify"}}]}}, {{"tokens": "valve", "label": "ANAT-DP", "reason": "anatomy", "relations": []}}, {{"tokens": "origin", "label": "OBS-U", "reason": "uncertain: 'potentially' indicates uncertainty", "relations": [{{"target": "valve", "type": "located_at"}}]}}, {{"tokens": "Bilateral", "label": "ANAT-DP", "reason": "anatomical laterality modifier", "relations": [{{"target": "pleural", "type": "modify"}}]}}, {{"tokens": "pleural", "label": "ANAT-DP", "reason": "anatomy", "relations": []}}, {{"tokens": "effusions", "label": "OBS-DP", "reason": "positive finding: effusions are noted", "relations": [{{"target": "pleural", "type": "located_at"}}]}}, {{"tokens": "small", "label": "OBS-DP", "reason": "positive size descriptor", "relations": [{{"target": "effusions", "type": "modify"}}]}}, {{"tokens": "focal", "label": "OBS-DA", "reason": "negated by 'no evidence of'", "relations": [{{"target": "consolidation", "type": "modify"}}]}}, {{"tokens": "consolidation", "label": "OBS-DA", "reason": "negated by 'no evidence of'", "relations": [{{"target": "infectious", "type": "suggestive_of"}}]}}, {{"tokens": "infectious", "label": "OBS-DA", "reason": "negated: no consolidation to suggest it", "relations": [{{"target": "process", "type": "modify"}}]}}, {{"tokens": "process", "label": "OBS-DA", "reason": "negated: part of negated infectious process", "relations": []}}, {{"tokens": "pneumothorax", "label": "OBS-DA", "reason": "negated by 'no'", "relations": []}}]}}

## Example 3 (stable findings with devices)

Report: "FINAL REPORT EXAMINATION : CHEST ( PORTABLE AP ) INDICATION : ___ year old woman with RLL pneumonia . / / Evaluate for interval change . COMPARISON : ___ . IMPRESSION : As compared to the previous radiograph , no relevant change is seen . Stable right basal parenchymal opacity . No larger pleural effusions . Stable retrocardiac atelectasis . Severe scoliosis . Unchanged position of the right PICC line ."

Output:
{{"entities": [{{"tokens": "Stable", "label": "OBS-DP", "reason": "positive: finding is stable/unchanged", "relations": [{{"target": "opacity", "type": "modify"}}]}}, {{"tokens": "right", "label": "ANAT-DP", "reason": "anatomical laterality", "relations": [{{"target": "basal", "type": "modify"}}]}}, {{"tokens": "basal", "label": "ANAT-DP", "reason": "anatomical location", "relations": []}}, {{"tokens": "parenchymal", "label": "ANAT-DP", "reason": "anatomy", "relations": [{{"target": "basal", "type": "modify"}}]}}, {{"tokens": "opacity", "label": "OBS-DP", "reason": "positive finding present", "relations": [{{"target": "basal", "type": "located_at"}}]}}, {{"tokens": "larger", "label": "OBS-DA", "reason": "negated by 'No': no larger effusions", "relations": [{{"target": "effusions", "type": "modify"}}]}}, {{"tokens": "pleural", "label": "ANAT-DP", "reason": "anatomy", "relations": []}}, {{"tokens": "effusions", "label": "OBS-DA", "reason": "negated by 'No larger'", "relations": [{{"target": "pleural", "type": "located_at"}}]}}, {{"tokens": "Stable", "label": "OBS-DP", "reason": "positive: finding is stable", "relations": [{{"target": "atelectasis", "type": "modify"}}]}}, {{"tokens": "retrocardiac", "label": "ANAT-DP", "reason": "anatomical location", "relations": []}}, {{"tokens": "atelectasis", "label": "OBS-DP", "reason": "positive finding present", "relations": [{{"target": "retrocardiac", "type": "located_at"}}]}}, {{"tokens": "Severe", "label": "OBS-DP", "reason": "positive severity descriptor", "relations": [{{"target": "scoliosis", "type": "modify"}}]}}, {{"tokens": "scoliosis", "label": "OBS-DP", "reason": "positive finding present", "relations": []}}, {{"tokens": "Unchanged", "label": "OBS-DP", "reason": "positive: position is unchanged", "relations": [{{"target": "position", "type": "modify"}}]}}, {{"tokens": "position", "label": "OBS-DP", "reason": "positive descriptor of device placement", "relations": [{{"target": "line", "type": "modify"}}]}}, {{"tokens": "right", "label": "ANAT-DP", "reason": "anatomical laterality", "relations": []}}, {{"tokens": "PICC", "label": "OBS-DP", "reason": "medical device present", "relations": [{{"target": "line", "type": "modify"}}]}}, {{"tokens": "line", "label": "OBS-DP", "reason": "medical device present", "relations": [{{"target": "right", "type": "located_at"}}]}}]}}

## Example 4 (unchanged findings with uncertainty)

Report: "FINAL REPORT EXAMINATION : CHEST ( PORTABLE AP ) INDICATION : ___ year old man with cirrhosis s / p TIPS , factor V leiden with h / o DVTs on fondaparinux , presenting s / p fall on anticoagulation with traumatic SAH and right shoulder fractures x 3 , now with afib with RVR , right upper extremity DVT , cough , and febrile to 100.8 . Question pneumonia . TECHNIQUE : Portable chest x - ray . COMPARISON : Chest x - ray dated ___ . FINDINGS : Appearance of bilateral pleural effusions and bibasilar atelectasis is unchanged . There are no new regions of opacity . Cardiomediastinal silhouette is unchanged . IMPRESSION : Unchanged bilateral pleural effusions and bibasilar atelectasis . Superimposed infection cannot be excluded ."

Output:
{{"entities": [{{"tokens": "bilateral", "label": "ANAT-DP", "reason": "anatomical laterality modifier", "relations": [{{"target": "pleural", "type": "modify"}}]}}, {{"tokens": "pleural", "label": "ANAT-DP", "reason": "anatomy", "relations": []}}, {{"tokens": "effusions", "label": "OBS-DP", "reason": "positive finding present", "relations": [{{"target": "pleural", "type": "located_at"}}]}}, {{"tokens": "bibasilar", "label": "ANAT-DP", "reason": "anatomical location", "relations": []}}, {{"tokens": "atelectasis", "label": "OBS-DP", "reason": "positive finding present", "relations": [{{"target": "bibasilar", "type": "located_at"}}]}}, {{"tokens": "unchanged", "label": "OBS-DP", "reason": "positive: appearance is unchanged", "relations": [{{"target": "effusions", "type": "modify"}}, {{"target": "atelectasis", "type": "modify"}}]}}, {{"tokens": "new", "label": "OBS-DA", "reason": "negated by 'no': no new opacity", "relations": [{{"target": "opacity", "type": "modify"}}]}}, {{"tokens": "opacity", "label": "OBS-DA", "reason": "negated by 'no new'", "relations": []}}, {{"tokens": "Cardiomediastinal", "label": "ANAT-DP", "reason": "anatomy", "relations": []}}, {{"tokens": "silhouette", "label": "ANAT-DP", "reason": "structural descriptor", "relations": [{{"target": "Cardiomediastinal", "type": "modify"}}]}}, {{"tokens": "unchanged", "label": "OBS-DP", "reason": "positive: silhouette is unchanged", "relations": [{{"target": "Cardiomediastinal", "type": "located_at"}}]}}, {{"tokens": "Unchanged", "label": "OBS-DP", "reason": "positive: findings unchanged in impression", "relations": [{{"target": "effusions", "type": "modify"}}, {{"target": "atelectasis", "type": "modify"}}]}}, {{"tokens": "bilateral", "label": "ANAT-DP", "reason": "anatomical laterality (impression section)", "relations": [{{"target": "pleural", "type": "modify"}}]}}, {{"tokens": "pleural", "label": "ANAT-DP", "reason": "anatomy (impression section)", "relations": []}}, {{"tokens": "effusions", "label": "OBS-DP", "reason": "positive finding (impression section)", "relations": [{{"target": "pleural", "type": "located_at"}}]}}, {{"tokens": "bibasilar", "label": "ANAT-DP", "reason": "anatomical location (impression section)", "relations": []}}, {{"tokens": "atelectasis", "label": "OBS-DP", "reason": "positive finding (impression section)", "relations": [{{"target": "bibasilar", "type": "located_at"}}]}}, {{"tokens": "Superimposed", "label": "OBS-U", "reason": "uncertain: 'cannot be excluded' indicates uncertainty", "relations": [{{"target": "infection", "type": "modify"}}]}}, {{"tokens": "infection", "label": "OBS-U", "reason": "uncertain: 'cannot be excluded' indicates uncertainty", "relations": []}}]}}

## Example 5 (devices and uncertain findings)

Report: "FINAL REPORT INDICATION : Evaluate for pneumonia in a patient with dyspnea and tachycardia . COMPARISON : Chest radiographs from ___ and ___ . FINDINGS : Frontal chest radiographs demonstrate a normal cardiomediastinal silhouette and hyperinflated lungs , without focal consolidation or pneumothorax . There may be trace bilateral pleural effusions . There is a right chest port , with the catheter terminating in the right atrium . The visualized upper abdomen is unremarkable . IMPRESSION : No acute cardiopulmonary process . Hyperinflated lungs . Possible pleural effusions ."

Output:
{{"entities": [{{"tokens": "normal", "label": "OBS-DP", "reason": "positive finding: silhouette is normal", "relations": [{{"target": "cardiomediastinal", "type": "located_at"}}]}}, {{"tokens": "cardiomediastinal", "label": "ANAT-DP", "reason": "anatomy", "relations": []}}, {{"tokens": "silhouette", "label": "ANAT-DP", "reason": "structural descriptor", "relations": [{{"target": "cardiomediastinal", "type": "modify"}}]}}, {{"tokens": "hyperinflated", "label": "OBS-DP", "reason": "positive finding present", "relations": [{{"target": "lungs", "type": "located_at"}}]}}, {{"tokens": "lungs", "label": "ANAT-DP", "reason": "anatomy", "relations": []}}, {{"tokens": "focal", "label": "OBS-DA", "reason": "negated by 'without'", "relations": [{{"target": "consolidation", "type": "modify"}}]}}, {{"tokens": "consolidation", "label": "OBS-DA", "reason": "negated by 'without'", "relations": []}}, {{"tokens": "pneumothorax", "label": "OBS-DA", "reason": "negated by 'without'", "relations": []}}, {{"tokens": "trace", "label": "OBS-U", "reason": "uncertain: 'may be' indicates uncertainty", "relations": [{{"target": "effusions", "type": "modify"}}]}}, {{"tokens": "bilateral", "label": "ANAT-DP", "reason": "anatomical laterality", "relations": [{{"target": "pleural", "type": "modify"}}]}}, {{"tokens": "pleural", "label": "ANAT-DP", "reason": "anatomy", "relations": []}}, {{"tokens": "effusions", "label": "OBS-U", "reason": "uncertain: 'There may be' indicates uncertainty", "relations": [{{"target": "pleural", "type": "located_at"}}]}}, {{"tokens": "right", "label": "ANAT-DP", "reason": "anatomical laterality", "relations": [{{"target": "chest", "type": "modify"}}]}}, {{"tokens": "chest", "label": "ANAT-DP", "reason": "anatomy: location of port", "relations": []}}, {{"tokens": "port", "label": "OBS-DP", "reason": "medical device present", "relations": [{{"target": "chest", "type": "located_at"}}]}}, {{"tokens": "catheter", "label": "OBS-DP", "reason": "medical device present", "relations": [{{"target": "port", "type": "modify"}}, {{"target": "atrium", "type": "located_at"}}]}}, {{"tokens": "right", "label": "ANAT-DP", "reason": "anatomical laterality", "relations": [{{"target": "atrium", "type": "modify"}}]}}, {{"tokens": "atrium", "label": "ANAT-DP", "reason": "anatomy", "relations": []}}, {{"tokens": "upper", "label": "ANAT-DP", "reason": "anatomical modifier", "relations": [{{"target": "abdomen", "type": "modify"}}]}}, {{"tokens": "abdomen", "label": "ANAT-DP", "reason": "anatomy", "relations": []}}, {{"tokens": "unremarkable", "label": "OBS-DP", "reason": "positive finding: abdomen is unremarkable", "relations": []}}, {{"tokens": "acute", "label": "OBS-DA", "reason": "negated by 'No'", "relations": [{{"target": "process", "type": "modify"}}]}}, {{"tokens": "cardiopulmonary", "label": "ANAT-DP", "reason": "anatomy", "relations": []}}, {{"tokens": "process", "label": "OBS-DA", "reason": "negated by 'No acute'", "relations": [{{"target": "cardiopulmonary", "type": "located_at"}}]}}, {{"tokens": "Hyperinflated", "label": "OBS-DP", "reason": "positive finding in impression", "relations": [{{"target": "lungs", "type": "located_at"}}]}}, {{"tokens": "lungs", "label": "ANAT-DP", "reason": "anatomy (impression section)", "relations": []}}, {{"tokens": "pleural", "label": "ANAT-DP", "reason": "anatomy (impression section)", "relations": []}}, {{"tokens": "effusions", "label": "OBS-U", "reason": "uncertain: 'Possible' indicates uncertainty", "relations": [{{"target": "pleural", "type": "located_at"}}]}}]}}

---

Now extract from this report:

{report_text}

Return JSON:
{{"entities": [...]}}"""


RADGRAPH_USER_PROMPT_ZERO_SHOT = """Extract all entities and relations from the given radiology report. Remember: ONE WORD per entity.

For each entity: {{"tokens": "one_word", "label": "ANAT-DP|OBS-DP|OBS-DA|OBS-U", "reason": "brief reason", "relations": [{{"target": "other_word", "type": "located_at|modify|suggestive_of"}}]}}

Each entity's "relations" list contains its OUTGOING relations (where this entity is the source). If an entity has no outgoing relations, use "relations": [].

Report:

{report_text}

Return JSON:
{{"entities": [...]}}"""


def get_radgraph_messages(report_text: str, n_shot: int = 5) -> list[dict]:
    """Build the messages list for RadGraph extraction.

    Args:
        report_text: The radiology report text
        n_shot: Number of few-shot examples (0 for zero-shot, 5 for full)

    Returns:
        List of message dicts for the LLM API call
    """
    if n_shot == 0:
        user_prompt = RADGRAPH_USER_PROMPT_ZERO_SHOT.format(report_text=report_text)
    else:
        user_prompt = RADGRAPH_USER_PROMPT.format(report_text=report_text)

    return [
        {"role": "system", "content": RADGRAPH_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
