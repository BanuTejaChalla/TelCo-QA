# Phase 6E · Hybrid token-level language identification

**Decision · 2026-12-13.** Advance the hybrid to Phase 6F as a research candidate. Keep V1 in production. The hybrid improved both language F1 scores and retained all 18 previously recovered guarded links. Telugu recall and final link recall remain below the [Phase 6D proposed gates](M02_V2_INDEPENDENT_VALIDATION.md). No dataset score follows from these results.

## Protocol

- Reused the [Phase 6D excerpts and provenance](M02_V2_INDEPENDENT_VALIDATION.md#scope-and-independence) and local model environments. CMTET-LID supplies human language tags. Dakshina supplies human Roman-to-native alignments. No new download, model training, corpus-wide run or manual annotation. Keep CMTET-LID excerpts private pending license clarification.
- **Development** used the previously inspected first 256 eligible occurrences from each CMTET-LID domain. Both case-sensitive IndicLID FTR confusion matrices matched 6D exactly. An initial rule admitted nine English occurrences as Telugu versus seven for FTR. Added a conflict abstention at English Zipf ≥2.0 without positive Telugu support from FTR. Development errors fell to one, at the cost of 30 correct Telugu calls (203 down to 173). All cutoffs are heuristic.
- **Evaluation** used the next 128 eligible occurrences per domain after the last development sentence, excluding case-folded types from all development sentences across both domains, including excluded tags. Only ASCII alphabetic te/en targets. Keep repeats and original sentence neighbors. Development and evaluation have 422 and 232 distinct target types respectively, with zero intersection. The later sample is held out for rule selection within the same cached test files. This is neither an independent new corpus nor a speaker, topic, model-training or neighbor-disjoint split. Ordered prefixes and exclusion of common words can change difficulty. Do not reuse these results as a fresh holdout.
- Locked [experiment](../experiments/m02_v2_language_identification.py) SHA-256 before evaluation (LF) `44b1be303d4516a770cc27113ed8edf6e028967e84519b28256ff256082b0a07`. Reused 56 of 654 Roman types from prior caches. Decoded only 598 missing types in batches ≤256, with the existing pilot. Cached 669 case-sensitive FTR calls and 850 distinct native vocabulary matches across the combined probes. Inputs were cached before scoring, without fitting to their labels. No changes to the 6C rules, retrieval or 6D family checks.

## Rule and interface

`identify(word, neighbors, predictions, native, frequency, hint=None, *, ambiguous=False)` returns te, en, other or uncertain. Supply normalized IndicXlit cache keys, a native vocabulary membership set, an English Zipf callable and optionally a token-level FTR hint. No dataset-specific vocabulary, gold tags, reviewed pairs or mandatory IndicLID rejection. The runner uses the local multilingual FTN model's dictionary as a lexical resource, without calling FTN classification. Membership in Telugu script may include borrowed words and names. No English or Telugu word list is learned from the evaluation tags.

1. Explicit ambiguity, mixed script and unsupported forms abstain. Telugu script with letters routes to te. Kannada, Tamil and Devanagari blocks with letters route to other as script proxies. Roman forms require 1–32 ASCII letters after normalization.
2. Strong support requires an accepted pilot hypothesis in the native dictionary. Weak support requires any of the top three Telugu candidates in that dictionary. A script prediction alone is insufficient. Pilot top-three and gap >0.10 are unchanged.
3. For immediate alphabetic ASCII neighbors other than the same spelling, English context requires all available neighbors at Zipf ≥3.5. Telugu context requires at least one with a dictionary-confirmed hypothesis and Zipf <2.5. Only predictions cached for the same token panel are available for neighbor lookup. No neighbor labels are consulted.
4. At English Zipf ≥3.5 choose en unless a Telugu hint or a short (≤3) strongly supported form outside English context causes abstention. Below that, an en hint chooses en unless strong native support conflicts. At ≥2.5 without a te hint, English context or absent weak support favors en unless strong evidence conflicts. Remaining cases ≥2.0 without a te hint abstain.
5. Otherwise a te hint, strong support or weak support in Telugu but not English context admits te. Residual other hints without weak support and below 2.5 route to other. Remaining cases abstain. The no-hint control retains dictionary access. Missing predictions need no automatic language assignment.

## Measured language results

Percentages. P/R/F1 count uncertain and other against target recall. Coverage counts every non-abstention including other. Binary coverage counts just te or en. FTR uses the same 0.60 V5 token acceptance rule as 6D. Comparisons use matched rows.

| Split and method | Telugu P/R/F1 | English P/R/F1 | Coverage | Binary decisions | English → Telugu |
|---|---|---|---:|---:|---:|
| Development blog FTR |96.8 / 39.0 / 55.6|80.0 / 11.8 / 20.5|92.2%|77/256|2|
| Development blog hybrid |100 / 59.1 / 74.3|86.7 / 83.3 / 85.0|77.0%|189/256|0|
| Development Twitter FTR |92.1 / 41.1 / 56.9|96.0 / 20.9 / 34.3|93.0%|88/256|5|
| Development Twitter hybrid |98.8 / 58.2 / 73.2|89.1 / 85.2 / 87.1|80.1%|193/256|1|
| Evaluation blog FTR |97.4 / 45.7 / 62.2|83.3 / 10.6 / 18.9|93.0%|44/128|1|
| Evaluation blog hybrid |100 / 70.4 / 82.6|95.0 / 80.9 / 87.4|80.5%|97/128|0|
| Evaluation Twitter FTR |100 / 41.9 / 59.0|80.0 / 7.4 / 13.6|89.1%|36/128|0|
| Evaluation Twitter hybrid |100 / 55.4 / 71.3|94.0 / 87.0 / 90.4|85.9%|91/128|0|

Pooled evaluation contains 155 Telugu and 101 English occurrences. Blog has 81/47 and Twitter 74/54.

| Method | Telugu P/R/F1 | English P/R/F1 | Coverage | Binary coverage | Uncertain | Other |
|---|---|---|---:|---:|---:|---:|
| FTR |98.6 / 43.9 / 60.7|81.8 / 8.9 / 16.1|91.0%|31.3%|23|153|
| Hybrid without FTR hint |100 / 47.7 / 64.6|95.6 / 85.1 / 90.1|64.1%|64.1%|92|0|
| Hybrid |100 / 63.2 / 77.5|94.4 / 84.2 / 89.0|83.2%|73.4%|43|25|

The hybrid correctly identified 98 Telugu and 85 English occurrences. Five Telugu occurrences became English versus two under FTR. Removing neighbors in a separate diagnostic changed five hybrid calls to uncertain, including two correct Telugu, two correct English and one incorrect English. Context added little on this panel. Other-language accuracy, dialect, intra-word mixing and linguistic ambiguity remain unvalidated. The observed 100% Telugu precision has only 98 predictions behind it.

## Family recall and English contamination

Replayed the previously examined 256-form, 216-link Dakshina panel using the same no-context 6C spelling decisions and 6D guarded cliques. Reference mappings enter evaluation only. The 114 raw proposals and 48 structurally eligible links establish distinct ceilings. The gate can only preserve or remove structurally eligible links.

| Gate | Telugu types admitted | Families | Correct links | Recall of 216 | Retained of 48 |
|---|---:|---:|---:|---:|---:|
| FTR |127|14|18|8.33%|37.5%|
| No FTR hint |126|22|35|16.20%|72.9%|
| Hybrid |178|25|40|18.52%|83.3%|

Comparing accepted pair sets retained all 18 FTR links and added 22. All proposed links matched native reference spellings. The gate and canonical safeguard both depend on IndicXlit, so their evidence is correlated. Equal spellings cannot establish contextual equivalence.

The mixed stress panel added 99 evaluation English occurrences (93 normalized types) with original neighbors. Two English spellings overlapping reference types were excluded to avoid contradictory type labels. This removes difficult homographs. Require every observed use of a distractor to pass before admitting its type. FTR admitted one English type and the hybrid zero. Both produced zero English-containing guarded links and retained their original link counts. One versus zero token errors among 101 English occurrences and zero family errors in both arms provide insufficient evidence of reduced family contamination. A naturally mixed corpus with independently verified contextual families and hard negatives is still needed.

## Reproduction

Use the existing ignored [6D inputs](M02_V2_INDEPENDENT_VALIDATION.md#reproduction). On a fresh cache only, run the first two commands in order. They create private 6e-xlit.json and 6e-lid.json under data/external/m02-validation and refuse overwrites. Skip both when replaying. The last three commands run from the repository root without model inference.

```powershell
.\data\external\xlit-pilot\env\Scripts\python.exe -B -m experiments.m02_v2_language_identification xlit
.\data\external\indic-venv\Scripts\python.exe -B -m experiments.m02_v2_language_identification lid
.\.venv\Scripts\python.exe -B -m experiments.m02_v2_language_identification development
.\.venv\Scripts\python.exe -B -m experiments.m02_v2_language_identification evaluation
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q --tb=short tests/test_m02_v2_language_identification.py tests/test_m02_v2_independent_validation.py
```

[Targeted tests](../tests/test_m02_v2_language_identification.py) plus 6D regression checks passed 29/29 with no reported warnings or skips. Phase 6F should prioritize new adjudicated mixed-family data, language ambiguity, contamination and recovery of the structurally excluded variants. No production integration recommended.
