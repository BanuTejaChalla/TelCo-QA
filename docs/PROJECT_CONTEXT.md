# TelCo-QA project context

Audit snapshot **2026-12-12**, Git HEAD `933b196`, including local artifacts. The goal is to evaluate Telugu–English code-mixed datasets along five dimensions through one future entry point and dashboard. This snapshot documents a preprocessing demo and independent experiments. No unified engine, dashboard, agreed composite or validation standard was found.

**Evidence convention throughout these documents** — Verified means inspected code, configuration or data at this snapshot. Saved means observed in a file, with no guarantee of reproducible provenance. Derived means arithmetic on observed data. Proposed and open items are recommendations and decisions still to be made. Implementation behavior is based on static analysis unless a separate check is identified.

## Verified inputs

The local environment's pandas 3.1.1 read both first worksheets using default Excel parsing. Blanks below mean missing or whitespace-only text. Duplicates count occurrences beyond the first exact text match. No rows were removed.

| Under `data/raw/` | Sheet | Rows | Columns | Blanks | Duplicate texts |
|---|---|---:|---|---:|---:|
| TelCo-QA-Dataset.xlsx | Sheet1 | 7,223 | id, text, sentiment, source, topic, script | 0 | 802 |
| TelCo-QA-Dataset(2).xlsx | Dataset | 19,868 | sentiment, text, language_codes, word_count, language_code_count, count_match | 0 | 144 |

Neither first sheet had pandas nulls in any column. The default file has 7,223 unique IDs. The second also has a `Count Mismatches` sheet, outside the default load. Its token language codes are not declared script labels or domain labels. A successful run on the default file says little about missing-data handling.

## What the evidence supports

| Dimension | Verified split between implementations | Implication for integration |
|---|---|---|
| 01 Language and script | V3 Python requires script and scores lexical heuristics. V5 notebook offers IndicLID segment profiles with optional script. | Only V5 matches the README's descriptive approach. The second file lacks script. |
| 02 Transliteration | Confirmed groups support dominant share. A separate hybrid pipeline scores entropy on approved clusters. | Review formats and denominators differ. Fresh uploads can require review. |
| 03 Naturalness | V1 scores five heuristic components per nonblank row. | Whitespace normalization changes the measurement. |
| 04 Annotations | Current Python and notebook measure availability. Historical reports also discuss Yama reliability. | Report label presence independently of correctness. |
| 05 Domain | The notebook includes alignment and target balance. The similarly named final Python export lacks both. | Specify method and label source before interpreting results. |

## Saved evidence and independent checks

- V3 JSON reports 92.69025 overall. The mean of 7,223 rounded CSV scores is 92.69030. M03 JSON reports 90.79 and the working CSV mean is 90.78696. These agreements at two decimals do not establish row-level identity or explain the local diff.
- M02 tracked group counts yield 67.54% dominant share over 9,749 occurrences. The ignored hybrid run records 546 candidates, 318 exclusions, 51 yes, 494 no and one unsure. Weighting its rounded entropy scores gives 19.60% over 9,191 occurrences. Both report 23 eligible or observed groups. Applying dominant share to the hybrid counts gives 67.97%. Differences reflect both method and included data.
- M04 historical availability is 100% for sentiment and topic on 7,223 rows. A separate local current-format result is 100% for sentiment on 19,868 rows. The historical reliability checkpoints cover 50 rows per field. They cannot establish corpus-wide label accuracy.
- Derived from the first workbook's topic counts alone, General 3,900, Movies & Entertainment 778, Education & Students 761, Cricket & Sports 698, Technology & AI 467, Politics & Current Affairs 457 and Multiple topics 162 give NDDS 75.68%, HHI 0.33226, DCI 33.23% and DDA 60.29%. These are arithmetic checks of the notebook formulas without Yama. No preferred target was assumed.

## Open decisions

Confirm which versions to expose, ownership and portability of reviews, acceptable inference environment, whether labelled domain analysis may proceed without model comparison, intended reference distribution and target, dashboard audience and data retention. Equal domain shares are a mathematical benchmark. Their suitability for a particular corpus remains unverified. No evidence establishes calibrated human quality thresholds or defensible cross-metric weights.

See [inventory and audit limits](REPOSITORY_MAP.md), [formulas](METRIC_SPECIFICATIONS.md), [architecture](ARCHITECTURE.md) and [delivery plan](IMPLEMENTATION_PLAN.md).
