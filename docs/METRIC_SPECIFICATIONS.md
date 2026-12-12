# Metric specifications

Verified by reading source at the [audit snapshot](PROJECT_CONTEXT.md). Python filenames below are under `src/metrics/`. Notebook cell indices are zero-based including Markdown. Percentages use 0–100 unless indicated. A score describes only its stated population. No model was run for this audit. See [dependencies and boundaries](ARCHITECTURE.md).

## 01 · Language and script usage

### Python V3 · heuristic quality

`metric_01_language_script.py` → `run_metric()` reads the default XLSX relative to the working directory. Requires `text` and `script`, with `id` or one-based position. Writes `outputs/metric_01_language_script_records.csv` and `outputs/metric_01_language_script.json` and prints results. No DataFrame argument.

1. Extract ASCII letter runs with an optional straight or curly apostrophe continuation, or Telugu block runs (U+0C00–U+0C7F). Telugu block wins, then lowercase lookup in ambiguous (empty), Roman Telugu, English, else unknown. Overlaps such as “to” favor Telugu. Count all extracted tokens for global language and script percentages. The reported mixed-script token percentage is hardcoded zero.
2. Detect writing systems from character presence. Latin only yields Romanized, Telugu only yields Telugu script, both yield code-mixed, neither yields Not Evaluated. Normalize declared aliases using `normalize_script_label`. This profile cannot detect bilingual Latin-only text.
3. Per row calculate **L** = 100 × (Telugu + English tokens) / extracted tokens. **A** = 100 for an evaluable profile matching the normalized declaration, otherwise 0. **S** = 100 × alphabetic ASCII Latin or Telugu letters / all alphabetic characters. **U** = 100 × valid code points / all code points. Reject categories Cc, Cs, Co and Cn, allow ZWNJ and ZWJ. Missing text or zero denominator gives zero for the affected components.
4. Row score = **0.30L + 0.30A + 0.20S + 0.20U**. Dataset score uses the same weights on unrounded all-row component means. High ≥80, Medium ≥60, Low otherwise. An unevaluable profile still contributes to the composite. Separate `script_label_agreement` excludes unevaluable detected profiles. Record profile and tier distributions are row percentages. Zero input rows risk a missing `script_profile` column during summary construction.

CSV contains record ID, profiles, token percentages, components, score and tier. JSON includes methodology, distributions, `component_scores`, `overall_score` and `overall_quality_tier`. These lexicons and weights have no demonstrated accuracy guarantee.

### Notebook V5 · descriptive profiling

`notebooks/Metric1.ipynb`, cells 1–8, uploads one CSV/XLS/XLSX. `run_metric(dataset_path)` uses configurable text, optional ID and optional declared script. Downloads and extracts IndicLID archives, selecting the largest model binary per directory.

- Tokenize Unicode letters and marks with optional apostrophe continuation. Group adjacent same-script tokens until a script change or sentence separator (period, exclamation, question mark, semicolon or newline). Telugu segments use a script rule. Latin uses FTR, other recognized single scripts use FTN. Mixed or unknown script segments remain unknown. Accept supported top labels including “other” at confidence ≥0.60. Segment labels are not independent token predictions.
- Model coverage = 100 × accepted FTN/FTR segments / all FTN/FTR segments. Mean accepted confidence is the arithmetic mean of accepted model confidences, or null. Span coverage = 100 × non-Unknown segments / all segments including script rules. Count transitions between consecutive known segment languages within each row. Report language shares by segment and by segment alphabetic characters.
- Script detection coverage = 100 × known-script alphabetic characters / alphabetic characters. Latin + Telugu coverage uses the same denominator. Report script shares by character and token, plus token length buckets. Unicode validity uses total characters, exempting LF, CR, tab and both joiners from invalid categories. U+FFFD is counted separately. Percentage helper returns zero for zero denominator. Declared agreement averages comparable 0/100 matches or returns null.
- Returns records, tokens, segments and summary. Writes `/content/metric_01_outputs_v5/metric_01_v5_{record_profiles,token_profiles,language_segments}.csv`, `metric_01_v5_summary.json` and packages results for download. No overall tier or weighted composite.

## 02 · Transliteration consistency

### Dominant spelling share

`metric_02_consistency_score.py` → `main()` reads default workbook text and `data/processed/transliteration_annotations_all.csv`, **including the “all” filename even when reviewed files exist**. Requires `word_1,word_2,annotation`. Normalize case and trim. Accept 1, 1.0 or SAME, excluding empty, nan and self pairs. Union-find produces transitive components. Negative edges do not split components.

Count lowercase `[a-z]+` runs across non-null texts. Keep groups with at least two distinct observed variants. For group g let Nᵍ be total occurrences and Mᵍ the highest count. Group score = 100 Mᵍ/Nᵍ. Dataset score = **100 ΣMᵍ / ΣNᵍ**, zero if denominator is zero. Sorted variants break frequency ties. CSV `data/processed/transliteration_consistency_groups.csv` gives variants, frequencies and dominant forms. JSON `outputs/metric_02_consistency_score.json` gives `score`, group counts and occurrences. No tier. A zero without evidence needs a coverage warning.

### Hybrid candidate discovery and entropy

`metric_02_transliteration_score.py` → CLI `--input` → `run(input_path, output_dir, config)`. CSV or Excel, text defaults to `text`. All files below live in the selected directory, default `outputs/metric_02/`.

1. Lowercase Latin tokens with optional straight apostrophe and Telugu runs. Fill missing text with empty strings. Build `vocabulary_profile.csv` using minimum length 3 and frequency 2. No length-qualified tokens raises an error. Fewer than two retained Roman types yields no pairs.
2. For Roman types union up to 12 nearest character TF-IDF cosine neighbors per type at cosine ≥0.30 (2–4 grams), all same phonetic keys, and pairs within two characters of length at edit similarity ≥0.68. The floor applies to neighbor retrieval only. Dense cosine storage and edit comparisons grow quadratically in vocabulary size.
3. C = character cosine, E = 1 − Levenshtein distance / max(lengths, 1), P = identical phonetic key indicator (collapse repeated vowels, simplify dh/th/sh and repeated characters), J = Jaccard overlap of distinct surrounding tokens, zero without context. Context uses `row[i-2:i]` and `row[i+1:i+3]` excluding self. Negative slice starts can omit left context near the beginning. Rank = **0.35C + 0.25E + 0.25P + 0.15J**. Optional gensim FastText changes rank to 0.85 × base + 0.15 × max(0, cosine) when available.
4. English evidence uses wordfreq Zipf ≥3.5 or fallback list scores 5/0. Exclude both English-like, or at least one English-like with E ≥0.72 and (C ≥0.45 or P or J ≥0.08). Write `english_like_pairs_excluded.csv` and `transliteration_candidates_for_review.csv`. Rank is review evidence only.
5. A separate `transliteration_candidates_reviewed.csv` must supply decisions. Merge on unordered normalized `token_a,token_b`, current candidates only, last duplicate wins. Preserve decision, canonical form and notes. Accept yes/y/approve/approved/true/1 after case folding. Numeric inference to “1.0” can miss acceptance. Union approved edges, use canonical votes or highest frequency then alphabetical order. Write `approved_variation_clusters.csv`.
6. For k positive frequencies with shares pᵢ, H = −Σ pᵢ log₂ pᵢ. Consistency = **100(1 − H/log₂ k)** for k > 1, otherwise 100. Equal frequencies give zero. Also report dominant share. Use only clusters with ≥5 occurrences by default. Weight two-decimal cluster consistency by occurrence count, divide by eligible occurrences and round to two decimals. Write `cluster_consistency_scores.csv` and `metric_02_summary.json` with configuration, review counts and nested `scoring`.

`no_approved_clusters` omits a score, `insufficient_frequency` gives null, `calculated_on_approved_clusters` supplies `dataset_consistency_pct`. No tier. A 3:1 pair gives 75% dominant share and 18.87% entropy consistency before eligibility filtering. Neither method measures all tokens or correct spelling. The [training and review scripts](REPOSITORY_MAP.md) are separate from this inference path.

## 03 · Code-mix naturalness

`metric_03_naturalness.py` → `main()` reads original `text` from the repository-relative default workbook → `evaluate_sentence` per row → concatenate with original rows by position. Null or whitespace-only text gets null components and score, zero counts, Empty text status and Not Evaluated tier. All blank rows cause an error at aggregation.

The regex extracts ASCII words with optional straight apostrophe, Telugu runs, digits and punctuation. Telugu block precedes digit checks. Separate English and Roman Telugu lexicons mark overlap ambiguous, misses unknown. The classifier supports mixed tokens but the regex ordinarily splits script runs.

| Component | Calculation | No evidence |
|---|---|---|
| Language identification coverage | 100 × (Telugu + English + mixed) / (same + ambiguous + unknown) | 0 |
| Switching stability | 100 × (1 − ABA triples / all overlapping comparable triples), A and B distinct languages | 100 |
| Script compatibility | 100 × (1 − whitespace units containing both scripts / units containing either script) | 100 |
| Repetition | 100 × (1 − adjacent equal lowercase word pairs / (word count − 1)), after filtering to Latin or Telugu words | 100 if fewer than two |
| Text structure | 100 − 25 per distinct formatting rule triggered, minimum 0 | Blank rows skipped |

Unknown, mixed and ambiguous labels break switching segments. Numbers and punctuation are ignored. The diagnostic `language_switches` instead compares all retained Telugu/English labels after filtering, so it can bridge unknowns. Formatting rules detect repeated whitespace, space before punctuation, consecutive punctuation, and punctuation immediately before ASCII alphanumeric text. Punctuation set is `,.!?;:`. A nonblank punctuation-only row can score highly despite zero language coverage.

Round each component to two decimals, sum with weight 0.20 each and round again. Overall = rounded mean of non-null row scores. High ≥80, Medium ≥60, otherwise Low. `outputs/metric_03_naturalness_records.csv` includes source columns, components, language counts, unknown words, switches, status, score and tier. `outputs/metric_03_naturalness.json` includes `overall_score`, `quality_tier`, component means, tier counts, evaluated/empty counts and unknown-word diagnostics. This is a heuristic proxy for naturalness.

## 04 · Annotation availability

`metric_04_annotation_availability.py` → `calculate_annotation_availability(df, output_dir=None, annotation_columns=None)`. The CLI takes `--input` CSV/XLS/XLSX and optional `--output-dir`. Notebook `Metric4.ipynb` cell 2 shares identical core lines 44–538 and adds an upload/selection wrapper. Its preceding Yama setup is unused by this calculation.

- Requires a DataFrame, no text requirement. Explicit columns bypass detection and missing requested names raise an error. Otherwise lowercase and normalize non-ASCII-alphanumeric separators to underscores. Match bounded label, class, target, sentiment, emotion, topic, category, annotation, rating, intent, outcome, ground_truth or gold_label patterns including selected plurals. Exclusions for methods, annotators, sources, status and confidence take precedence. See constants for exact spellings.
- Missing includes nulls, empty collections, trimmed blank, nan, none, null, na, n/a, not available, not annotated, unannotated, unlabelled and unlabeled, case-insensitive. Zero and False are valid.
- For N rows and m distinct selected columns let aᵢⱼ indicate availability. Column Aⱼ = round(100 Σᵢ aᵢⱼ / N, 2). Score = **round(Σⱼ Aⱼ / m, 2)**. High ≥90, Medium ≥60, otherwise Low. Row count rᵢ = Σⱼ aᵢⱼ. Missing count = m − rᵢ, any means rᵢ > 0, all means rᵢ = m. Any and all counts are diagnostics.
- Zero rows or zero columns return N/A, reason, null score, empty column report and unchanged row copy before file writing. Detected but entirely missing annotations yield evaluated 0, Low. The obsolete test expects different behavior.
- Returns `summary`, `column_report`, `record_report`. Optional files under CLI default `outputs/metric_04_annotation_availability/` use prefix `metric_04_annotation_availability_` with `columns.csv`, `records.csv`, `summary.json`. Returned summary adds `output_files` after serialization. No correctness or agreement calculation.

## 05 · Domain representativeness

### Yama workflow

`notebooks/Metric5.ipynb` cell 2 and `metric_05_domain_representativeness_final.py` execute interactively in Colab. Both load or reuse `LatentAILabs/yama-indic` via thx01, upload CSV or Excel, reject empty data, reset index and infer text by candidate names or a string-column length heuristic. They prompt for an optional label column distinct from text.

1. **Labelled** requires at least two distinct trimmed nonblank labels and a target from them. Build choice keys from labels, adding a null-mapped outside choice if “other” is absent. Primary distribution uses every nonblank original label, even for empty text or failed predictions. Missing labels are not filled. Case variants can remain separate groups despite case-insensitive target matching.
2. **Unlabelled** uses fixed choices telecommunications, technology, entertainment, education, healthcare, finance_business, sports, food, travel, social_issues, general and other. Only successful mapped predictions contribute. Prompt for a target from observed predictions after inference.
3. Process pending groups of 64. The notebook uses `predict_batch` with per-record fallback on batch exceptions. The Python export calls `system_one` per row. Parse choice, confidence, probabilities and raw response. Status is success, empty_text, parse_error or error. Both abort if there are no successes, even in labelled mode.
4. Resume success and empty_text by row ID from a matching checkpoint. Save every 320 attempted rows and at completion. Signature uses filename, row count, ordered text and label hashes, label column and model name. Prompt, taxonomy and exact model revision are absent. Changed criteria can invalidate reuse even with a matching signature.
5. Mean confidence uses numeric successful predictions. Label agreement = 100 × mean of trimmed lowercase equality among successful rows with non-null original and mapped labels. This filter can admit whitespace-only original labels excluded from primary counts. No comparable rows gives null agreement. Show comparison size.

For N primary rows, k observed categories, pᵢ = nᵢ/N and target t, both versions compute the following.

| Measure | Formula and scope |
|---|---|
| Distribution | 100 pᵢ percent. Dominant domain is the first highest-count entry. |
| Shannon entropy and normalized diversity (NDDS) | H = −Σ pᵢ ln pᵢ. NDDS = 100 H/ln k for k > 1, else 0. |
| Herfindahl–Hirschman index and concentration | HHI = Σ pᵢ² on 0–1 scale. DCI = 100 HHI. Larger means more concentrated. |
| Target share and additions to strict dominance | T = 100 pₜ. Add max(0, largest other count − nₜ + 1), using 0 when no others exist. |

**Notebook only** (cell 2, lines 849–909) uses benchmark B = 100/k, gap T − B in percentage points, ratio T/B, target balance **max(0, 100(1 − abs(T − B)/B))** and distribution alignment **DDA = max(0, 100(1 − ½ Σ abs(pᵢ − 1/k)))**. Uniformity is over observed categories only. Single-category predictions yield NDDS 0, DCI 100, DDA 100 and balance 100. DDA is not rescaled to reach zero at maximal concentration for fixed finite k. An absent target cannot be selected. There is no combined grade.

Outputs under `/content/metric05_results/<safe_name>_<signature>/` include `run_metadata.json`, `metric05_checkpoint.csv`, `metric05_records.csv`, `metric05_domain_distribution.csv`, labelled `metric05_yama_comparison.csv`, `metric05_report.txt` and `metric05_outputs.zip`. Primary labels are derived on separate frames. Do not assume a primary_domain column in the exported all-row file.

### Separate experiments

- `metric_05_domain_representativeness.py` uses a Transformers zero-shot pipeline with `Horizon-Labs/multilingual-zeroshot-small`, seven descriptions matching the default topics, batch size 8 and target Cricket & Sports by default. Top predicted class drives target share = 100 × target predictions / nonempty texts. Optional topic comparison, per-class scores and distribution go to `outputs/metric_05_zero_shot_<domain>_*` CSV/JSON. No Yama primary-label logic.
- `metric_05_target_domain_scoring.py` uses SentenceTransformer `intfloat/multilingual-e5-base`, query-prefixed target description and passage-prefixed nonempty text, batch size 32. Coverage = 100 × fraction with cosine ≥ threshold (provisional 0.50). Writes `outputs/metric_05_target_domain_<domain>_{records.csv,report.json}`. A relevance threshold needs calibration.
- Both standalone alternatives accept CSV/Excel and preserve empty rows outside the scoring denominator. The [repository map](REPOSITORY_MAP.md) distinguishes supervised training, Yama experiments and historical clustering outputs. No evidence makes these interchangeable with the notebook.
