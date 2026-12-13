# TelCo-QA
### Telugu-English Code-Mixed Dataset Quality Evaluation Framework

TelCo-QA is a framework designed to evaluate the quality of Telugu-English code-mixed datasets across five dimensions: language and script usage, transliteration consistency, code-mix naturalness, annotation availability, and domain representativeness.

The framework provides individual metric reports to help identify dataset strengths, inconsistencies, and areas requiring improvement.

## Installation and startup

Use PowerShell from the repository root. On a new installation use the tested Python 3.14 core environment. Skip environment creation and installation on an already configured checkout.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dashboard.txt
```

The core packages support dataset loading, M03, M04, reviewed V1 and existing-label M05. For all five metrics on new vocabulary, also provision the local workers once.

1. Follow the [isolated IndicLID setup](docs/BASELINE_VALIDATION.md#reproduce-the-isolated-indiclid-setup) for Python 3.12, FTN and FTR. Keep the pinned FastText/NumPy pair in that environment.
2. For automatic M02, create the separate Python 3.12 CPU environment with `py -3.12 -m venv data/external/xlit-pilot/env`. Install the [pinned pilot packages and verified forward archive](docs/M02_V2_PILOT_RESULTS.md) under `data/external/xlit-pilot`. Its interpreter needs CPU Torch 2.8.0, NumPy 2.2.6 and psutil 7.0.0. The ZIP belongs at `data/external/xlit-pilot/indicxlit-en-indic-v1.0.zip`. Prior research samples and reviews are optional.
3. Only generated M05 labels need the [local Yama runtime and snapshot](docs/INTEGRATION_VALIDATION.md). Existing labels bypass that model. Missing model environments are reported per metric.

Start the configured application with `.\.venv\Scripts\python.exe -m streamlit run dashboard.py`. Use the local URL printed by Streamlit. Keep the terminal open during evaluation.

## Run the unified evaluation engine

From the repository root in PowerShell, use the [environment setup guide](docs/INTEGRATION_VALIDATION.md) and the [automatic M02 environment notes](docs/ARCHITECTURE.md#automatic-m02-and-resumption). The first command explicitly selects the reviewed baseline. The second uses automatic M02 and requests exploratory scoring with an equal domain reference.

```powershell
.\.venv\Scripts\python.exe -B main.py --metrics M04 M03 M02 --m02-version v1
.\.venv\Scripts\python.exe -B main.py --domain topic --uniform-reference --model-limit 32
```

Each call writes a new manifest and metric reports under `outputs/runs/`. M01, automatic M02 and generated M05 labels default to the first 32 rows. Set `--model-limit N` or explicitly request `--full`. Other metrics use all rows. Repeating a run reuses completed inference checkpoints.

**M02 modes.** Automatic (default) needs no review file. It estimates agreement only for supported families. Use `--m02-batch-size 32` to control inference batches. Choose `--m02-version v1` for reviewed pair entropy or `--m02-version v2` for experimental family review. The latter two accept `--review` with a bound CSV or JSON respectively. V2 decisions update M02 and Overview immediately and leave the original manifest unchanged.

## Dashboard and Master Quality Score

From the repository root, launch the local dashboard in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

In **New Evaluation**, upload CSV or Excel, map text and available annotations, choose label source and check inference scope. Under **MQS weights and M05 scoring objective**, explicitly choose a general-purpose uniform or custom reference, or a target and minimum. Uniform is an exploratory design choice. For CLI targets use e.g. `--domain topic --target General --target-minimum 0.4`. Leave an objective unset to retain its unresolved weight. Run the evaluation and inspect coverage alongside the score. Use **Overview → Explore a copy** to adjust weights without repeating metrics. Download the assessment alongside the original run ZIP.

### Scoring and interpretation

**Exploratory is the default.** The app includes finite, internally consistent automatic M02 agreement even at low coverage or when retrieval skipped candidates. It measures agreement among supported families only. Check the sampled rows, eligible Roman occurrences, predictions, unresolved links and skipped postings. Missed variants can inflate the estimate. A numerical exploratory MQS is always **provisional**. No supported family means no numerical M02 contribution.

**Research** requires selecting **Use a frozen research profile** before execution. Record the purpose, sampling and review plan, and save the canonical profile. For active M02 use V1 with complete pair review. Automatic and V2 family evidence remain unresolved in frozen assessments. Editing a copy creates an exploratory assessment and leaves the frozen evaluation unchanged.

For component scores on a 0–100 scale, MQS = Σ(weight × score) / Σ(weight) over applicable enabled metrics. [Default weights](config/metric_weights.json) are M01 10, M02 15, M03 30, M04 10 and M05 35. Zero disables a metric. Only a documented genuine exclusion removes applicable weight. Failed, missing, omitted or pending evidence retains its weight. When only some components are known, MQS stays null and the range shows known points through known points plus 100 times the unresolved weight fraction. No usable evidence means unavailable. These weights express design priorities. Implementation tests do not scientifically validate the score.

**Reproduce and export.** Preserve the original input, worksheet, column mappings, sample size, model versions, label source, objective and weights. Download the run ZIP and current MQS JSON separately under Export Reports. The JSON includes scoring mode and policy, profile, coverage, warnings and contributions. Older automatic evaluations can be opened in Overview and explored using saved measurements without inference. The ZIP stays historical. Keep reports, uploaded texts and model caches private. Batching bounds inference requests, while the full vocabulary graph and report still need memory. CPU inference on unfamiliar vocabulary can be slow.

Pass `--scoring settings.json` or `--frozen-profile archived-profile.json` for a new scored run. To rescore an existing manifest without modifying it, use `python main.py --rescore path/to/manifest.json --scoring settings.json`. M05 needs an independent reference distribution or a target with an explicit minimum. See the [rubric and examples](docs/MASTER_SCORE_SPECIFICATION.md) and [validation results](docs/MQS_VALIDATION.md).

### Preview a dataset without scoring

Run `python main.py --input sample.csv --profile-only` to see text counts, duplicate rate and column suggestions without creating reports. Use `--text "Customer Message"` to select an exact header in CSV or Excel. Only text is required. Empty inputs and entirely blank text columns are rejected. See [dataset validation](docs/ARCHITECTURE.md#input-boundary) for how suggestions and duplicate counts work.

## Evaluation Metrics

| Metric | Name | Description |
|---|---|---|
| **01** | Language and Script Usage | Profiles language and script distribution using IndicLID, script detection, language identification coverage, confidence, and Unicode validation. |
| **02** | Transliteration Consistency | Automatic conditional spelling agreement or an explicitly selected reviewed workflow. |
| **03** | Code-Mix Naturalness | Evaluates code-mixed text using language identification coverage, switching stability, script compatibility, repetition, and text structure. |
| **04** | Annotation Availability | Measures the completeness and availability of annotation-related columns and calculates record-level annotation coverage. |
| **05** | Domain Representativeness | Analyses domain distribution using existing labels or Yama-Indic classification, domain diversity, concentration, distribution alignment, and target-domain representation. |

## Metric Methodologies

### Metric 01 — Language and Script Usage
- Uses AI4Bharat IndicLID FTN and FTR models for language identification.
- Analyses script-consistent text segments rather than treating sentence-level predictions as individual token predictions.
- Profiles language distribution, script distribution, token lengths, and Unicode validity.
- Reports descriptive measures separately instead of combining them into an unverified accuracy score.

### Metric 02 — Transliteration Consistency
- Discovers potential spelling variations among Romanized Telugu words.
- Uses character n-gram, edit-distance, phonetic, and contextual similarity.
- Automatic M02 combines token-language evidence with IndicXlit predictions and complete-link families. It scores distinct-occurrence agreement only for supported multi-spelling families. V1 retains reviewed entropy and V2 supports interactive family review.

### Metric 03 — Code-Mix Naturalness
Evaluates five components:
1. Language Identification Coverage
2. Switching Stability
3. Script Compatibility
4. Repetition
5. Text Structure

The component measurements are combined to produce an overall naturalness score and quality tier.

### Metric 04 — Annotation Availability
- Automatically detects annotation-related columns using column-name patterns.
- Excludes annotation metadata fields that do not contain actual labels.
- Calculates column-wise availability and record-level completeness.
- Assigns High, Medium, and Low quality tiers.

**Note:** This metric measures annotation availability, not annotation correctness or inter-annotator reliability.

### Metric 05 — Domain Representativeness
- `--metrics M05 --domain-mode existing --domain topic` counts every nonblank label without loading a model. Any category names are accepted.
- `--metrics M05 --domain-mode yama --model-limit 32` generates separate predictions even if a domain column exists. Without an explicit mode, supplying `--domain` selects existing labels and omitting it selects Yama.
- Add `--target General` for target measures when General is available. Otherwise omit the target for general statistics. See [the Python API](docs/ARCHITECTURE.md) for switching targets without repeating inference.
- Uniform coverage can suit a broad corpus. A specialist corpus may intentionally concentrate on one domain.

Key measurements include:
- Normalized Domain Diversity Score (NDDS)
- Herfindahl-Hirschman Index (HHI)
- Domain Concentration Index (DCI)
- Domain Distribution Alignment (DDA)
- Target Domain Balance Score

## Input Requirements

The metrics support CSV and Excel datasets, subject to the individual metric's requirements.

- **Text column:** Required for every run. The loader prefers `text` unless you supply an exact header with `--text`.
- **Record ID:** Optional. Defaults to `id` where supported.
- **Script column:** Optional for Metric 01.
- **Annotation columns:** Automatically detected by Metric 04.
- **Domain-label column:** Optional for Metric 05.

Column names can be adjusted in the respective metric configurations.

## Technologies Used

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **NLP and Language Identification:** IndicLID, FastText
- **Transliteration Analysis:** Character n-grams, edit distance, phonetic and contextual similarity
- **Domain Classification:** Yama-Indic
- **Machine Learning:** Scikit-learn
- **Environment:** Local Python CLI, API and Streamlit dashboard, with reference notebooks

## Project Status

| Component | Status |
|---|---|
| Metric 01 — Language and Script Usage | Implemented |
| Metric 02 — Transliteration Consistency | Implemented |
| Metric 03 — Code-Mix Naturalness | Implemented |
| Metric 04 — Annotation Availability | Implemented |
| Metric 05 — Domain Representativeness | Implemented |
| Master Evaluation Engine | Implemented |
| Unified Reporting | JSON and CSV |
| User Interface / Dashboard | Streamlit |
| Master Quality Score | Exploratory by default, frozen research available |

See the [release checks](docs/IMPLEMENTATION_PLAN.md#release-validation) for the tested scope and limitations.

---

**TelCo-QA — Evaluating the quality of Telugu-English code-mixed datasets.**
