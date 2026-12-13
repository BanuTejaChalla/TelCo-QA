# TelCo-QA
### Telugu-English Code-Mixed Dataset Quality Evaluation Framework

TelCo-QA is a framework designed to evaluate the quality of Telugu-English code-mixed datasets across five dimensions: language and script usage, transliteration consistency, code-mix naturalness, annotation availability, and domain representativeness.

The framework provides individual metric reports to help identify dataset strengths, inconsistencies, and areas requiring improvement.

## Run the unified evaluation engine

From the repository root in PowerShell, use the [environment setup and validation guide](docs/INTEGRATION_VALIDATION.md). The first command runs the three local metrics. The second adds the isolated IndicLID worker and evaluates all existing topic labels.

```powershell
.\.venv\Scripts\python.exe -B main.py --metrics M04 M03 M02
.\.venv\Scripts\python.exe -B main.py --domain topic --target General --model-limit 32
```

Each call writes a new manifest and CSV reports under `outputs/runs/`. M01 and Yama inference default to the first 32 rows. M02 can require review. Use `--help` for column mappings, models and output options. The [Python interface](docs/ARCHITECTURE.md) returns the same manifest.

## Dashboard and Master Quality Score

From the repository root, launch the local dashboard in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

Select **Overview** to inspect an existing run. Use **Explore a copy** for saved assessments, then **Configure exploratory scoring** to change weights or domain objectives without rerunning metrics. Download the assessment JSON alongside the original run ZIP. In **New Evaluation**, configure research scoring before starting a run. Check inference scope before running model metrics.

The optional 0–100 MQS describes fit to a declared use case. [Default weights](config/metric_weights.json) are configurable design choices. A complete execution may still have a partial score. Pending reviews and missing evidence retain their weight. Partial assessments show a completion range and a null MQS. Provisional scores flag exploratory or limited evidence. An unavailable assessment gives reasons.

Pass `--scoring settings.json` or `--frozen-profile archived-profile.json` for a new scored run. To rescore an existing manifest without modifying it, use `python main.py --rescore path/to/manifest.json --scoring settings.json`. M05 needs an independent reference distribution or a target with an explicit minimum. See the [rubric and examples](docs/MASTER_SCORE_SPECIFICATION.md) and [validation results](docs/MQS_VALIDATION.md).

### Preview a dataset without scoring

Run `python main.py --input sample.csv --profile-only` to see text counts, duplicate rate and column suggestions without creating reports. Use `--text "Customer Message"` to select an exact header in CSV or Excel. Only text is required. Empty inputs and entirely blank text columns are rejected. See [dataset validation](docs/ARCHITECTURE.md#input-boundary) for how suggestions and duplicate counts work.

## Evaluation Metrics

| Metric | Name | Description |
|---|---|---|
| **01** | Language and Script Usage | Profiles language and script distribution using IndicLID, script detection, language identification coverage, confidence, and Unicode validation. |
| **02** | Transliteration Consistency | Identifies potential transliteration variations using character-level similarity, phonetic similarity, contextual similarity, and variation clustering. Evaluates consistency through approved variation clusters. |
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
- Filters likely English-word matches and groups approved transliteration variations.
- Calculates consistency using variation-cluster statistics.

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
| Master Quality Score | Optional engine, CLI and dashboard scoring |

## Future Development

- Validate scoring priorities and domain objectives against independent use cases.
- Improve automation, reproducibility, and evaluation efficiency.

---

**TelCo-QA — Evaluating the quality of Telugu-English code-mixed datasets.**
