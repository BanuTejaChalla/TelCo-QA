# TelCo-QA

### Telugu-English Code-Mixed Dataset Quality Evaluation Framework

TelCo-QA is a comprehensive dataset quality evaluation framework designed to assess Telugu-English code-mixed datasets across five quality dimensions. It combines linguistic analysis, transliteration modelling, statistical evaluation and annotation assessment into a unified evaluation engine with an interactive dashboard.

The framework supports previously unseen datasets, automatic evaluation, configurable metric weights, domain-specific assessment and a consolidated Master Quality Score (MQS).

---

## Table of Contents

1. Overview
2. Key Features
3. System Requirements
4. Installation
5. Running the Application
6. Dataset Requirements
7. Evaluation Workflow
8. Quality Evaluation Metrics
9. Master Quality Score
10. Evaluation Modes
11. Command-Line Interface
12. Reports and Visualizations
13. Performance and Caching
14. Project Structure
15. Testing and Validation
16. Troubleshooting
17. Limitations
18. Technologies Used
19. References
20. Project Status

---

## 1. Overview

Code-mixed datasets frequently contain inconsistencies in language usage, script representation, Romanized spellings, annotation completeness and domain distribution. These inconsistencies can affect their suitability for downstream Natural Language Processing (NLP) applications.

TelCo-QA provides a systematic framework for identifying and quantifying these characteristics through five complementary evaluation metrics.

The framework is intended for:

- NLP researchers.
- Dataset developers and annotators.
- Machine learning practitioners.
- Telugu-English language technology researchers.
- Researchers investigating multilingual and code-mixed datasets.

TelCo-QA evaluates dataset quality characteristics rather than directly predicting downstream model performance.

---

## 2. Key Features

- Automatic evaluation of Telugu-English code-mixed datasets.
- Support for CSV and Excel files.
- Automatic column detection and manual column mapping.
- Five independent quality evaluation metrics.
- Unified evaluation engine.
- Interactive Streamlit dashboard.
- Configurable Master Quality Score.
- Adjustable metric weights.
- Automatic transliteration consistency analysis.
- Optional human-reviewed transliteration evaluation.
- Existing-label and model-generated domain classification.
- Custom domain reference distributions.
- Target-domain evaluation.
- Sampled and full-dataset evaluation.
- Persistent model inference caching.
- Checkpoint recovery.
- Exploratory and research scoring modes.
- Historical evaluation management.
- Downloadable JSON and CSV reports.
- Consolidated Windows installation script.

---

## 3. System Requirements

### Recommended Hardware

| Component | Recommendation |
|---|---|
| Processor | Intel Core i5 / AMD Ryzen 5 or equivalent |
| RAM | 16 GB or higher |
| Storage | Sufficient free space for Python environments, model weights and reports |
| GPU | Not required |
| Internet | Required during initial installation and model downloads |

The framework supports CPU-based inference. Evaluation time depends on dataset size, vocabulary diversity, selected metrics and previously cached predictions.

### Software Requirements

Install the following before proceeding:

- Windows 10 or Windows 11.
- Python 3.14, 64-bit.
- Python 3.12, 64-bit.
- Python Launcher for Windows.
- Git.
- PowerShell.
- curl, normally included with modern Windows installations.

Official download links:

- Python: https://www.python.org/downloads/
- Git: https://git-scm.com/downloads
- Visual Studio Code (optional): https://code.visualstudio.com/

Both Python versions are required because certain language models depend on isolated environments with different package versions.

Verify the installations using PowerShell:

```powershell
py -3.14 --version
py -3.12 --version
git --version
curl.exe --version
```

---

## 4. Installation

### Step 1 — Clone the Repository

Open PowerShell and execute:

```powershell
git clone https://github.com/BanuTejaChalla/TelCo-QA.git
cd TelCo-QA
```

### Step 2 — Run the Consolidated Installer

The repository includes a consolidated installation script named `setup.ps1`.

Execute:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

The script is designed to automatically:

1. Create the main Python virtual environment.
2. Install the core project dependencies.
3. Install historical machine learning and notebook dependencies.
4. Install Streamlit and Plotly.
5. Configure the isolated IndicLID environment.
6. Download the IndicLID FTN and FTR models.
7. Configure the isolated IndicXlit environment.
8. Download the IndicXlit model archive.
9. Install the Yama-Indic inference dependencies.
10. Download the required Yama-Indic model snapshot.
11. Verify downloaded IndicLID and IndicXlit model checksums.
12. Check installed package dependencies.

The installation may take considerable time depending on internet speed and model download sizes.

Do not close PowerShell while installation is in progress.

### Environment Configuration

The installer maintains separate environments to avoid dependency conflicts.

| Environment | Python | Purpose |
|---|---|---|
| `.venv` | 3.14 | Main engine, dashboard, historical implementations and Yama-Indic |
| `data/external/indic-venv` | 3.12 | IndicLID and FastText |
| `data/external/xlit-pilot/env` | 3.12 | IndicXlit and CPU-based PyTorch inference |

Do not manually combine these environments.

### Manual Installation

If the consolidated installer encounters an error, the main application dependencies can be installed separately:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dashboard.txt
```

This installs the core application and dashboard dependencies only. The neural model environments must still be configured for complete automatic evaluation.

Refer to the following documentation for individual model installation:

- [IndicLID Setup](docs/BASELINE_VALIDATION.md)
- [IndicXlit Setup](docs/M02_V2_PILOT_RESULTS.md)
- [Yama-Indic Setup](docs/INTEGRATION_VALIDATION.md)

**Installation verification note:** The individual runtime environments have been tested during development. The consolidated installer has not yet been independently validated through a complete installation on a fresh Windows computer.

---

## 5. Running the Application

After installation, navigate to the repository root and execute:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

Streamlit will display a local application URL, typically:

```text
http://localhost:8501
```

Open the displayed URL in a web browser.

Keep the PowerShell terminal running while using the application.

To stop the application, press:

```text
Ctrl + C
```

The installation script does not need to be executed every time the application is launched.

---

## 6. Dataset Requirements

### Supported File Formats

- CSV (`.csv`)
- Excel (`.xlsx`)
- Legacy Excel (`.xls`), subject to reader compatibility.

### Dataset Structure

Only a text column containing the dataset records is mandatory.

Additional columns are optional and may improve the available evaluation capabilities.

| Column | Requirement | Purpose |
|---|---|---|
| Text | Mandatory | Contains code-mixed text |
| ID | Optional | Record identification |
| Sentiment | Optional | Annotation availability |
| Topic | Optional | Domain evaluation and annotation availability |
| Script | Optional | Script-related information |
| Source | Optional | Dataset metadata |
| Other annotations | Optional | Annotation availability |

### Example Dataset

| id | text | sentiment | topic |
|---|---|---|---|
| 1 | Ee movie chala bagundi | Positive | Entertainment |
| 2 | Naku internet connection problem undi | Negative | Telecommunications |
| 3 | Cricket match chala interesting ga undi | Positive | Sports |
| 4 | ఈ service చాలా బాగుంది | Positive | General |
| 5 | Exam preparation ela undi | Neutral | Education |

Column names do not need to exactly match the example. Users can manually map their dataset columns through the dashboard.

Datasets without existing sentiment, topic or other annotation columns can also be evaluated.

The framework preserves the original records, including duplicates and missing values, for evaluation and reporting.

---

## 7. Evaluation Workflow

### Step 1 — Upload Dataset

Navigate to **New Evaluation** and upload a CSV or Excel dataset.

### Step 2 — Configure Dataset Columns

Select the text column and map any available:

- Record identifiers.
- Script columns.
- Annotation columns.
- Domain or topic columns.

Review the detected dataset characteristics.

### Step 3 — Select Evaluation Metrics

Select all five metrics for a comprehensive evaluation or choose individual metrics for targeted analysis.

### Step 4 — Configure Transliteration Evaluation

Select the **Automatic** M02 method for evaluation without mandatory manual review.

Reviewed V1 and experimental V2 methods remain available for specialized research workflows.

### Step 5 — Configure Domain Evaluation

Select one of the available domain-label sources:

**Existing labels:** Uses the domain or topic labels already present in the dataset.

**Generated labels:** Uses Yama-Indic to classify records when existing domain labels are unavailable or when model-generated labels are preferred.

Configure the desired domain evaluation objective:

- Uniform reference distribution.
- Custom reference distribution.
- Target domain with a minimum desired representation.

### Step 6 — Configure Evaluation Scope

Choose sampled or full-dataset model inference.

For an initial evaluation, a small sample is recommended to verify that the models and environments are functioning correctly.

Increase the sample size when greater coverage is required.

Sampled evaluations use the first configured number of records in dataset order. They are not automatically randomized or statistically representative.

### Step 7 — Configure MQS

Select the evaluation mode and adjust metric weights if required.

Exploratory scoring is the default.

### Step 8 — Run Evaluation

Start the evaluation and monitor the displayed progress.

Individual metrics may require different processing times.

### Step 9 — Review Results

Navigate through the metric-specific pages to inspect:

- Individual quality scores.
- Statistical measurements.
- Model prediction coverage.
- Detected inconsistencies.
- Domain distributions.
- Evaluation warnings.
- Master Quality Score.

### Step 10 — Export Reports

Use the Export Reports section to download the evaluation outputs and current MQS assessment.

---

## 8. Quality Evaluation Metrics

TelCo-QA evaluates datasets across five complementary quality dimensions.

| ID | Metric | Default Weight |
|---|---|---:|
| M01 | Language and Script Usage | 10% |
| M02 | Transliteration Consistency | 15% |
| M03 | Code-Mix Naturalness | 30% |
| M04 | Annotation Availability | 10% |
| M05 | Domain Representativeness | 35% |

### M01 — Language and Script Usage

Evaluates the linguistic and script characteristics of the dataset using AI4Bharat IndicLID.

The metric analyzes:

- Telugu and English language representation.
- Native Telugu script usage.
- Romanized text usage.
- Mixed-script records.
- Language identification coverage.
- Unicode validity.
- Language prediction confidence.

IndicLID FTN and FTR models are used for language identification on script-consistent text segments.

The MQS component combines Telugu-English language compatibility, supported script usage and Unicode validity through a geometric mean.

Language prediction confidence is reported separately and is not directly interpreted as dataset quality.

### M02 — Transliteration Consistency

Evaluates consistency among different Romanized spellings associated with the same underlying Telugu word.

For example:

```text
bagundi
baagundi
bagundhi
```

These spellings may represent variations of the same Telugu expression.

The automatic implementation combines:

- Character n-gram similarity.
- Edit-distance similarity.
- Phonetic similarity.
- Contextual similarity.
- Token-language evidence.
- IndicXlit transliteration predictions.
- Spelling-family construction.

Automatic M02 calculates distinct-occurrence spelling agreement among supported multi-spelling families.

Three evaluation methods are available:

| Method | Description |
|---|---|
| Automatic | Conditional spelling agreement without mandatory manual review |
| Reviewed V1 | Human-reviewed variation clusters and entropy-based consistency |
| Experimental V2 | Model-assisted spelling-family review |

Automatic M02 is the default.

Its score represents agreement among discovered and supported spelling families, rather than guaranteed consistency across the entire dataset.

Evidence coverage and unresolved relationships are reported alongside the score.

### M03 — Code-Mix Naturalness

Evaluates structural and linguistic characteristics associated with natural code-mixed text.

The metric considers five components:

1. Language Identification Coverage.
2. Switching Stability.
3. Script Compatibility.
4. Repetition.
5. Text Structure.

These components are combined into an overall naturalness score and corresponding quality tier.

M03 is a heuristic assessment and should not be interpreted as a direct measurement of human linguistic fluency.

### M04 — Annotation Availability

Measures the availability and completeness of dataset annotations.

The metric analyzes:

- Available annotation columns.
- Missing annotation values.
- Column-wise annotation coverage.
- Record-level annotation completeness.
- Overall annotation availability.

When annotation columns are present, their completeness contributes to the score.

When no applicable annotation columns exist, M04 may remain unavailable or be explicitly excluded for an intentionally annotation-free evaluation.

M04 measures annotation availability, not annotation correctness or inter-annotator agreement.

### M05 — Domain Representativeness

Evaluates the distribution and representation of domains within a dataset.

Domain labels can be obtained from:

- Existing dataset annotations.
- Yama-Indic model-generated predictions.

The metric provides the following measurements:

| Measurement | Purpose |
|---|---|
| NDDS | Normalized Domain Diversity Score |
| HHI | Herfindahl-Hirschman Index |
| DCI | Domain Concentration Index |
| DDA | Domain Distribution Alignment |
| Target Domain Balance | Descriptive target-domain representation |
| Target Attainment | Representation relative to a configured minimum |

The M05 MQS component evaluates the dataset against an explicitly selected reference distribution or target-domain objective.

A general-purpose dataset may benefit from broad domain coverage, while a specialized dataset may intentionally concentrate on one domain.

Consequently, domain diversity alone is not treated as a universally applicable measure of quality.

---

## 9. Master Quality Score

The Master Quality Score combines the five metric components into a configurable weighted assessment.

For applicable metrics with usable numerical scores:

```text
MQS = Σ(wᵢ × sᵢ) / Σ(wᵢ)
```

Where:

- `wᵢ` represents the weight assigned to metric i.
- `sᵢ` represents the metric score on a 0–100 scale.

### Default Weight Distribution

| Metric | Weight |
|---|---:|
| M01 — Language and Script Usage | 10% |
| M02 — Transliteration Consistency | 15% |
| M03 — Code-Mix Naturalness | 30% |
| M04 — Annotation Availability | 10% |
| M05 — Domain Representativeness | 35% |
| Total | 100% |

### Illustrative Calculation

The following values are hypothetical and demonstrate the calculation only.

| Metric | Score | Weight | Contribution |
|---|---:|---:|---:|
| M01 | 95 | 10% | 9.50 |
| M02 | 70 | 15% | 10.50 |
| M03 | 85 | 30% | 25.50 |
| M04 | 100 | 10% | 10.00 |
| M05 | 90 | 35% | 31.50 |
| **MQS** | | **100%** | **87.00** |

### Dynamic Weight Adjustment

Users can modify the metric weights through the dashboard.

Changing weights recalculates the MQS using existing metric measurements without repeating model inference.

A zero weight disables the corresponding metric's contribution.

### Missing or Unresolved Metrics

When a required metric does not produce a usable numerical result, the framework does not fabricate a score or silently redistribute its weight.

Instead, it reports:

- Known weighted contributions.
- Resolved weight coverage.
- Unresolved metrics.
- Possible completion range.

The completion range represents the possible weighted score if unresolved components were to receive values between 0 and 100. It is not a statistical confidence interval.

Weights are redistributed only for documented, genuine exclusions.

The default weights represent configurable framework design priorities and have not been empirically established as universally optimal.

---

## 10. Evaluation Modes

### Exploratory Mode — Default

Designed for practical dataset inspection and automatic evaluation.

Features include:

- Automatic M02 evaluation.
- No mandatory transliteration review.
- Adjustable metric weights.
- Configurable domain objectives.
- Numerical MQS when all applicable metrics provide usable scores.
- Explicit evidence coverage and methodological warnings.

Automatic M02 conditional agreement can contribute even when evidence coverage is low.

All numerical exploratory MQS results are labelled provisional.

### Research Mode

Designed for stricter, reproducible assessments.

Features include:

- Frozen evaluation profiles.
- Predeclared metric weights.
- Explicit sampling and domain objectives.
- Strict evidence requirements.
- Reviewed V1 transliteration evidence for active M02 contributions.
- Preservation of original evaluation configurations.

Automatic and experimental V2 transliteration evidence remain unresolved for research-mode MQS.

| Feature | Exploratory | Research |
|---|---|---|
| Default mode | Yes | No |
| Automatic M02 contribution | Supported | Withheld |
| Manual transliteration review | Optional | Required for active M02 |
| Editable weights | Yes | Frozen before evaluation |
| Low-coverage evidence | Included with warnings | Subject to strict safeguards |
| Numerical MQS | Provisional | Subject to protocol completion |

Research mode provides stricter evaluation controls but does not independently establish scientific validity.

---

## 11. Command-Line Interface

The framework can also be executed without the dashboard.

Run all commands from the repository root.

### View Available Arguments

```powershell
.\.venv\Scripts\python.exe main.py --help
```

### Preview a Dataset

```powershell
.\.venv\Scripts\python.exe main.py --input "dataset.csv" --profile-only
```

### Evaluate a Custom Dataset

```powershell
.\.venv\Scripts\python.exe main.py --input "dataset.csv" --text "text" --uniform-reference --model-limit 32
```

### Evaluate Individual Metrics

```powershell
.\.venv\Scripts\python.exe main.py --input "dataset.csv" --metrics M03 M04
```

### Evaluate Automatic Transliteration Consistency

```powershell
.\.venv\Scripts\python.exe main.py --input "dataset.csv" --metrics M02 --m02-version auto --model-limit 32
```

### Evaluate Existing Domain Labels

```powershell
.\.venv\Scripts\python.exe main.py --input "dataset.csv" --metrics M05 --domain-mode existing --domain topic --uniform-reference
```

### Evaluate Model-Generated Domains

```powershell
.\.venv\Scripts\python.exe main.py --input "dataset.csv" --metrics M05 --domain-mode yama --uniform-reference --model-limit 32
```

### Evaluate a Target Domain

```powershell
.\.venv\Scripts\python.exe main.py --input "dataset.csv" --domain topic --target General --target-minimum 0.4
```

### Full-Dataset Evaluation

```powershell
.\.venv\Scripts\python.exe main.py --input "dataset.csv" --uniform-reference --full
```

Full-dataset neural inference may require considerable processing time.

### Rescore an Existing Evaluation

```powershell
.\.venv\Scripts\python.exe main.py --rescore "path/to/manifest.json" --scoring "settings.json"
```

Rescoring uses existing evaluation measurements and preserves the original manifest.

Refer to `main.py --help` for the complete list of supported arguments.

---

## 12. Reports and Visualizations

The Streamlit dashboard provides dedicated interfaces for:

- Overview.
- New Evaluation.
- Language and Script Usage.
- Transliteration Consistency.
- Code-Mix Naturalness.
- Annotation Availability.
- Domain Representativeness.
- Run History.
- Export Reports.

Depending on the selected metrics, the framework generates:

- Individual metric scores.
- Master Quality Score.
- Weighted metric contributions.
- Language and script distributions.
- Transliteration evidence and spelling families.
- Annotation coverage statistics.
- Domain distributions.
- Record-level evaluation results.
- Model inference coverage.
- Evaluation warnings.

### Report Storage

Evaluation outputs are stored under:

```text
outputs/runs/
```

Each evaluation receives a separate run directory containing its manifest and associated metric reports.

Users can export the original evaluation as a ZIP archive and download the current MQS assessment separately as JSON.

Historical evaluation manifests are preserved when users explore alternative scoring configurations.

---

## 13. Performance and Caching

TelCo-QA uses persistent inference caching to reduce repeated computation.

Previously generated model predictions can be reused when compatible inference configurations are used.

| Evaluation Scenario | Expected Behaviour |
|---|---|
| First evaluation | New model predictions may be required |
| Repeated evaluation | Compatible cached predictions are reused |
| Larger sample | Additional uncached inputs require inference |
| Different dataset | Compatible overlapping predictions may be reused |
| Weight adjustment | No new model inference |
| M05 target adjustment | Existing domain distributions can be rescored |

### IndicXlit Processing

Automatic transliteration analysis can be computationally expensive because it processes unique vocabulary and constructs candidate spelling relationships.

The vocabulary batch size controls the number of vocabulary items submitted in each inference batch. It does not limit the total vocabulary evaluated.

Larger batches do not necessarily improve performance and may increase memory usage.

### Recommended Usage

- Begin with a small sampled evaluation.
- Increase the sample size when necessary.
- Preserve inference caches between evaluations.
- Use individual metric evaluation for targeted analysis.
- Use existing domain labels when appropriate.
- Avoid unnecessary full-dataset inference.

Full-dataset evaluation time cannot be guaranteed because vocabulary size and model workloads vary considerably between datasets.

---

## 14. Project Structure

```text
TelCo-QA/
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── reviews/
│   └── external/
│
├── docs/
├── experiments/
├── notebooks/
├── outputs/
├── scripts/
├── Screenshots/
│
├── src/
│   ├── metrics/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── engine.py
│   ├── models.py
│   ├── indic_worker.py
│   ├── master_score.py
│   ├── m02_evidence.py
│   ├── m02_protocol.py
│   └── m02_v2.py
│
├── tests/
│
├── ui/
│   ├── evaluation.py
│   ├── overview.py
│   ├── details.py
│   ├── scoring.py
│   ├── family_review.py
│   └── report_loader.py
│
├── config/
│   └── metric_weights.json
│
├── .streamlit/
├── .gitignore
├── AGENTS.md
├── main.py
├── dashboard.py
├── requirements.txt
├── requirements-dashboard.txt
├── setup.ps1
└── README.md
```

The `data/external/` directory contains locally installed model environments and model artifacts. It is populated during installation and is not intended to be committed to Git.

Historical implementations, notebooks and experimental scripts are retained for reference and reproducibility.

---

## 15. Testing and Validation

The final implementation was evaluated through automated regression tests covering:

- Dataset loading.
- CSV and Excel compatibility.
- Metric integration.
- Automatic transliteration evaluation.
- Reviewed transliteration workflows.
- Exploratory scoring.
- Research scoring safeguards.
- Dynamic metric weights.
- Model inference caching.
- Checkpoint recovery.
- Dashboard functionality.
- Report export.
- Historical report preservation.

### Final Release Regression Results

| Parameter | Result |
|---|---:|
| Tests passed | 94 |
| Failures | 0 |
| Skipped within selected suite | 0 |
| Deliberately deselected expensive tests | 4 |
| Pytest warnings | 0 |

To run the project's default test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The default suite may differ from the focused final-release regression selection. Some tests require optional model environments or external artifacts.

### Reproducibility

For reproducible evaluation, preserve:

- Original dataset.
- Selected worksheet.
- Column mappings.
- Evaluation scope.
- Model versions.
- Metric versions.
- Domain-label source.
- Domain reference or target.
- Metric weights.
- Evaluation mode.
- Review artifacts, where applicable.

See the [Implementation Plan](docs/IMPLEMENTATION_PLAN.md) and [Master Score Specification](docs/MASTER_SCORE_SPECIFICATION.md) for detailed validation information.

Software regression testing establishes implementation behaviour. It does not establish scientific accuracy or downstream NLP effectiveness.

---

## 16. Troubleshooting

### Python Version Not Found

If the installer reports that Python 3.12 or Python 3.14 is unavailable, install the missing version and verify:

```powershell
py -3.12 --version
py -3.14 --version
```

### PowerShell Execution Policy Error

Run the installer using:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

This applies the execution-policy override to the launched PowerShell process.

### Streamlit Not Found

Ensure the main environment is being used:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
```

Restart the dashboard.

### IndicLID Model Not Found

Verify that the model files and isolated environment exist under:

```text
data/external/indiclid-v1/
data/external/indic-venv/
```

Refer to the IndicLID setup documentation if required.

### IndicXlit Model Not Found

Verify that the following paths exist:

```text
data/external/xlit-pilot/env/
data/external/xlit-pilot/indicxlit-en-indic-v1.0.zip
```

### Yama-Indic Model Not Found

Ensure the required model snapshot has been downloaded successfully.

Alternatively, use existing domain labels if the dataset contains a suitable domain column.

### Evaluation Takes Too Long

Neural inference on unfamiliar vocabulary may take considerable time on CPU-based systems.

Check the progress indicator and system resource usage.

For subsequent evaluations:

- Use a smaller sample.
- Preserve existing inference caches.
- Reduce vocabulary batch size if memory usage becomes excessive.
- Evaluate individual metrics when appropriate.

### MQS Displays Partial or Unavailable

Check whether:

- All required metrics were selected.
- All applicable metrics produced numerical results.
- M02 discovered supported spelling families.
- M05 has a configured reference distribution or target.
- Research-mode evidence requirements are satisfied.
- Missing annotation columns require a documented exclusion.

The framework does not assign fabricated scores to unresolved metrics.

### Dependency Installation Error

Check the error message, Python version and environment configuration.

Use the individual setup documentation if the consolidated installer fails.

Avoid installing incompatible FastText, NumPy or PyTorch versions into the wrong environment.

---

## 17. Limitations

TelCo-QA is subject to the following methodological and computational limitations:

1. The framework primarily targets Telugu-English code-mixed datasets.
2. Automatic language identification may produce incorrect or uncertain predictions.
3. Automatic transliteration agreement is conditional on discovered spelling families.
4. Low transliteration evidence coverage can produce unrepresentative consistency estimates.
5. Candidate retrieval may omit potential spelling relationships.
6. Code-mix naturalness is evaluated using heuristic characteristics rather than direct human judgments.
7. Annotation availability does not establish annotation correctness.
8. Model-generated domain labels may contain classification errors.
9. Domain representativeness depends on the selected reference distribution or target.
10. Sampled inference may not represent the complete dataset.
11. Default metric weights have not been empirically established as universally optimal.
12. Full-dataset neural inference can be computationally expensive.
13. The relationship between MQS and downstream NLP model performance requires further scientific validation.
14. The consolidated Windows installer requires fresh-installation verification.

These limitations should be considered when interpreting evaluation results.

---

## 18. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Spreadsheet Processing | OpenPyXL, xlrd |
| Language Identification | IndicLID, FastText |
| Transliteration | IndicXlit |
| Domain Classification | Yama-Indic |
| Deep Learning | PyTorch, Transformers |
| Machine Learning | Scikit-learn |
| Text Similarity | RapidFuzz |
| Lexical Analysis | Wordfreq, Regex |
| Historical ML Analysis | Cleanlab, Joblib, Sentence Transformers |
| Model Distribution | Hugging Face Hub |
| Dashboard | Streamlit |
| Visualization | Plotly, Matplotlib, Seaborn |
| Research Notebooks | Jupyter |
| Testing | Pytest |
| Version Control | Git, GitHub |

---

## 19. References and Documentation

### External Models and Libraries

- AI4Bharat IndicLID: https://github.com/AI4Bharat/IndicLID
- AI4Bharat IndicXlit: https://github.com/AI4Bharat/IndicXlit
- Yama-Indic: https://huggingface.co/LatentAILabs/yama-indic
- PyTorch: https://pytorch.org/
- Streamlit: https://streamlit.io/
- Scikit-learn: https://scikit-learn.org/
- Hugging Face: https://huggingface.co/

### Internal Technical Documentation

- [Project Context](docs/PROJECT_CONTEXT.md)
- [Repository Map](docs/REPOSITORY_MAP.md)
- [Metric Specifications](docs/METRIC_SPECIFICATIONS.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [Implementation Plan](docs/IMPLEMENTATION_PLAN.md)
- [Baseline Validation](docs/BASELINE_VALIDATION.md)
- [Integration Validation](docs/INTEGRATION_VALIDATION.md)
- [Master Score Specification](docs/MASTER_SCORE_SPECIFICATION.md)
- [MQS Validation](docs/MQS_VALIDATION.md)
- [IndicXlit Pilot Results](docs/M02_V2_PILOT_RESULTS.md)
- [M02 Independent Validation](docs/M02_V2_INDEPENDENT_VALIDATION.md)

External models and libraries remain subject to their respective licenses and usage conditions.

---

## 20. Project Status

| Component | Status |
|---|---|
| Language and Script Usage | Implemented |
| Transliteration Consistency | Implemented |
| Code-Mix Naturalness | Implemented |
| Annotation Availability | Implemented |
| Domain Representativeness | Implemented |
| Unified Evaluation Engine | Implemented |
| Streamlit Dashboard | Implemented |
| Master Quality Score | Implemented |
| Automatic Evaluation | Implemented |
| Exploratory Scoring | Implemented |
| Research Scoring | Implemented |
| Dynamic Metric Weights | Implemented |
| Persistent Inference Caching | Implemented |
| Report Generation and Export | Implemented |
| Historical Evaluation Management | Implemented |
| Consolidated Installation Script | Provided |
| Automated Regression Validation | Completed within tested scope |
| Scientific Validation | Limited; further empirical validation required |

The TelCo-QA framework is implementation-complete within its defined functional scope.

---

**TelCo-QA**

*Evaluating the quality of Telugu-English code-mixed datasets through a unified, configurable and reproducible assessment framework.*
