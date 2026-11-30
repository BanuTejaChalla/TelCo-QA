# TelCo-QA
### Telugu-English Code-Mixed Dataset Quality Evaluation Framework

TelCo-QA is a framework designed to evaluate the quality of Telugu-English code-mixed datasets across five dimensions: language and script usage, transliteration consistency, code-mix naturalness, annotation availability, and domain representativeness.

The framework provides individual metric reports to help identify dataset strengths, inconsistencies, and areas requiring improvement.

## Evaluation Metrics

| Metric | Name | Description |
|---|---|---|
| **01** | Language and Script Usage | Profiles language and script distribution using IndicLID, script detection, language identification coverage, confidence, and Unicode validation. |
| **02** | Transliteration Consistency | Identifies potential transliteration variations using character-level similarity, phonetic similarity, contextual similarity, and variation clustering. Evaluates consistency through approved variation clusters. |
| **03** | Code-Mix Naturalness | Evaluates code-mixed text using language identification coverage, switching stability, script compatibility, repetition, and text structure. |
| **04** | Annotation Availability | Measures the completeness and availability of annotation-related columns and calculates record-level annotation coverage. |
| **05** | Domain Representativeness | Analyses domain distribution using Yama-Indic classification, domain diversity, concentration, distribution alignment, and target-domain representation. |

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
- Uses the Yama-Indic model to classify records into predefined domains.
- Supports both labelled and unlabelled datasets.
- Uses existing domain labels as the primary source when available, with Yama predictions retained for comparison.
- For unlabelled datasets, uses Yama-assigned labels to calculate domain distribution.

Key measurements include:
- Normalized Domain Diversity Score (NDDS)
- Herfindahl-Hirschman Index (HHI)
- Domain Concentration Index (DCI)
- Domain Distribution Alignment (DDA)
- Target Domain Balance Score

## Input Requirements

The metrics support CSV and Excel datasets, subject to the individual metric's requirements.

- **Text column:** Required for text-based analysis. Defaults to `text`.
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
- **Environment:** Jupyter Notebook / Google Colab

## Project Status

| Component | Status |
|---|---|
| Metric 01 — Language and Script Usage | Implemented |
| Metric 02 — Transliteration Consistency | Implemented |
| Metric 03 — Code-Mix Naturalness | Implemented |
| Metric 04 — Annotation Availability | Implemented |
| Metric 05 — Domain Representativeness | Implemented |
| Master Evaluation Engine | Pending |
| Unified Reporting | Pending |
| User Interface / Dashboard | Planned |

## Future Development

- Integrate all five metrics into a unified evaluation pipeline.
- Standardize metric input and output formats.
- Develop an overall dataset quality score and consolidated recommendations.
- Build an interactive dashboard for dataset uploads and report visualization.
- Improve automation, reproducibility, and evaluation efficiency.

---

**TelCo-QA — Evaluating the quality of Telugu-English code-mixed datasets.**