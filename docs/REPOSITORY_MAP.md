# Repository map and inspection ledger

Snapshot `933b196` on 2026-12-12. The ledger accounts for **122 tracked files and 10 ignored local report/review files** before this documentation change. See [project context](PROJECT_CONTEXT.md) for input profiles and [specifications](METRIC_SPECIFICATIONS.md) for the scoring paths.

## How to navigate

- Root `main.py` uses `src/data_loader.py` and `src/preprocessing.py`. The package initializers have no orchestration logic. README describes intended methods. Requirements and ignore rules describe only part of the actual runtime and artifact inventory.
- `src/metrics/metric_01_language_script.py` and `notebooks/Metric1.ipynb` implement different versions. `metric_03_naturalness.py` is standalone. `metric_04_annotation_availability.py` and `notebooks/Metric4.ipynb` share the availability core. M05's notebook and final Python export diverge. The numbered scripts are independent entry points.
- `scripts/fetch_dakshina_te.py` uses HTTP ranges to list or retrieve Telugu archive members. No dependency on a Dakshina download was identified in the five scoring paths.

### M02 research and human review

Under `src/metrics/`, these are related tools with hardcoded paths. They do not constitute one automated pipeline.

| Files (Python stems) | Role and data movement |
|---|---|
| metric_02_transliteration | Inspect frequent words, variants, contexts and flagged pairs on preprocessed data. Selects Romanized/code-mixed rows and references the unsuffixed issue report. |
| transliteration_training_data, annotate_transliteration | Generate candidate pairs using frequencies, normalization, similarity and context. Batch creator reads batches 01–03 and targets 04. |
| discover_all_transliteration_candidates, prepare_master_transliteration_review | Broader rule-based discovery and review preparation. Inspect all/new candidates and master review separately from hybrid candidates. |
| prepare_transliteration_training_data | Combines batches 01–07, normalizes and validates labels, separates training, controls and review data. Saved annotations_all has 170 rows, ML training 117 and English controls 53. |
| apply_transliteration_manual_review | Applies pair decisions and writes reviewed data and audit records. Four saved decision rows. |
| transliteration_features, analyze_transliteration_features | RapidFuzz and word-form features from reviewed training data. The comparison script uses the unsuffixed feature dataset. |
| analyze_transliteration_groups, check_transliteration_folds | Group related pairs, summarize group composition and check grouped splits. Reviewed summary has 30 groups. |
| train_transliteration_models, detect_transliteration_label_issues | Three-fold StratifiedGroupKFold evaluation of logistic regression, SVC and random forest. Reviewed out-of-fold data has 351 predictions. Cleanlab uses logistic regression probabilities to flag labels. |
| metric_02_consistency_score, metric_02_transliteration_score | Separate endpoints. The former consumes annotations_all. The latter consumes current candidates and an optional reviewed file in its own output directory. Neither requires the trained classifiers. |

### M05 alternatives and outputs

- `domain_identification_yama.py` searches root `data/raw` for one TelCo file. Both workbooks match, triggering its ambiguity error. It uses batches of 32 and a different taxonomy. Its output root resolves under `src/data/processed`. The existing 480-row CSV is insufficient evidence of a full run.
- `train_domain_classifier.py` uses grouped splitting by normalized text, word 1–2 and character 3–5 gram TF-IDF plus logistic regression for topic. The classifier folder contains a serialized model, evaluation report, confusion matrix and 1,428 test predictions. `test_domain_classifier.py` and `test_yama_domain.py` are manual demos with main guards, not assertion suites.
- `metric_05_domain_representativeness.py` is zero-shot classification. `metric_05_target_domain_scoring.py` is E5 relevance. Historical V1, V2 and V2.1 discovery reports describe clustering. No corresponding standalone discovery implementation was located in the inspected Python sources. A filename match does not prove lineage.
- `outputs/metric_04/` contains historical schemas and Yama verification artifacts. `outputs/metric_04_annotation_availability/` holds the local current-format reports. The ignored `outputs/metric_02/` contains review input as well as generated reports. Git ignore rules do not remove tracked files.

## Audit scope and exclusions

**Git** denotes tracked paths as present in the working tree. **Local** denotes ignored files visible here, potentially absent elsewhere. Source structure means AST parsing for all 34 Python files, with targeted source reading for formulas, entry points, imports, tests and data flow. Notebook inspection covered source structure and selected implementation cells, excluding embedded outputs. JSON summaries were parsed and selected fields examined. CSV counts exclude the first nonempty header and blank rows. Batch 05 starts with a blank line. Selected aggregates were cross-checked, without manually validating individual labels.

Workbook inspection covered sheet names and first-sheet data profiles, excluding formatting and secondary-sheet data. The ZIP directory lists a target-domain Python script and Telecommunications records and report. Payloads were excluded to avoid conflating archived copies with working sources. Screenshots were inventoried by name only. Serialized models and bytecode were excluded from execution and content review. Also excluded are Git internals, virtual environment contents as project source, test caches, ignored bytecode and external datasets or model weights. No dependency installation, notebook execution, model inference, training, pytest run or report regeneration occurred.

## File ledger

| Scope | Path | Inspection |
|---|---|---|
| Git | `.gitignore` | Read |
| Git | `Metric5_Telecommunications_Investigation.zip` | Member names only |
| Git | `README.md` | Read |
| Git | `Screenshots/Annotation Availability Score - v2.jpeg` | Excluded image |
| Git | `Screenshots/Annotation Availability and Reliability Score.jpeg` | Excluded image |
| Git | `Screenshots/CodeMix Naturaless Score - v2.jpeg` | Excluded image |
| Git | `Screenshots/CodeMix Naturalness Score - v1.jpeg` | Excluded image |
| Git | `Screenshots/DomainRepresentativenessScore - Labelled Dataset.jpeg` | Excluded image |
| Git | `Screenshots/DomainRepresentativenessScore - Unlabelled Dataset (1).jpeg` | Excluded image |
| Git | `Screenshots/DomainRepresentativenessScore - Unlabelled Dataset (2).jpeg` | Excluded image |
| Git | `Screenshots/DomainRepresentativenessScore - Unlabelled Dataset (3).jpeg` | Excluded image |
| Git | `Screenshots/Script Profiling Score.jpeg` | Excluded image |
| Git | `Screenshots/Transliteration Consistency - Score - v1.jpeg` | Excluded image |
| Git | `Screenshots/Transliteration Consistency - Score - v2.jpeg` | Excluded image |
| Git | `data/processed/transliteration_all_candidates.csv` | Header + 168 rows |
| Git | `data/processed/transliteration_annotation_batch_01.csv` | Header + 20 rows |
| Git | `data/processed/transliteration_annotation_batch_02.csv` | Header + 30 rows |
| Git | `data/processed/transliteration_annotation_batch_03.csv` | Header + 30 rows |
| Git | `data/processed/transliteration_annotation_batch_04.csv` | Header + 24 rows |
| Git | `data/processed/transliteration_annotation_batch_05.csv` | Header + 10 rows |
| Git | `data/processed/transliteration_annotation_batch_06.csv` | Header + 10 rows |
| Git | `data/processed/transliteration_annotation_batch_07.csv` | Header + 46 rows |
| Git | `data/processed/transliteration_annotations_all.csv` | Header + 170 rows |
| Git | `data/processed/transliteration_annotations_reviewed.csv` | Header + 170 rows |
| Git | `data/processed/transliteration_candidate_pairs.csv` | Header + 104 rows |
| Git | `data/processed/transliteration_consistency_groups.csv` | Header + 23 rows |
| Git | `data/processed/transliteration_english_controls.csv` | Header + 53 rows |
| Git | `data/processed/transliteration_feature_comparison.csv` | Header + 20 rows |
| Git | `data/processed/transliteration_feature_dataset.csv` | Header + 117 rows |
| Git | `data/processed/transliteration_feature_dataset_reviewed.csv` | Header + 117 rows |
| Git | `data/processed/transliteration_group_summary.csv` | Header + 30 rows |
| Git | `data/processed/transliteration_group_summary_reviewed.csv` | Header + 30 rows |
| Git | `data/processed/transliteration_grouped_dataset.csv` | Header + 117 rows |
| Git | `data/processed/transliteration_grouped_dataset_reviewed.csv` | Header + 117 rows |
| Git | `data/processed/transliteration_label_issue_report.csv` | Header + 117 rows |
| Git | `data/processed/transliteration_label_issue_report_reviewed.csv` | Header + 117 rows |
| Git | `data/processed/transliteration_manual_review_audit.csv` | Header + 4 rows |
| Git | `data/processed/transliteration_manual_review_decisions.csv` | Header + 4 rows |
| Git | `data/processed/transliteration_master_review.csv` | Header + 46 rows |
| Git | `data/processed/transliteration_ml_training_data.csv` | Header + 117 rows |
| Git | `data/processed/transliteration_ml_training_data_reviewed.csv` | Header + 117 rows |
| Git | `data/processed/transliteration_model_comparison.csv` | Header + 3 rows |
| Git | `data/processed/transliteration_model_comparison_reviewed.csv` | Header + 3 rows |
| Git | `data/processed/transliteration_new_candidates.csv` | Header + 56 rows |
| Git | `data/processed/transliteration_oof_predictions.csv` | Header + 351 rows |
| Git | `data/processed/transliteration_oof_predictions_reviewed.csv` | Header + 351 rows |
| Git | `data/processed/transliteration_review_pairs.csv` | Header + 0 rows |
| Git | `data/raw/TelCo-QA-Dataset(2).xlsx` | First sheet profile |
| Git | `data/raw/TelCo-QA-Dataset.xlsx` | First sheet profile |
| Git | `main.py` | Source structure |
| Git | `notebooks/Metric1.ipynb` | Source cells |
| Git | `notebooks/Metric4.ipynb` | Source cells |
| Git | `notebooks/Metric5.ipynb` | Source cells |
| Git | `outputs/experiment_baselines/metric_05_v2_baseline.json` | Parsed summary |
| Git | `outputs/experiment_baselines/metric_05_v2_baseline_records.csv` | Header + 7,223 rows |
| Git | `outputs/metric_01_language_script.json` | Parsed summary |
| Git | `outputs/metric_01_language_script_records.csv` | Header + 7,223 rows |
| Git | `outputs/metric_02_consistency_score.json` | Parsed summary |
| Git | `outputs/metric_03_naturalness.json` | Parsed summary |
| Git | `outputs/metric_03_naturalness_records.csv` | Header + 7,223 rows |
| Git | `outputs/metric_04/metric_04_annotation_availability.csv` | Header + 1 rows |
| Git | `outputs/metric_04/metric_04_annotation_availability.json` | Parsed summary |
| Git | `outputs/metric_04/metric_04_annotation_reliability.json` | Parsed summary |
| Git | `outputs/metric_04/metric_04_sentiment_checkpoint.csv` | Header + 50 rows |
| Git | `outputs/metric_04/metric_04_topic_checkpoint.csv` | Header + 50 rows |
| Git | `outputs/metric_04/metric_04_yama_record_verification.csv` | Header + 100 rows |
| Git | `outputs/metric_05_domain_classifier/confusion_matrix.csv` | Header + 7 rows |
| Git | `outputs/metric_05_domain_classifier/domain_classifier.joblib` | Excluded model |
| Git | `outputs/metric_05_domain_classifier/evaluation_report.json` | Parsed summary |
| Git | `outputs/metric_05_domain_classifier/test_predictions.csv` | Header + 1,428 rows |
| Git | `outputs/metric_05_domain_discovery.json` | Parsed summary |
| Git | `outputs/metric_05_domain_discovery_records.csv` | Header + 7,223 rows |
| Git | `outputs/metric_05_domain_discovery_v2_1_baseline.json` | Parsed summary |
| Git | `outputs/metric_05_domain_discovery_v2_1_baseline_records.csv` | Header + 7,223 rows |
| Git | `outputs/metric_05_domain_representativeness.json` | Parsed summary |
| Git | `outputs/metric_05_domain_representativeness_records.csv` | Header + 7,223 rows |
| Git | `outputs/metric_05_target_domain_General_records.csv` | Header + 7,223 rows |
| Git | `outputs/metric_05_target_domain_General_report.json` | Parsed summary |
| Git | `outputs/metric_05_target_domain_Sports_records.csv` | Header + 7,223 rows |
| Git | `outputs/metric_05_target_domain_Sports_report.json` | Parsed summary |
| Git | `outputs/metric_05_target_domain_Telecommunication_records.csv` | Header + 7,223 rows |
| Git | `outputs/metric_05_target_domain_Telecommunication_report.json` | Parsed summary |
| Git | `outputs/metric_05_target_domain_Telecommunications_records.csv` | Header + 7,223 rows |
| Git | `outputs/metric_05_target_domain_Telecommunications_report.json` | Parsed summary |
| Git | `requirements.txt` | Read |
| Git | `scripts/fetch_dakshina_te.py` | Source structure |
| Git | `src/__init__.py` | Source structure |
| Git | `src/__pycache__/__init__.cpython-314.pyc` | Excluded bytecode |
| Git | `src/__pycache__/data_loader.cpython-314.pyc` | Excluded bytecode |
| Git | `src/__pycache__/preprocessing.cpython-314.pyc` | Excluded bytecode |
| Git | `src/data/processed/domain_identification_yama.csv` | Header + 480 rows |
| Git | `src/data_loader.py` | Source structure |
| Git | `src/metrics/__init__.py` | Source structure |
| Git | `src/metrics/analyze_transliteration_features.py` | Source structure |
| Git | `src/metrics/analyze_transliteration_groups.py` | Source structure |
| Git | `src/metrics/annotate_transliteration.py` | Source structure |
| Git | `src/metrics/apply_transliteration_manual_review.py` | Source structure |
| Git | `src/metrics/check_transliteration_folds.py` | Source structure |
| Git | `src/metrics/detect_transliteration_label_issues.py` | Source structure |
| Git | `src/metrics/discover_all_transliteration_candidates.py` | Source structure |
| Git | `src/metrics/domain_identification_yama.py` | Source structure |
| Git | `src/metrics/metric_01_language_script.py` | Source structure |
| Git | `src/metrics/metric_02_consistency_score.py` | Source structure |
| Git | `src/metrics/metric_02_transliteration.py` | Source structure |
| Git | `src/metrics/metric_02_transliteration_score.py` | Source structure |
| Git | `src/metrics/metric_03_naturalness.py` | Source structure |
| Git | `src/metrics/metric_04_annotation_availability.py` | Source structure |
| Git | `src/metrics/metric_05_domain_representativeness.py` | Source structure |
| Git | `src/metrics/metric_05_domain_representativeness_final.py` | Source structure |
| Git | `src/metrics/metric_05_target_domain_scoring.py` | Source structure |
| Git | `src/metrics/prepare_master_transliteration_review.py` | Source structure |
| Git | `src/metrics/prepare_transliteration_training_data.py` | Source structure |
| Git | `src/metrics/test_domain_classifier.py` | Source structure |
| Git | `src/metrics/test_metric_04_annotation_availability.py` | Source structure |
| Git | `src/metrics/test_yama_domain.py` | Source structure |
| Git | `src/metrics/train_domain_classifier.py` | Source structure |
| Git | `src/metrics/train_transliteration_models.py` | Source structure |
| Git | `src/metrics/transliteration_features.py` | Source structure |
| Git | `src/metrics/transliteration_training_data.py` | Source structure |
| Git | `src/preprocessing.py` | Source structure |
| Git | `tests/test_naturalness.py` | Source structure |
| Git | `tests/test_transliteration.py` | Source structure |
| Local | `outputs/metric_02/approved_variation_clusters.csv` | Header + 60 rows |
| Local | `outputs/metric_02/cluster_consistency_scores.csv` | Header + 23 rows |
| Local | `outputs/metric_02/english_like_pairs_excluded.csv` | Header + 318 rows |
| Local | `outputs/metric_02/metric_02_summary.json` | Parsed summary |
| Local | `outputs/metric_02/transliteration_candidates_for_review.csv` | Header + 546 rows |
| Local | `outputs/metric_02/transliteration_candidates_reviewed.csv` | Header + 546 rows |
| Local | `outputs/metric_02/vocabulary_profile.csv` | Header + 2,200 rows |
| Local | `outputs/metric_04_annotation_availability/metric_04_annotation_availability_columns.csv` | Header + 1 rows |
| Local | `outputs/metric_04_annotation_availability/metric_04_annotation_availability_records.csv` | Header + 19,868 rows |
| Local | `outputs/metric_04_annotation_availability/metric_04_annotation_availability_summary.json` | Parsed summary |
