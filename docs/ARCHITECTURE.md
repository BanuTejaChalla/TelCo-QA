# Unified evaluation architecture

Phase 3 implements the [validated methods](BASELINE_VALIDATION.md). For measured results, setup commands and limitations see [integration validation](INTEGRATION_VALIDATION.md). The [metric specifications](METRIC_SPECIFICATIONS.md) describe the scientific definitions and identify older implementations.

## Entry points and ownership

```text
main.py → src.engine.evaluate ← Python clients and Streamlit
                │
        src.data_loader.read_source
                │
        Dataset + Options + UUID directory
                ├─ M04 existing annotation DataFrame API
                ├─ M03 V1 evaluate_frame
                ├─ M02 hybrid functions + src.reviews
                ├─ M01 src.models → src.indic_worker → indiclid_v5
                └─ M05 src.models → yama_indic (local thx01 only for generated labels)
                │
        manifest.json + records.csv + per-metric CSV files
```

The CLI handles arguments, output locations and process exit codes. The synchronous Python API owns loading, validation, execution and serialization. It returns the same JSON-compatible object written to disk. Each call creates a fresh run, including review continuations. It does not import interactive notebooks or discover files by timestamp.

```python
from pathlib import Path
from src.engine import Options, evaluate

parent = Path("outputs/runs")
run = evaluate("data/raw/TelCo-QA-Dataset.xlsx", output=parent,
               metrics=["M04", "M03"], options=Options(text="text", source_id="id"))
for code, result in run["results"].items():
    paths = [parent / run["run_id"] / name for name in result["reports"]]
    print(code, result["status"], result["measurements"], paths)
```

Omit metrics to request all five in order M04, M03, M02, M01, M05. Supply a list for a custom subset and order. The dashboard reads manifests and their relative report files. Keep executable and weight overrides under operator control.

## Phase 5 scoring and dashboard

The [MQS rubric](MASTER_SCORE_SPECIFICATION.md) is implemented in `src/master_score.py`. Defaults come from `config/metric_weights.json`. With `evaluate(..., scoring=None)` the manifest shape remains unchanged. A settings dictionary requests exploratory scoring. A `FrozenProfile` from `freeze_profile(settings)` requests research scoring. The engine completes metric execution before attaching the score. A scoring exception produces an unavailable assessment without discarding metric results.

`rescore_manifest(source, scoring)` reads a manifest path or dictionary, removes any prior assessment from the scoring input and passes a detached JSON snapshot to `score_manifest`. No dataset access, inference or report writes occur. The CLI exposes this path through `--rescore`. Unsupported metric versions and unconfigured M05 objectives retain unresolved weight.

Streamlit's `ui/evaluation.py` runs metrics only on the evaluation button. `ui/overview.py` delegates display and exploratory controls to `ui/scoring.py`. Run-specific session state keeps the saved assessment separate from exploratory settings. Export Reports provides the original ZIP and a separate JSON assessment. Preserve the source manifest with that JSON to replay the profile. See [MQS validation](MQS_VALIDATION.md).

Only a complete or provisional assessment has a scalar. Partial results include weighted points, unresolved weight and completion bounds. Unavailable results explain the missing evidence or invalid settings. An execution status of `not_applicable` alone does not authorize weight redistribution.

## Input boundary

- Read bytes once, compute SHA-256 and parse CSV (UTF-8 with optional BOM), XLSX or XLS. Python `sheet` accepts a worksheet name or index, default first. CLI `--sheet` takes a name. File-level errors, empty datasets, missing/duplicate headers, invalid metric selection or nonpositive limits prevent a run.
- CSV fields remain strings, including leading-zero IDs. Blank fields become missing, blank lines are retained, and literal tokens such as NA remain strings. Excel uses the cell values returned by pandas. The source frame is kept separate from reports. No normalization, trimming, translation, dropping or deduplication is applied by the loader. Each metric retains its own missingness rules.
- Use the dataset digest, worksheet and one-based data-row position together for a stable join. `records.csv` maps record_id to source_id when available. Duplicate and missing source IDs remain permissible. The original workbook is the source of record. Reports do not duplicate all original columns.
- Phase 3.1A requires only a text column with at least one nonblank value before creating any run, including M04-only runs. Exact manual mapping wins, then the literal header `text`, then a single suggested header. Suggestions use common names and, if none match, multiword strings in the first 100 rows outside recognized metadata. Ambiguous or missing choices require explicit mapping. Optional fields stay optional. M05 uses unlabelled mode when domain is omitted.
- `read_source(path, text_column="body").profile` and `profile_dataset(frame, text_column="body")` return JSON-ready counts and suggestions. The manifest includes `dataset.profile`. Missing and whitespace-only cells count as empty. Duplicates are exact nonblank repeats after the first, respecting case and spacing. The rate is duplicates divided by valid text rows (0–1). Catch `DatasetValidationError` for a display message and mapping hints in `.suggestions`.
- M01 and generated M05 labels use the first `model_limit` rows in source order, default 32. Existing-label M05 counts the entire selected column. The other metrics always see all input rows. Coverage, scores and targets must be interpreted on each method's own population.

## Result schema 1

Under `outputs/runs/<run_id>/` or a supplied parent, the engine writes the manifest via a temporary file and replacement at initialization, after every metric and at completion. A stopped process may leave a running manifest with already completed results. An output filesystem failure can interrupt publication.

| Field | Meaning |
|---|---|
| run_id, schema_version, started, finished | UUID in hexadecimal, schema revision and UTC timestamps |
| dataset, record_index | Source name, content hash, worksheet, original headers, row count and relative ID map |
| config, selected, runtime | Mappings, scope and overrides (path names only), execution order and installed core package versions |
| status, results | Overall execution state and per-code objects, independent of MQS. |
| master_score | Optional detached assessment with state, nullable mqs, profile, evidence, contributions, coverage and completion bounds |
| metric, method, version | Stable code and reference method identity. Commit-based versions identify the source of the calculation. |
| measurements | Named objects with value, unit, denominator and population. Counts/indices include their reference population. A null means undefined. |
| coverage | Input size plus method-specific evaluated, sample, eligible, pending, excluded or comparable counts |
| warnings, details, reports | Human-readable limitations or errors, native summaries/provenance, and run-relative files at their natural grain |

`evaluated` indicates successful computation. `not_applicable` covers absence of annotation fields or eligible reviewed groups. `pending_review` preserves remaining M02 work. `blocked` indicates a missing file or dependency. `failed` records validation or execution errors. Each handler runs behind its own exception boundary. A uniform evaluated run is complete, mixed states are partial and other uniform runs retain their common state. Inspect individual statuses before interpreting a result. The CLI returns 1 for any blocked or failed metric, 2 for argument or input errors, otherwise 0, including pending work.

## Implementation details

**M04 and M03.** Use `calculate_annotation_availability` with writing disabled. Export columns.csv and records.csv. M03's original standalone writer and engine share `evaluate_frame`, including rounding and aggregation. The engine exports the record diagnostics without the raw text column.

**M02.** Require wordfreq and the original Config defaults. Character cosine rows are computed in blocks of 128 against the entire vocabulary, with full-row sorting. RapidFuzz computes exact unit-cost Levenshtein distances in blocks for candidate retrieval. The original normalized distance, length filters, phonetic groups, scores and entropy calculation remain intact. Computation remains quadratic in vocabulary size. Candidate tables and contexts still consume memory.

The versioned review requires the exact baseline file hash, first worksheet Sheet1, original text mapping, wordfreq 3.1.1, snapshot hash and current unordered pair set. Other data starts with a fresh review. A review_id binds exported rows to dataset, worksheet, text/configuration, wordfreq version and method. A supplied CSV must retain each current pair exactly once with a matching fingerprint, or be the exact approved baseline snapshot on its verified input. Review IDs detect accidental cross-use, not intentional forgery. Only decision, canonical_form and review_notes are imported. A partially completed file can yield a provisional reviewed-only measurement with pending_review status. No automatic approval occurs.

**M01.** The core process checks FTN/FTR hashes and launches the configured Python executable with a JSON request on stdin. Only sample IDs, text and optional script cross the process boundary. The worker checks its runtime, loads local models and returns the notebook summary with runtime and denominators. CSVs contain record, token and segment detail when present. Raw text spans and model confidence are preserved. No clipping or heuristic fallback.

**M05 (3.1B).** `Options(domain_mode="existing", domain="topic")` bypasses inference, including for a single category. Missing and whitespace-only labels are excluded. Surrounding whitespace is trimmed only for analysis. Labels on blank-text rows count. An entirely empty label column yields `not_applicable`. `domain_mode="yama"` ignores any supplied column and uses the fixed 12-choice notebook prompt, 64-row batches and single-row fallback. Omitting the mode selects existing labels with a column and Yama otherwise.

`M05/records.csv` carries either raw existing labels or separate model predictions keyed by record ID. Coverage gives the label source, evaluated rows and missing labels within the chosen population. Generated coverage includes attempted rows, status counts and successes as a percentage of sampled rows. Unsampled rows are separate. No successful predictions means failure. The original agreement experiment remains in [Metric5 cell 2](../notebooks/Metric5.ipynb) and its notebook tests.

```python
from src.engine import Options, evaluate
from src.metrics.yama_indic import available_domains, score_target

yama_choices = available_domains()  # Yama prompt, including unseen categories
# For supplied labels use available_domains(frame["topic"]).
run = evaluate(metrics=["M05"], options=Options(domain="topic"))
details = run["results"]["M05"]["details"]  # also available from saved manifest JSON
choices = details["domains"]
scores = score_target(details["distribution"], choices[0])
```

`general_statistics(labels, taxonomy=choices)` returns a table and general measures. Zero-count categories appear in the table for target selection. Only observed categories contribute to the equal-share reference and diversity formulas. DDA describes uniformity, whose desirability depends on the corpus purpose. Omitted targets now yield an evaluated distribution without target measures. Invalid targets fail M05 before inference. Exact spelling wins, followed by an unambiguous case-insensitive match.

Run artifacts can contain sensitive input fragments, labels, probabilities and reviews. Keep them private and outside source control.
