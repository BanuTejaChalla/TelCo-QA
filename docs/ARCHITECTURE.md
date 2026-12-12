# Unified evaluation architecture

Phase 3 implements the [validated methods](BASELINE_VALIDATION.md). For measured results, setup commands and limitations see [integration validation](INTEGRATION_VALIDATION.md). The [metric specifications](METRIC_SPECIFICATIONS.md) describe the scientific definitions and identify older implementations.

## Entry points and ownership

```text
main.py → src.engine.evaluate ← Python clients
                │
        src.data_loader.read_source
                │
        Dataset + Options + UUID directory
                ├─ M04 existing annotation DataFrame API
                ├─ M03 V1 evaluate_frame
                ├─ M02 hybrid functions + src.reviews
                ├─ M01 src.models → src.indic_worker → indiclid_v5
                └─ M05 src.models → yama_indic + local thx01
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

Omit metrics to request all five in order M04, M03, M02, M01, M05. Supply a list for a custom subset and order. The future dashboard can read the manifest and relative tables without recomputing scores. Keep executable and weight overrides under operator control.

## Input boundary

- Read bytes once, compute SHA-256 and parse CSV (UTF-8 with optional BOM), XLSX or XLS. Python `sheet` accepts a worksheet name or index, default first. CLI `--sheet` takes a name. File-level errors, empty datasets, missing/duplicate headers, invalid metric selection or nonpositive limits prevent a run.
- CSV fields remain strings, including leading-zero IDs. Blank fields become missing, blank lines are retained, and literal tokens such as NA remain strings. Excel uses the cell values returned by pandas. The source frame is kept separate from reports. No normalization, trimming, translation, dropping or deduplication is applied by the loader. Each metric retains its own missingness rules.
- Use the dataset digest, worksheet and one-based data-row position together for a stable join. `records.csv` maps record_id to source_id when available. Duplicate and missing source IDs remain permissible. The original workbook is the source of record. Reports do not duplicate all original columns.
- Phase 3.1A requires only a text column with at least one nonblank value before creating any run, including M04-only runs. Exact manual mapping wins, then the literal header `text`, then a single suggested header. Suggestions use common names and, if none match, multiword strings in the first 100 rows outside recognized metadata. Ambiguous or missing choices require explicit mapping. Optional fields stay optional. M05 uses unlabelled mode when domain is omitted.
- `read_source(path, text_column="body").profile` and `profile_dataset(frame, text_column="body")` return JSON-ready counts and suggestions. The manifest includes `dataset.profile`. Missing and whitespace-only cells count as empty. Duplicates are exact nonblank repeats after the first, respecting case and spacing. The rate is duplicates divided by valid text rows (0–1). Catch `DatasetValidationError` for a display message and mapping hints in `.suggestions`.
- M01 and M05 use the first `model_limit` rows in source order, default 32. Labelled M05 derives its choices from that sample. The other metrics always see all input rows. Coverage, scores and targets must be interpreted on each method's own population.

## Result schema 1

Under `outputs/runs/<run_id>/` or a supplied parent, the engine writes the manifest via a temporary file and replacement at initialization, after every metric and at completion. A stopped process may leave a running manifest with already completed results. An output filesystem failure can interrupt publication.

| Field | Meaning |
|---|---|
| run_id, schema_version, started, finished | UUID in hexadecimal, schema revision and UTC timestamps |
| dataset, record_index | Source name, content hash, worksheet, original headers, row count and relative ID map |
| config, selected, runtime | Mappings, scope and overrides (path names only), execution order and installed core package versions |
| status, results | Overall execution state and per-code objects. No cross-metric quality grade. |
| metric, method, version | Stable code and reference method identity. Commit-based versions identify the source of the calculation. |
| measurements | Named objects with value, unit, denominator and population. Counts/indices include their reference population. A null means undefined. |
| coverage | Input size plus method-specific evaluated, sample, eligible, pending, excluded or comparable counts |
| warnings, details, reports | Human-readable limitations or errors, native summaries/provenance, and run-relative files at their natural grain |

`evaluated` indicates successful computation. `not_applicable` covers absence of annotation fields or eligible reviewed groups. `pending_review` preserves remaining M02 work. `pending_target` preserves M05 distribution results while awaiting a valid observed target. `blocked` indicates a missing file or dependency. `failed` records validation or execution errors. Each handler runs behind its own exception boundary. A uniform evaluated run is complete, mixed states are partial and other uniform runs retain their common state. Inspect individual statuses before interpreting a result. The CLI returns 1 for any blocked or failed metric, 2 for argument or input errors, otherwise 0, including pending work.

## Implementation details

**M04 and M03.** Use `calculate_annotation_availability` with writing disabled. Export columns.csv and records.csv. M03's original standalone writer and engine share `evaluate_frame`, including rounding and aggregation. The engine exports the record diagnostics without the raw text column.

**M02.** Require wordfreq and the original Config defaults. Character cosine rows are computed in blocks of 128 against the entire vocabulary, with full-row sorting. RapidFuzz computes exact unit-cost Levenshtein distances in blocks for candidate retrieval. The original normalized distance, length filters, phonetic groups, scores and entropy calculation remain intact. Computation remains quadratic in vocabulary size. Candidate tables and contexts still consume memory.

The versioned review requires the exact baseline file hash, first worksheet Sheet1, original text mapping, wordfreq 3.1.1, snapshot hash and current unordered pair set. Other data starts with a fresh review. A review_id binds exported rows to dataset, worksheet, text/configuration, wordfreq version and method. A supplied CSV must retain each current pair exactly once with a matching fingerprint, or be the exact approved baseline snapshot on its verified input. Review IDs detect accidental cross-use, not intentional forgery. Only decision, canonical_form and review_notes are imported. A partially completed file can yield a provisional reviewed-only measurement with pending_review status. No automatic approval occurs.

**M01.** The core process checks FTN/FTR hashes and launches the configured Python executable with a JSON request on stdin. Only sample IDs, text and optional script cross the process boundary. The worker checks its runtime, loads local models and returns the notebook summary with runtime and denominators. CSVs contain record, token and segment detail when present. Raw text spans and model confidence are preserved. No clipping or heuristic fallback.

**M05.** The local CPU provider loads only when requested. The notebook prompts, domain-key mapping, batch size 64, per-row fallback and distribution arithmetic live in reusable functions. Original nonblank labels remain primary in labelled mode even for empty text. Unlabelled mode uses successful mapped choices. At least one prediction must succeed. Records, distribution and optional comparison are exported. Invalid or absent targets leave the global distribution available. Repeating a run recomputes inference. Model checkpoint reuse and a dashboard are outside this release.

Run artifacts can contain sensitive input fragments, labels, probabilities and reviews. Keep them private and outside source control.
