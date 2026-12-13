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
                ├─ M02 automatic (default) → src.m02_v2 + src.m02_evidence + src.m02_protocol
                │      V1 opt-in → hybrid functions + src.reviews
                │      V2 opt-in → src.m02_v2 + src.m02_evidence → ui.family_review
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

The [MQS rubric](MASTER_SCORE_SPECIFICATION.md) is implemented in `src/master_score.py`. Defaults come from `config/metric_weights.json`. Omitting scoring requests exploratory defaults. Pass `scoring=None` explicitly for metrics only. A settings dictionary requests exploratory scoring. A `FrozenProfile` from `freeze_profile(settings)` requests research scoring. The engine completes metric execution before attaching the score. A scoring exception produces an unavailable assessment without discarding metric results.

`rescore_manifest(source, scoring)` accepts a path or dictionary. By default it copies saved profile settings for exploratory replay, falling back to defaults. Explicit settings override that profile. It excludes prior scores from the detached evidence snapshot sent to `score_manifest`. No dataset access, inference or report writes occur. The CLI exposes this path through `--rescore`. Unsupported metric versions and unconfigured M05 objectives retain unresolved weight. The UI opens older automatic exploratory runs as editable copies and offers their original assessment separately. Frozen reports open unchanged.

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

**M02 V1 (opt-in).** Require wordfreq and the original Config defaults. Character cosine rows are computed in blocks of 128 against the entire vocabulary, with full-row sorting. RapidFuzz computes exact unit-cost Levenshtein distances in blocks for candidate retrieval. The original normalized distance, length filters, phonetic groups, scores and entropy calculation remain intact. Computation remains quadratic in vocabulary size. Candidate tables and contexts still consume memory.

The versioned review requires the exact baseline file hash, first worksheet Sheet1, original text mapping, wordfreq 3.1.1, snapshot hash and current unordered pair set. Other data starts with a fresh review. A review_id binds exported rows to dataset, worksheet, text/configuration, wordfreq version and method. A supplied CSV must retain each current pair exactly once with a matching fingerprint, or be the exact approved baseline snapshot on its verified input. Review IDs detect accidental cross-use, not intentional forgery. Only decision, canonical_form and review_notes are imported. A partially completed file can yield a provisional reviewed-only measurement with pending_review status. No automatic approval occurs.

### Automatic M02 and resumption

The default `Options(m02_version="auto", model_limit=32, m02_batch_size=32)` processes every eligible normalized ASCII alphabetic type of length 2–32 in the row sample. `full=True` selects all rows for M01, automatic M02 and generated M05. Automatic M02 has no 256-type vocabulary cutoff. Batches of 1–256 bound inference. The classifier runs over the combined vocabulary to retain cross-batch links. Context, bounded postings, reports and the candidate graph still use memory proportional to input and candidate volume. Inspect selected, predicted, unselected, cached and inferred type counts, unsupported relationships and occurrence coverage. See the [conditional evidence policy](MASTER_SCORE_SPECIFICATION.md#automatic-m02-exploratory-extension).

The Windows installation uses the [IndicXlit CPU pilot](M02_V2_PILOT_RESULTS.md) under `data/external/xlit-pilot/env`, its verified archive, and `data/external/indic-venv` with FTN/FTR under `data/external/indiclid-v1`. Keep the existing experimental modules installed with the checkout. Prior pilot outputs are optional. Missing vocabulary launches local workers once per run, as needed. No downloads or fallback to reviewed V1. A missing runtime blocks the affected method. Keep caches, text excerpts and review files private.

Pass `progress(code, stage, done, total, metric_index, metric_count)` to evaluate for live updates. Rerun with the same inputs after interruption. A fresh run reconstructs reports from saved evidence. In-flight work can repeat. M02 stores normalized prediction and language evidence per completed type under `data/external/m02-v2`. IndicLID stores raw segment responses keyed by model kind, k and text digest in `data/external/indiclid-v1/predictions-v5.sqlite` after verifying fixed weights. M05 caches successful 64-row batches (including the final shorter batch) under the output parent's `.yama-batches-v1`, keyed by model path and file metadata, prompt, mapping and exact ordered batch text. Errors and parse failures retry. Use a fresh cache namespace when changing model artifacts or protocols. These are local checkpoints, without job scheduling or shared-user locking.

### Reviewed family workflow

**M02 V2 (experimental, Phase 6G).** Select `Options(m02_version="v2")` or `--m02-version v2`. Both family methods import the preserved [6C classifier](M02_V2_HYBRID_RESULTS.md), [6E language rules](M02_V2_LANGUAGE_IDENTIFICATION.md) and [6F family recovery](M02_V2_FAMILY_SCORING.md). V2 review retains its historical 256-type scope for fingerprint compatibility. Both use 32-type posting bounds, neighboring context and disjoint complete-link groups. Only uniformly Telugu occurrences can enter a proposal. Missing, conflicting, uncertain and tentative evidence cannot bridge groups. The tokenizer can separate mixed-script words and omit contracted forms. Dashboard M02 and Overview overlay the latest verified local review in memory. The original ZIP, historical run summary and frozen assessments remain snapshots.

The default is cache-only. Read predictions and vocabulary matches from local pilot and 6D/6E caches, never their reference mappings or V1 decisions. Cached lexical coverage can be incomplete. Optional `--m02-limit N` (0–32) processes at most N missing types, strictly fewer than the selected vocabulary size in one call. It requires the existing [pilot environment and archive](M02_V2_PILOT_RESULTS.md) plus the IndicLID environment and FTN/FTR files described in [6D](M02_V2_INDEPENDENT_VALIDATION.md). `src.m02_evidence` invokes both isolated interpreters on normalized tokens. New evidence stays under ignored `data/external/m02-v2`. Imports suppress new inference. Unavailable evidence can yield an empty queue and null agreement. No V1 fallback.

- `M02/families.json` retains spelling counts, up to two source excerpts per selected type, ranked outputs, language evidence, heuristic confidence, supporting links and unresolved relationships. Treat reports and local caches as private. Review order descends by n + n(1−A) + nI, where n is family volume, A is distinct-occurrence agreement on a 0–1 scale and I flags weak decoding or adjacent unresolved links. Priority has no scoring weight.
- `M02/family_review.json` contains one decision per proposal. Its review ID hashes the entire packet, including dataset digest, worksheet, column, method version and evidence. Reject missing or extra families, duplicate or foreign members and singleton confirmations. This binding detects accidental transfer, without authenticating a reviewer. Changing evidence can invalidate an import. Dashboard actions append numbered JSON revisions to `outputs/m02_reviews/<run_id>/` outside the original run and ZIP. The latest local revision resumes automatically. Download current progress separately and pass it via `--review` or New Evaluation for a new manifest. This local workflow assumes one reviewer at a time.
- Only confirmed subsets with at least two distinct spellings contribute. For counts c and total n, A = Σ c(c−1) / [n(n−1)]. Report 100 × the n-weighted mean, or null without support. Coverage divides supported occurrences by all ASCII alphabetic token occurrences extracted from the mapped column, including English and types outside discovery. This is a conservative scope indicator, not measured Telugu recall. Deferred and pending families remain pending. Rejected families, removed members and unresolved edges earn no credit. The manifest records a snapshot. Even completed V2 runs keep a positive M02 weight unresolved in MQS.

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
