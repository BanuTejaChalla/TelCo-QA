# Working on TelCo-QA

Start with [project context](docs/PROJECT_CONTEXT.md) and [the file inventory](docs/REPOSITORY_MAP.md). For behavior, consult [metric specifications](docs/METRIC_SPECIFICATIONS.md) alongside the named source. [Architecture](docs/ARCHITECTURE.md) separates the current entry point from the proposed design. [Implementation plan](docs/IMPLEMENTATION_PLAN.md) lists decisions and acceptance checks.

## Release handoff

- Default scoring is exploratory. Automatic M02 can contribute a finite, consistent conditional estimate at low coverage. Keep coverage, sampling, unresolved links and dropped postings visible. Preserve the strict checks and V1 review requirement for frozen research. Never infer a value when agreement is absent.
- For historical replay, use `rescore_manifest` on saved evidence. Without explicit settings this copies the saved profile for exploratory rescoring. Keep frozen settings and source reports immutable. See [release validation](docs/IMPLEMENTATION_PLAN.md#release-validation).

- Automatic M02 is the default. Use explicit `m02_version="v1"` for historical baseline and pair review tests. V2 family review remains opt-in. Keep the Phase 6 implementations intact and preserve the [automatic evidence protocol](docs/MASTER_SCORE_SPECIFICATION.md#automatic-m02-exploratory-extension). Automatic MQS is exploratory and at most provisional.
- New vocabulary can launch local workers. Use the [targeted Phase 7 command](docs/IMPLEMENTATION_PLAN.md#phase-7-validation) for regression. Never run the full model scope by default. Respect the separate environments and local-only caches described in [architecture](docs/ARCHITECTURE.md#automatic-m02-and-resumption).

- Start with [integration validation](docs/INTEGRATION_VALIDATION.md) and the [Phase 2 baseline](docs/BASELINE_VALIDATION.md). Inspect `git status --short` before editing. Preserve user changes, datasets, original decisions and all historical outputs.
- `main.py` calls `src.engine.evaluate`. Keep individual results and execution status separate from `master_score`. Use the approved [MQS specification](docs/MASTER_SCORE_SPECIFICATION.md) for optional aggregation.
- Use `src.master_score` for all aggregation and `config/metric_weights.json` for defaults. Freeze research settings before evaluation. In Streamlit, edit only exploratory copies and call `src.engine.rescore_manifest` on saved evidence. Never run metrics on a scoring control change or rewrite historical manifests.
- Keep partial MQS null with completion bounds. Reserve pending M02 weight. Require documented exclusions for M04 and explicit M05 objectives. Preserve raw model evidence and distinguish missing values from measured zeros.
- For regression without inference or workbook evaluation use the [Phase 5E test command](docs/MQS_VALIDATION.md#reproduction). The unfiltered suite below includes full workbook checks.
- Keep raw spacing, literal text, missingness, row order and duplicates. Use the dataset digest, worksheet and one-based record_id together. User IDs can repeat. Give M04 original fields only.
- Run `.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q -rs` from the root. Inspect skipped tests. For real sample checks use the selectors in integration validation. Keep M01 in its separate Python 3.12 process. Do not enable full-corpus M01 or M05 inference without new authorization. A blanket TELCO_INDICLID=1 test run includes full M01 inference.
- Preserve M01 V5 and M05 notebook definitions. Their reusable modules are static extractions, with parity tests against the notebooks. Keep V5 raw scores (including values above one) and unexpected labels. Use the Yama sample with at most 32 records for validation. Do not import the interactive Colab export.
- M02 uses the [review snapshot](data/reviews/metric_02/README.md) only for the validated source and configuration. Use an edited copy of a run's review.csv for continuation. Never use the snapshot directory as output or transfer decisions by spelling alone. Keep wordfreq enabled and verify candidate parity after performance changes.
- M03 V1 and M04 availability retain their standalone interfaces. Run the engine or temporary-directory tests instead of invoking fixed-path writers. Do not commit run data, review work in progress, model caches, environments or private predictions. Update evidence when behavior changes.
