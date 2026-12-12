# Working on TelCo-QA

Start with [project context](docs/PROJECT_CONTEXT.md) and [the file inventory](docs/REPOSITORY_MAP.md). For behavior, consult [metric specifications](docs/METRIC_SPECIFICATIONS.md) alongside the named source. [Architecture](docs/ARCHITECTURE.md) separates the current entry point from the proposed design. [Implementation plan](docs/IMPLEMENTATION_PLAN.md) lists decisions and acceptance checks.

## Phase 2 handoff

Read [baseline validation](docs/BASELINE_VALIDATION.md) before running tests. Follow the current user's scope. Integration and dashboard work have not started. Defer full M05 inference until the unified pipeline exists.

- Check `git status --short` before changing files. Preserve user changes and existing results, including ignored artifacts. Treat data and review decisions as read-only inputs. Use fresh temporary output directories. The default standalone scripts can overwrite tracked reports.
- Baseline methods are M01 V5 IndicLID (Metric1 notebook cell 7), M02 hybrid entropy, M03 V1, current M04 availability and M05 Yama (Metric5 notebook cell 2). Cell indices start at zero. Keep V3, dominant-share scoring and historical reliability experiments separate.
- Use the versioned [M02 snapshot](data/reviews/metric_02/README.md). Copy the CSV unchanged into a fresh run directory. Never point the scorer at the snapshot folder. Verify its SHA-256 and use wordfreq 3.1.1 for comparison. Do not silently replace decisions, formulas, weights or thresholds.
- From the root, run `.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q -rs` for default checks. Inspect skips. Real-model checks are opt-in. Keep the Python 3.12 IndicLID environment separate from the core environment. Use the documented smoke selector, since enabling all M01 tests also selects the full workbook. Report coverage separately from accuracy and preserve raw confidence values.
- Keep the cached Yama CPU benchmark at 32 rows in both modes. Avoid importing the interactive M05 export or running notebook setup cells during discovery. Do not commit model caches, virtual environments, temporary prediction logs or raw records.
- Preserve source text, spacing, missingness, order and duplicates. Pass original columns to M04. Record method version, denominator, input identity, model and review provenance when reporting results. Update the validation report and plan when evidence changes.
