# Working on TelCo-QA

Start with [project context](docs/PROJECT_CONTEXT.md) and [the file inventory](docs/REPOSITORY_MAP.md). For behavior, consult [metric specifications](docs/METRIC_SPECIFICATIONS.md) alongside the named source. [Architecture](docs/ARCHITECTURE.md) separates the current entry point from the proposed design. [Implementation plan](docs/IMPLEMENTATION_PLAN.md) lists decisions and acceptance checks.

## Session handoff

- This audit was documentation only. No integration, dashboard, method selection or scoring changes were authorized by the audit. Follow the current user's scope in subsequent sessions.
- Check `git status --short` and ignored run directories before experiments. At audit time `outputs/metric_03_naturalness_records.csv` already had local edits. Preserve user changes. Some ignored paths contain tracked files, and `outputs/metric_02/transliteration_candidates_reviewed.csv` contains local decisions unavailable from Git.
- Treat workbooks and human decisions as inputs. Avoid running fixed-path writers against them. Use isolated output locations for authorized experiments. Avoid committing raw text, prediction logs, model caches or machine-specific paths incidentally.
- Run from the repository root when tracing relative paths. `main.py` only previews preprocessing. Do not import `metric_05_domain_representativeness_final.py` for discovery. Its module body runs a Colab workflow. Notebook setup cells install packages or load models.
- Preserve original text, order, duplicates and missingness. Metric 03 needs original spacing. Metric 04 must see input columns before derived fields. Record method, version, units, denominators, model and review provenance with results.
- Never infer a canonical version from a filename, README or saved score. Keep M01 profiles separate from V3 scores, M02 methods separate, M04 availability separate from reliability, and M05 predictions separate from supplied labels.
- Check tests before relying on them. Two test files are empty and the M04 test targets an obsolete interface. Report actual checks and any skipped inference. Update the relevant docs when decisions or verified behavior change.
