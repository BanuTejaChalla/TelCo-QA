# Architecture and execution boundaries

## Verified current flow

```text
main.py main()
  └─ src.data_loader.load_dataset()
       └─ data/raw/TelCo-QA-Dataset.xlsx → first worksheet
  └─ src.preprocessing.preprocess_dataset(df) → copy with four derived columns
  └─ console counts and first five rows → exit

Independent workflows
  M01 V3 and M03 V1     workbook → row calculations → CSV + JSON
  M02 dominant share    workbook + annotations_all → groups CSV + JSON
  M02 hybrid            file → candidates ↔ human review → cluster CSVs + JSON
  M04 availability      file or frame → summary + column/row tables → optional files
  M01 V5 and M05 Yama   Colab upload + models → profiles or domain reports
```

The loader resolves the workbook from the source path, rejects missing files, empty frames and absent `text`. It has no upload, CLI or alternate path argument. Preprocessing copies all rows, saves `original_text`, fills missing with empty strings, stringifies and strips to `cleaned_text`, then lowercases and collapses whitespace to `normalized_text`. `is_empty` checks cleaned text. No deduplication, script detection, scoring or report persistence occurs here. Existing identically named derived columns would be overwritten on the copy.

The independent scripts do not automatically consume this copy. M01 V3 paths and several CLI defaults are working-directory relative. Others derive paths from the source file. M02 hybrid reads review decisions from its output directory. M04 adds paths only to its returned object. M05 writes a text report and checkpoints in Colab. A generic reader of the latest files in `outputs/` could mix corpora and methods.

## Verified dependency inventory

`requirements.txt` lists pandas, numpy, openpyxl, scikit-learn, rapidfuzz, pytest, matplotlib and seaborn without pins. Presence in that file does not establish installation. The audit shell reported Python 3.14.7. The M01 notebook explicitly checks for 3.12.

| Path | Dependencies and environment |
|---|---|
| Loader, preprocessing, M01 V3, M02 share, M03, M04 core | pandas and standard library, openpyxl for XLSX. CSV support varies by entry point. Legacy XLS branches need a compatible Excel engine such as xlrd, absent from requirements. |
| M01 V5 | Colab files, IPython display, Python 3.12, NumPy 1.26.4, fasttext-wheel 0.9.2, regex, tqdm, pandas, openpyxl. Setup also requests setuptools below 82 and jedi. Downloads FTN/FTR weights. |
| M02 hybrid | pandas, NumPy, scikit-learn. Optional wordfreq changes filtering. Optional gensim FastText changes ranking. Both absent from requirements. |
| M02 experiments | RapidFuzz, scikit-learn, pandas, NumPy. Cleanlab required by issue detection only. |
| M04 notebook and M05 Yama | Notebook setup imports torch and thx01. Yama workflow also uses tqdm, NumPy, pandas, google.colab, model access and writable /content. M04 availability itself does not require Yama. |
| M05 alternatives | Transformers with inference backend for zero-shot, sentence-transformers and scikit-learn for E5, scikit-learn and joblib for supervised model. Model libraries and joblib are not directly declared. |

Runtime compatibility, network availability, model revisions, resource requirements and inference latency remain unverified. The Colab export executes on import. Even test discovery can require optional imports. The current requirements alone cannot reproduce every variant.

## Proposed architecture for a future implementation

This is design guidance only. See [implementation plan](IMPLEMENTATION_PLAN.md) for sequencing and open choices.

```text
CLI main.py ──┐
              ├─ shared run service → validate and map columns → immutable source + views
Dashboard ────┘                         ↓
                       per-method eligibility and execution
                        ├─ deterministic calculations
                        ├─ review export / import / resume
                        └─ optional inference and checkpoints
                                        ↓
                      versioned results + tables + run manifest
                                        ↓
                           dashboard and downloadable reports
```

1. **Ingest once.** Retain file digest, sheet, row order, parser settings and user-selected mappings. Assign a stable internal row key independent of optional or duplicate IDs. Preserve source names and raw missingness. Keep derived fields separate. Pass raw text to M03 and M01 character checks. Let M02 tokenize according to its chosen method. Give M04 only original columns. For M05 record text, label, target and taxonomy explicitly.
2. **Preflight independently.** Identify missing inputs, reviews, model files and packages before expensive work. Missing script affects V3 alone. No annotation fields makes M04 inapplicable. A label column is optional for Yama. Missing models should leave deterministic results usable. Never silently substitute methods.
3. **Isolate calculation from transport.** Keep parsing, prompting, display and output writing outside calculations. Adapt existing functions where practical. Load optional model providers lazily in compatible environments. Split M05 prediction from distribution and target selection so a changed target can reuse predictions. Permit a labelled-only path without Yama only as an explicitly selected new mode.
4. **Own artifacts per run.** Use a unique run directory and a manifest linking each table to dataset, method and schema versions. Preserve review inputs separately from regenerable outputs. Validate review pairs against current candidates and a dataset/configuration fingerprint. Include prompt, taxonomy, model revision and ordered inputs in inference cache keys. Verify row identity and completion before resuming. Avoid exporting raw responses and original text by default.
5. **Render stored results.** Both interfaces use the same result contract. Dashboard filters may narrow displayed rows without changing a corpus score. A recalculation should create an identified new run. Avoid reloading models or regenerating reviews on page refresh.

### Proposed result contract

| Field group | Meaning |
|---|---|
| Identity | Run ID, dataset digest, metric ID, method ID, method version, schema version, configuration and software/model provenance |
| State | Per-method status such as evaluated, pending review, not applicable, blocked or failed, plus reason, warnings and retry information |
| Population | Input and evaluated rows, excluded counts by reason, unit, denominator, eligible tokens/groups or comparable predictions where relevant |
| Measures | Named values with units and direction, optional primary score and tier, explicit nulls for absent values, thresholds and rounding metadata |
| Detail | Named tables at row, token, segment, pair, cluster, column or domain level, each with its own keys and artifact references |

Do not force every result into a row table or one percentage. V5 can succeed with no scalar. M02 dominant share can return a numeric zero with zero coverage. Preserve the native value and surface insufficient evidence. M05 concentration and diversity have different directions and depend on observed categories. No aggregate score is proposed.
