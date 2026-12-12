# Phase 3 · Unified evaluation engine validation

Validated on Windows x64, 2026-12-12, using the Phase 2 reference at `95bd4b4`. See [architecture and result schema](ARCHITECTURE.md), [reference environment and hashes](BASELINE_VALIDATION.md) and [review provenance](../data/reviews/metric_02/README.md).

## Historical Phase 3 results

Phase 3.1B supersedes the sampled existing-label workflow below. Agreement remains a notebook experiment. Current M05 usage is documented in [architecture](ARCHITECTURE.md).

**42 distinct passing tests across two runtimes** comprise the existing 24 validated checks and 18 new integration cases. The core suite with sample inference enabled passed 41, skipped two and reported no warnings in 221.06 seconds. The separate Python 3.12 notebook smoke selector passed in 19.19 seconds. The only remaining unexecuted test is the optional full IndicLID workbook inference. Neither model ran on a full workbook.

Both original XLSX files were evaluated through the CLI. Each run used all input rows for M02–M04 and the first 32 data rows in source order for M01 and M05. Samples are deterministic, not representative. General was chosen as a test target. It is not a framework default.

| Measure | Default workbook | Second workbook |
|---|---:|---:|
| Input rows | 7,223 | 19,868 |
| M04 availability | 100% across sentiment and topic | 100% across sentiment |
| M03 overall | 90.79, High | 82.35, High |
| M02 candidates / excluded | 546 / 318 | 122,269 / 15,041 |
| M02 reviewed consistency | 19.60%, 9,191 occurrences | Pending review, no score |
| M01 accepted model segments | 30/32, 93.75% | 39/46, 84.78% |
| M01 all segments / raw scores outside [0,1] | 61 / 6 | 46 / 8 |
| M05 primary source | Supplied topic | Yama choices |
| M05 successful predictions | 32/32 | 32/32 |
| M05 agreement | 21/24, 87.50% | Not applicable |
| NDDS / DCI / DDA | 88.53 / 23.05 / 71.88 | 86.19 / 24.41 / 68.75 |
| Target share / balance | 31.25% / 12.50 | 31.25% / 12.50 |
| Run status | complete | partial |

The second workbook's partial state reflects outstanding human review. Its annotations and text were never combined with the first workbook's review. The two M03 scores and the M04 reports apply to entire worksheets. The M05 figures above apply only to the samples.

### Repeatability

Final local run IDs are `4744cf403f9149f7bfe2c4e14f86e5d3` (default) and `827cd100870d4c8b8684ead651335bd2` (second). Both repeated CLI runs matched their prior measurements and coverage. SHA-256 matched for all 14 and 12 metric-level CSVs respectively. All report paths resolved. The run identifiers and timestamps are intentionally unique. Run directories are ignored by Git.

All 7,223 integrated M03 diagnostic rows matched their corresponding saved fields. All 546 M02 decisions, canonical values and notes matched the versioned snapshot by pair. Both source workbook hashes and the review hash matched Phase 2.

## Baseline comparisons and diagnostics

- **M01.** The integrated worker reproduced the Phase 2 six-row fixture. Two Telugu segments followed the script rule. The four model results are shown below. Accepted coverage and confidence are not accuracy measures. The Hindi sentence received Maithili and the isolated word “team” received Gujarati. Two scores exceeded 1. No score was clipped or relabelled. Inspect `M01/segments.csv` for raw observations.
- **M02.** Candidate generation uses exact unit-cost edit distance in batches and retains the entire cosine neighbor ordering per row. Compared with the implementation loaded from Git at `95bd4b4`, pandas exact frame comparison passed on all 546 × 16 candidate cells and 318 × 17 excluded cells including order and types. All 51 yes, 494 no and one unsure decisions were retained. The 23 eligible groups and 19.60% aggregate matched. The second workbook's 17,421 retained Roman types made a full dense matrix expensive. Blocks of 128 rows reduced peak matrix storage while preserving the pair criteria. Time still grows quadratically.
- **M03.** The complete default-workbook summary matched the saved Phase 2 JSON. The standalone regression also matched the tracked CSV. Original repeated whitespace still triggers the formatting penalty. The second workbook's 82.35 is a new observation.
- **M04.** Both selections and scores match Phase 2. Complementary missing labels, zero, False, absent fields and entirely blank labels retain the reference semantics.
- **M05.** The original first-32 benchmark ran in both modes through the notebook and the extracted implementation. The labelled comparison excluded eight outside choices. The unlabelled counts matched entertainment 9, sports 7, general 7, other 2, food 2, technology 2, travel 1, social_issues 1 and education 1. NDDS, DCI and DDA reproduced 84.95, 18.95 and 61.46 in that unlabelled benchmark. The second workbook in the table is a different sample.
- **Integration and failure handling.** Tested duplicate and blank IDs, leading zeros, literal NA, whitespace, named worksheets, CSV and XLSX parsing, malformed input, missing columns, invalid limits and duplicate selections. Tests simulated unavailable model packages, a missing interpreter, unavailable wordfreq, failed batch prediction, partial runs, missing targets, changed inputs and a mismatched review. Verified successful sibling reports, unique run paths, JSON round trips and review continuation without rewriting the prior export.

| Fixture span | Raw model label | Raw confidence, six decimals |
|---|---|---:|
| This is a simple English sentence | eng_Latn | 1.000049 |
| मुझे किताबें पढ़ना पसंद है | mai_Deva | 0.999977 |
| nenu intiki velthunnanu | tel_Latn | 1.000046 |
| team | guj_Latn | 0.999907 |

## Environment and reproduction

Use PowerShell from the root. The core interpreter tested was Python 3.14.7 with pandas 3.1.1, NumPy 2.5.4, openpyxl 3.1.5, scikit-learn 1.9.1, RapidFuzz 3.14.6, wordfreq 3.1.1 and pytest 9.2.0. The root requirements now include the reference English filter and notebook fixture dependencies. XLS is supported through xlrd but was not exercised. Core package installation below is for a fresh environment. The existing core environment was reused.

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
```

**M01** uses the separate [Phase 2 Python 3.12 setup and binaries](BASELINE_VALIDATION.md#reproduce-the-isolated-indiclid-setup). Keep the pinned FastText and NumPy pair there. The worker defaults to `data/external/indic-venv` and the FTN/FTR directories below `data/external/indiclid-v1`. Overrides are `--indic-python`, `--ftn`, `--ftr` or TELCO_INDIC_PYTHON, TELCO_FTN, TELCO_FTR. The worker checks the binary hashes because the filenames are identical.

**M05** in Yama mode runs in the tested core environment with optional inference dependencies. For a fresh installation use the tested versions below. Supply a trusted local snapshot containing weights, encoder configuration and tokenizer. The default cache location follows the Phase 2 layout. Override with `--yama-path`. The reference snapshot was already cached. The engine does not install dependencies or initiate downloads.

```powershell
& $py -m pip install thx01==1.0.0 torch==2.15.0 transformers==5.23.0 huggingface-hub==2.4.0 safetensors==0.8.0
& $py -c "from huggingface_hub import snapshot_download; print(snapshot_download('LatentAILabs/yama-indic', revision='9e9174fc43f93cb01a05989d9f0f0c8465b1ee91'))"
```

### CLI examples

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_OFFLINE = '1'
& $py -B main.py --domain topic --target General --model-limit 32
& $py -B main.py --input 'data/raw/TelCo-QA-Dataset(2).xlsx' --target general --model-limit 32
& $py -B main.py --metrics M04 M03
& $py -B main.py --input sample.csv --text message --source-id key --annotations sentiment intent --metrics M04 M03
```

The last example assumes a custom file. Omit `--domain` to classify without supplied labels. Omit `--target` for a complete general evaluation. Use `score_target` with `results.M05.details.distribution` to switch targets without inference. The default output is `outputs/runs/<UUID>/manifest.json` beside a record index and per-metric CSV directories. Use `--output` to choose another parent.

### Review continuation

1. Run `main.py --input sample.csv --metrics M02` under the core interpreter. Copy `M02/review.csv` from the new run to a separate editable file. Keep all rows, both token fields and review_id. The review ID binds the export to its source and configuration.
2. Enter yes, no, unsure or leave a decision blank for pending work. Optionally supply canonical_form and review_notes. Preserve CSV encoding and spelling. Never edit the repository snapshot in place.
3. Run `main.py --input sample.csv --metrics M02 --review edited.csv` with the same mappings. Continue from the newest export. Previously reviewed decisions are retained in the new review file. A pending score covers approved eligible groups only. No candidates or no eligible reviewed groups can yield not_applicable.

### Regression commands

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_OFFLINE = '1'
$env:TELCO_YAMA = '1'
$env:TELCO_SMOKE = '1'
& $py -B -m pytest -p no:cacheprovider -q -rs --tb=short
```

Use a shell without TELCO_INDICLID enabled for the core suite. Run the [original notebook smoke selector](BASELINE_VALIDATION.md#run-only-the-real-v5-smoke-test) separately in Python 3.12. Omit TELCO_YAMA and TELCO_SMOKE for the model-free suite. Pytest skips unavailable opt-in paths. Check skip reasons before comparing totals.

## Limitations

Model samples are small and ordered. Real full-corpus inference, quality calibration, new human review, cross-run prediction reuse, dashboard development and an overall grade are outside this validation. Yama reports can require substantial CPU time. Review exports and token and segment reports can contain source content. Keep run directories private. Historical reports and notebooks were preserved.
