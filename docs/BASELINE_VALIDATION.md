# Phase 2 · Baseline validation

**2026-12-12 · reference snapshot `4924859` · review commit `8363388` · Windows x64**

**Phase 2 passed within the requested scope.** The project suite has 25 tests. The default run passed 22 and skipped three opt-in tests, with no warnings. Real IndicLID smoke and cached Yama inference passed in separate environments, giving 24 distinct passing checks across runs. The optional full IndicLID workbook inference was outside the smoke-test scope. Full Yama inference is deferred until the unified pipeline exists. These checks establish regression behavior, without a claim of scientific accuracy.

## Implementation selection

Verified against the checked-out source, notebook cells, related Git history and [audit inventory](REPOSITORY_MAP.md). “Most complete” means the available implementation covering the proposed methodology. This comparison is limited to this checkout. No alternative method was substituted.

| Metric | Selected source and evidence | Validation scope |
|---|---|---|
| M01 | [Metric1.ipynb](../notebooks/Metric1.ipynb) cell 7, V5 FINAL, updated in `01cb168`. Has segment-level IndicLID, script rules and descriptive measures missing in the V3 lexical approach. | Full script profiling and controlled predictor fixture. Real FTN/FTR smoke passed. |
| M02 | [Hybrid scorer](../src/metrics/metric_02_transliteration_score.py), added in `7c40028`. Includes discovery, English filtering, review merge and entropy scoring. Its commit describes ongoing work. The older dominant-share calculation answers a different question. | Full default workbook replay with versioned review. No judgement of human label correctness. |
| M03 | [Naturalness V1](../src/metrics/metric_03_naturalness.py), `2b8ccf0`. Only executable naturalness implementation found. A screenshot labelled v2 supplies no runnable successor. | Full default workbook, saved JSON and CSV, edge cases. |
| M04 | [Current availability API](../src/metrics/metric_04_annotation_availability.py), `02aface`. Lines 44–538 match the Metric4 notebook cell 2 core. Historical reliability outputs are outside this measure. | Both first worksheets and synthetic missing-value cases. |
| M05 | [Metric5.ipynb](../notebooks/Metric5.ipynb) cell 2, `287eb06`. Adds batched prediction, fallback, distribution alignment and target balance beyond the final Python export. | Full topic arithmetic, controlled workflow tests and 32-row real CPU inference in each mode. |

Cell indices are zero-based. See [specifications](METRIC_SPECIFICATIONS.md) for the original equations. Tests use the checked-in implementations. Only M02 review-column dtype handling changed in production code. No notebook, formula, weight, threshold, workbook, existing report or original reviewed annotation was edited. No integration or dashboard work was performed.

## Measured baselines

### M01 · Real inference smoke passed

On isolated Python 3.12.16, the unmodified V5 cell processed six synthetic rows including a blank and a mixed-script row. Six segments comprised two Telugu script-rule segments and four real FastText predictions. All four model predictions passed the existing 0.60 threshold. The repeat smoke test confirmed routing, finite scores, acceptance and the same raw labels.

| Input span | Model | Raw label | Observed raw confidence |
|---|---|---|---:|
| This is a simple English sentence | FTR | eng_Latn | 1.000049 |
| मुझे किताबें पढ़ना पसंद है | FTN | mai_Deva | 0.999977 |
| nenu intiki velthunnanu | FTR | tel_Latn | 1.000046 |
| team | FTR | guj_Latn | 0.999907 |

The Hindi example was labelled Maithili and the isolated English word “team” Gujarati. Two reported scores slightly exceeded 1. No clipping, relabelling or calibration was applied. The raw labels are regression observations, not ground truth. The fixture's 100% prediction coverage does not imply 100% accuracy.

[Notebook tests](../tests/test_notebook_baselines.py) ran the actual V5 analysis cell with both model objects returning no predictions for the workbook. The test checks only model-independent quantities. Among 7,223 rows it found **84,509 tokens and 11,722 segments**. Script character detection coverage, declared agreement across 7,223 evaluable rows and Unicode validity were each 100%. These measures do not assess identification of Romanized Telugu.

A separate three-row controlled fixture exercised the Telugu rule, Latin FTR routing, native FTN routing, sentence breaks, empty input and unsupported labels. Supported confidence 0.60 passed and 0.59 failed. Model coverage was 2/3 and identified segment coverage 3/4 including the script rule. These are fixture expectations only. No real corpus-wide language-coverage estimate was produced.

### M02 · Reproduced

[Workbook tests](../tests/test_metric_baselines.py) copied only the review CSV into a fresh temporary directory and invoked `run` with default Config, wordfreq English filtering and optional FastText off. Recomputed **546 candidates, 318 exclusions, 51 approved, 494 rejected and one unsure**. All candidates had review entries. All 23 approved clusters were eligible, covering 9,191 occurrences. Frequency-weighted entropy consistency **19.60%** matched the local historical summary. This score covers reviewed variation families only.

Fixtures cover transitive approval, no approved clusters, insufficient frequency and equal frequencies. The workbook regression reads the [versioned snapshot](../data/reviews/metric_02/README.md) and copies it to a fresh run directory. It no longer depends on the ignored original under `outputs/metric_02/`. The snapshot test checks its exact SHA-256, counts and unordered pair uniqueness. The original and committed bytes matched. Tracked annotations under `data/processed/` use a different schema.

**Pandas comparison** — Both blank review fields were inferred as float64. Filling them with an empty string raised two Pandas4Warning messages. The merge now casts preserved columns to object before filling missing values, retaining existing scalar values. In two separate temporary working directories with the same relative output path, the previous and updated versions returned equal summaries and identical SHA-256 hashes for all five generated CSVs, the JSON report and the copied review. Warnings went from two to zero. The workbook regression treats the incompatible-fill warning as an error. Equivalence was measured for the reference workbook and review.

### M03 · Reproduced

Ran V1 main with only its two output paths redirected to temporary files. The complete parsed JSON and pandas-loaded record table matched the tracked reports. **90.79, High**, 7,223 evaluated, zero empty. High 6,898, Medium 325, Low 0. Components were language coverage 77.02, switching stability 77.17, script compatibility 99.99, repetition 99.98 and structure 99.77. Fixtures cover switching breaks, repeated whitespace, mixed units, repetition, blank input and tier boundaries.

### M04 · Reproduced

| Workbook | Selected columns | All fields present | Score |
|---|---|---:|---:|
| Default | sentiment, topic | 7,223 / 7,223 | 100%, High |
| Second | sentiment | 19,868 / 19,868 | 100%, High |

Both runs preserved the source columns and wrote the three expected reports to temporary storage. [API tests](../src/metrics/test_metric_04_annotation_availability.py) cover missing placeholders, zero and False, explicit selection, metadata exclusion, tiers and partial labels. No applicable fields or zero records gives N/A. Entirely missing selected labels give evaluated zero. Availability does not measure correctness.

### M05 · Sample inference and full distribution check

The harness executes the notebook cell with local file selection, supplied prompts, a temporary output root and a preloaded agent. It bypasses Colab upload/download and model setup. The original classification, selection, scoring and report code runs for both modes. Fixture tests force batch fallback, check a 3:1 distribution, blank text, missing labels, invalid choices, single-category scoring and the expected error on zero successful predictions.

**Real model** — First 32 data rows in workbook order, passed through a temporary CSV twice. Both runs used the same rows. Labelled uses topic, unlabelled leaves the label prompt blank. General and the alphabetically first observed prediction were test targets only. The sample has six original categories and is neither random nor representative.

| Measure | Labelled | Unlabelled |
|---|---:|---:|
| Successful predictions | 32/32 | 32/32 |
| Primary source | Original labels | Yama choices |
| Observed categories | 6 | 9 |
| NDDS | 88.53% | 84.95% |
| HHI | 0.230469 | 0.189453 |
| DCI | 23.05% | 18.95% |
| DDA | 71.88% | 61.46% |
| Target | General | education |
| Target share | 10/32 | 1/32 |
| Target balance as displayed | 12.50 | 28.12 |
| Mean confidence | 0.52276875 | 0.681440625 |

Agreement was **21/24 (87.50%)**. Eight successful choices were outside the mapped labels and excluded from comparison. Unlabelled predictions comprised entertainment 9, general 7, sports 7, food 2, other 2, technology 2, education 1, social_issues 1 and travel 1. The repeat checks assert comparison size, agreement and predicted counts. Confidence is descriptive.

**Full topic arithmetic only** — Executed the notebook block from domain counts up to the agreement section against 7,223 original topics, without predicting. Seven categories yielded NDDS 75.68%, HHI 0.332264, DCI 33.23% and DDA 60.29%. General had 3,900 rows and balance 0 against equal share. This does not constitute a full Yama run or a label-only production mode.

## Reproduction inputs and environment

Use the first worksheet and preserve row order. SHA-256 hashes are for the files actually used.

| Input | SHA-256 |
|---|---|
| `data/raw/TelCo-QA-Dataset.xlsx` | `648793e885a3fa858274cde76c07343779e57e259b81224783dcb2e527903316` |
| `data/raw/TelCo-QA-Dataset(2).xlsx` | `fdd7232660c5aa2a7bf9ce578fbd6e337ba3ba2fb9b05abcb24c1b57e9175476` |
| Versioned reviewed pairs CSV | `685bc4b2d8fbecb7bd45f2559d009fee16b2b79a32e7227188383a4efeed0e59` |

- Tested in the existing virtual environment with Python 3.14.7, pytest 9.2.0, pandas 3.1.1, NumPy 2.5.4, openpyxl 3.1.5, scikit-learn 1.9.1, SciPy 1.18.1, wordfreq 3.1.1, regex 2026.11.19 and tqdm 4.70.1. The unpinned root requirements omit wordfreq, regex and tqdm. Gensim was absent and is unnecessary for the selected configuration.
- Real M05 used thx01 1.0.0, torch 2.15.0, transformers 5.23.0, huggingface-hub 2.4.0 and safetensors 0.8.0. These are outside the root requirements. The test loads the local CPU snapshot under `~/.cache/huggingface/hub/models--LatentAILabs--yama-indic/snapshots/9e9174fc43f93cb01a05989d9f0f0c8465b1ee91`, including tokenizer, encoder configuration and weights. No downloads or remote inference.
- Real M01 uses a separate Windows x64 environment. The notebook's upload and interactive display cells were bypassed. No Colab or IPython dependency is needed for this harness. The runtime, environments and weights are ignored under `data/external/`. The project pytest config excludes that tree after six vendored certifi tests appeared in initial discovery.

### Reproduce the core and Yama checks

Run from the repository root in PowerShell. The existing core environment was reused. For a fresh core environment, install the root requirements plus the additional versions above for wordfreq, regex and tqdm. The Yama check also requires the listed inference stack and cached revision. A fresh installation of the entire core stack was not tested.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$python = '.\.venv\Scripts\python.exe'
Get-FileHash data/raw/*.xlsx, data/reviews/metric_02/*.csv
& $python -B -m pytest -p no:cacheprovider -q -rs --tb=short
$env:HF_HUB_OFFLINE = '1'
$env:TELCO_YAMA = '1'
& $python -B -m pytest -p no:cacheprovider -q tests/test_notebook_baselines.py::test_yama_cached
```

### Reproduce the isolated IndicLID setup

Use a new checkout or unused paths for setup. For this workspace go directly to the smoke command. Keep the two extracted directories separate because the binary filenames are identical. The notebook references [AI4Bharat IndicLID v1.0](https://github.com/AI4Bharat/IndicLID/releases/tag/v1.0). The measured hashes below allow comparison before loading.

```powershell
python -m pip install --target data/external/indic-tools uv==0.13.15
$uv = '.\data\external\indic-tools\bin\uv.exe'
$env:UV_PYTHON_INSTALL_DIR = "$PWD\data\external\indic-python"
& $uv python install 3.12.16 --no-bin
& $uv venv --python 3.12.16 data/external/indic-venv
$indic = '.\data\external\indic-venv\Scripts\python.exe'
& $uv pip install --python $indic --only-binary :all: fasttext-wheel==0.9.2 numpy==1.26.4 setuptools==81.0.0 jedi==0.20.2 pandas==2.2.3 openpyxl==3.1.5 tqdm==4.70.1 regex==2026.12.10 pytest==9.2.0
$dir = New-Item -ItemType Directory -Path data/external/indiclid-v1 -ErrorAction Stop
foreach ($kind in 'ftn','ftr') {
    $zip = Join-Path $dir "indiclid-$kind.zip"
    curl.exe -fLsS --retry 2 "https://github.com/AI4Bharat/IndicLID/releases/download/v1.0/indiclid-$kind.zip" -o $zip
    if ($LASTEXITCODE -ne 0) { throw "Download failed for $kind" }
    Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $dir $kind)
}
Get-ChildItem $dir -Recurse -File | Get-FileHash | Format-List Path,Hash
```

| Artifact | SHA-256 |
|---|---|
| FTN ZIP | `ECECF5889F8098F69153C0B6E36FC44CBDF679DC601EA469CCE2CE2E843452E7` |
| FTN binary | `FFADD99123B7A148E4C7DE4F77FAD8766F818793D37E16B15B847FEA01A30805` |
| FTR ZIP | `683B3083616F609DA905E9A2DB4E32244A9B960C537215C4DFB68B757191B248` |
| FTR binary | `B691F6C44AD1BA04E18D1D8C649ECD3F7F091075600C9D78F3CE5D6C930FA7BF` |

### Run only the real V5 smoke test

```powershell
$indic = '.\data\external\indic-venv\Scripts\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
$env:TELCO_FTN = (Resolve-Path 'data/external/indiclid-v1/ftn/indiclid-ftn/model_baseline_roman.bin').Path
$env:TELCO_FTR = (Resolve-Path 'data/external/indiclid-v1/ftr/indiclid-ftr/model_baseline_roman.bin').Path
$env:TELCO_INDICLID = '1'
try {
    & $indic -B -m pytest -p no:cacheprovider -qs tests/test_notebook_baselines.py::test_v5_smoke
} finally {
    Remove-Item Env:TELCO_INDICLID
}
```

### Validation boundaries

- No remaining execution blockers for the approved scope. Preserve the 32-record Yama regression until pipeline implementation. Do not infer full-dataset accuracy from either small model benchmark.
- Initial discovery failed on an obsolete M04 import and assertions. The tests now follow the selected API. The manual Yama demo imports thx01 only inside its main function.
- Tests write to temporary directories. These can retain raw records, review copies or model responses. Keep them private. Inspect skipped checks before comparing runs. Missing wordfreq skips the hybrid replay, while a missing versioned review now fails the snapshot check.
- No integration, dashboard work, model tuning or scientific changes were made. See the [implementation plan](IMPLEMENTATION_PLAN.md).
