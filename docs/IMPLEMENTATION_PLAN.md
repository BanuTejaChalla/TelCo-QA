# Integration and dashboard plan

## Release validation

The CLI, Python API and dashboard now default to exploratory MQS. An available automatic M02 estimate contributes conditionally despite strict coverage warnings. Frozen research still requires reviewed V1. The measurement formula, family discovery, original profiles, default weights and cache boundaries remain intact. See [scoring policy](MASTER_SCORE_SPECIFICATION.md#automatic-m02-exploratory-extension) and [installation and use](../README.md). Earlier milestone descriptions record earlier eligibility rules.

Run the targeted command below under Phase 7 validation. The release run passed 94 tests, with four deliberate deselections, zero failures, no skipped tests and no pytest warnings. Additional checks cover low-coverage automatic agreement with all five components, research exclusion, missing and nonfinite values, saved-profile replay, weight changes and Streamlit export of coverage and warnings.

- Replayed the saved Dataset(2) M02-only sample without inference. The 1,000 records had 6,382 predicted types, 287 of 16,832 supported Roman occurrences (1.71%), 61,503 unresolved links and 193 oversized postings skipped. Agreement 56.7689821% contributed 8.5153473 points. Other metrics were omitted, so the result is partial with bounds 8.52–93.52. The SHA-256 of the original manifest remained `62d76b237299dbe9f761958a6587deaec5a8b47381df2cb57f681192d72d6a0e`.
- Repeated the constructed eight-row all-five fixture described below using existing labels and the prior caches. Both runs yielded provisional 82.75 with six cached IndicLID calls and no new M02 inference. No full-corpus or live Yama execution was needed. This checks implementation behavior only. It does not validate representativeness, linguistic equivalence or weight choices.

## Phase 7 validation

Automatic M02 is now the default in Python, CLI and Streamlit. V1 and V2 review are explicit choices. See [runtime and checkpoint details](ARCHITECTURE.md#automatic-m02-and-resumption) and [exploratory MQS policy](MASTER_SCORE_SPECIFICATION.md#automatic-m02-exploratory-extension). Earlier milestone descriptions record the defaults at the time of each milestone.

Targeted command from the repository root in PowerShell

```powershell
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q -rs --tb=short tests/test_m02_v2_integration.py tests/test_dashboard_mqs.py tests/test_engine_scoring.py tests/test_domain.py tests/test_engine.py tests/test_master_score.py tests/test_phase7.py -k "not default_baselines and not integrated_indiclid and not integrated_yama and not second_workbook"
```

Final result on 2026-12-13 was **91 passed, 4 deliberately deselected**, zero failures or skips and no pytest warnings. The deselections are the two full workbook tests and opt-in M01/Yama integrations. No historical report regeneration. The separate [Phase 7 fixtures](../tests/test_phase7.py) include new CSV and XLSX schemas, controlled sufficient and insufficient evidence, conflicting counts, dynamic weights, frozen profiles, explicit uniform and target objectives, and pre-run Streamlit configuration. Mocked workers resumed a 270-type vocabulary after 64 saved predictions. A simulated Yama interruption after 64 records reused that checkpoint and processed the final record. A Windows long-path failure was fixed by shortening the cache filename and checking the complete digest inside it.

**Bounded real smoke checks.** Four new Roman forms were decoded across two two-type probes using local IndicXlit and IndicLID. The automatic worker processed two one-type batches. Both spellings yielded చదువుకుంటున్నారు and the next pass needed zero new calls. The first probe completed inference but its Windows console could not display Telugu. UTF-8 replay verified the cached results. No accuracy claim follows. A temporary eight-row fixture repeated two cached spelling groups with two balanced existing domain labels and populated annotations. First-six-row model sampling, default weights and an explicit uniform objective produced a provisional 82.75 twice. All five handlers completed. IndicLID reused four then six segment calls. This is a workflow check on constructed data. Real Yama inference and large-scale performance were not measured.

**Local acceptance**

1. Upload CSV or Excel. Map the text column and available annotations. Leave automatic M02 selected without a review file. Select a small sample and an explicit M05 objective.
2. Check supported families, occurrence coverage and warnings. Confirm that low-coverage numerical agreement contributes to exploratory MQS and that absent agreement reserves its weight. Adjust exploratory weights and check that no metric reruns.
3. Repeat the same evaluation to check cache counts. Switch to V1 for CSV pair continuation or V2 for JSON family review. Defer, edit and confirm a family, then open Overview to verify the live revision. The original manifest stays unchanged.

**Phase 5E validated · 2026-12-13.** See [integration validation](INTEGRATION_VALIDATION.md), [Phase 2 reference checks](BASELINE_VALIDATION.md) and the [current architecture](ARCHITECTURE.md). The engine and CLI now cover all five selected methods. The Streamlit dashboard supports exploratory and frozen MQS assessments. Full model runs remain deferred.

## 1. Resolve method choices and protect evidence

| Decision | Phase 2 reference | Scope and open questions |
|---|---|---|
| M01 | V5 IndicLID notebook. | Real FTN/FTR smoke tested in isolated Python 3.12. V3 has a different methodology. |
| M02 | Automatic conditional agreement by default. | Explicit V1 retains the [review snapshot](../data/reviews/metric_02/README.md). V2 review stays outside MQS. |
| M03 | Preserve V1 and original text. | Normalization can mask the formatting penalties. |
| M04 | Current availability API. | No columns gives N/A. Selected but wholly missing labels give evaluated zero. Reliability is outside this baseline. |
| M05 | Use notebook definitions for the complete measure set. Keep label-based statistics and Yama comparison separately identifiable. | Phase 3.1B supports existing labels, optional targets and known zero-count Yama targets. MQS requires an explicit domain objective. |
| Delivery | Shared engine, CLI and local Streamlit interface delivered. | Confirm local versus hosted processing, data retention, hardware, model access and dashboard audience. |

**Evidence** — Method choices, dependencies, review fingerprint and test populations are recorded in the validation report. Preserve original decisions and tracked reports as inputs.

## 2. Establish executable baselines

- **Completed** — Added synthetic and workbook checks under `tests/`, repaired the obsolete M04 tests and deferred the demo's thx01 import. Tests direct report writes to temporary directories. The two older empty placeholders remain unused.
- **Completed** — Replayed M02 with the preserved review and wordfreq, compared M03 with the tracked summary and records, and verified M04 on both workbooks. Tested V5 with controlled responses and the M05 notebook with fixtures, full topic arithmetic and a cached CPU sample in both modes.
- **Completed** — Created an isolated Python 3.12.16 environment, recorded archive and model hashes and exercised real FTN/FTR on six fixture rows. Preserve the unexpected language predictions and slightly above-one raw scores as observations. Language accuracy remains unvalidated.
- **Completed** — Versioned all 546 review decisions and verified their hash. Corrected pandas dtype handling only after comparing old and new scorer results. All generated files matched byte for byte. The warning regression is now covered.
- **Deferred by decision** — Keep model inference to small samples. Full evaluation with M01 or M05 needs a separate decision even with the pipeline available.

## 3. Unified evaluation engine · delivered

- The CLI and Python clients share `src.engine.evaluate`. Both workbooks load through one interface with configurable columns, stable positional keys and a SHA-256 source identity. Each run has a separate manifest and CSV tables.
- M04, M03 and M02 use the complete input. M02 discovery runs in bounded blocks with exact edit distance. Verified review import supports partial work and resumption in another run.
- The V5 worker and local Yama provider use the notebook definitions without Colab. Default model scope is the first 32 rows. A missing dependency leaves other results available. Target selection remains explicit.
- Both workbooks were exercised through all five adapters. The second workbook requires new M02 review decisions. See the [validation report](INTEGRATION_VALIDATION.md) for population-specific results.

**Follow-up** — Retain original scores and existing tests. Agree on sample size and resource limits before larger inference. A future prediction cache would need the model revision, prompt, taxonomy, ordered input and mapping fingerprints. No checkpoint reuse is implemented.

## 4. Dashboard · delivered

Streamlit supports uploads, column mapping, evaluation, metric details, run history and downloads. M02 V1 review remains CSV-based. Experimental V2 adds family review on the M02 page. The user controls model scope. Hosted deployment, retention policies and full-corpus model inference remain outside the validated scope.

### Phase 6G · Experimental family review integrated

V1 was the default through 6G. See [architecture](ARCHITECTURE.md) for evidence limits, review storage and scoring. V2 family review has no dataset-wide scoring approval.

**Targeted validation.** 32 passed, no skips or warnings reported. Cached and simulated evidence only. The optional live isolated worker path remains untested in 6G.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q -rs --tb=short tests/test_m02_v2_integration.py tests/test_dashboard_mqs.py tests/test_engine_scoring.py
```

The [workload fixture](../tests/test_m02_v2_integration.py) selects seven previously investigated Dakshina spelling groups with cached evidence. Each group appears on three rows, yielding 21 rows and 66 occurrences of 22 types. V1 generated 24 review pairs. V2 proposed seven families spanning the identical 24 pairs. Simulating one whole-family decision each required seven decisions versus 24, a reduction of 17 (70.8%). This selected fixture favors complete families. The comparison counts first-pass decisions, excludes edits and return visits, and measures neither human time nor accuracy. Unresolved links elsewhere must be reported separately.

**Manual acceptance**

1. Start `streamlit run dashboard.py`. Upload the small cached workload fixture or a CSV or Excel sample with known cached variants. Map the column, select M02 only, verify V1 is preselected and switch to V2. Keep the new-token limit at zero.
2. Run and open M02. Check counts, contexts, canonical suggestions, model evidence and unresolved links. Defer a family and reopen the same run. Verify it persists without scoring. Confirm another after removing a spelling, retaining at least two. Check the conditional denominator and coverage. Reject a family and verify its occurrences stay outside the score.
3. Download the current family JSON. Re-evaluate the identical source with that file and verify the snapshot. Change the worksheet, column or source bytes and verify rejection. Check that a completed V2 review still has no MQS contribution, and that the original run and V1 review remain unchanged.

## 5. Master Quality Score · delivered

- **5A** Approved the [v0.1 rubric](MASTER_SCORE_SPECIFICATION.md) and evidence-handling amendments.
- **5B** Added standalone scoring, explicit domain objectives and immutable research profiles.
- **5C** Integrated optional scoring and read-only rescoring with the engine and CLI. Configured defaults live in `config/metric_weights.json`.
- **5D** Added Streamlit scoring controls, partial bounds, component evidence and downloadable JSON.
- **5E** Verified regression behavior, history integrity and export replay. Corrected the handling of malformed saved domain settings. See [validation and remaining manual checks](MQS_VALIDATION.md).

**Remaining scientific work** — Independently validate weight sensitivity, representativeness and agreement with expert judgements before interpreting MQS as predictive of downstream utility.

## Acceptance cases and remaining coverage

This table is a design checklist. See the integration and baseline reports for actual execution coverage. Historical V3 and dominant-share examples do not gate the selected methods.

| Area | Fixture and expected behavior under the inspected definitions |
|---|---|
| Input | Default first sheet retains 7,223 rows including 802 repeated texts. Second retains 19,868. Missing script blocks V3 only. No ID uses internal row identity. |
| M01 | V3 “team” with Latin declaration gives 100, with Telugu declaration 70. No extracted letters yields zero coverage. V5 supported confidence 0.60 is accepted, 0.59 rejected. Telugu rule segments stay outside model coverage. |
| M02 | Approved transitive A–B and B–C form one family. Counts 4 and 4 yield 50% dominant share and 0% entropy consistency. Counts 3 and 1 fail the default hybrid minimum. No review cannot yield a hybrid score. |
| M03 | Labels Telugu, English, Telugu give stability 0. Inserting an unknown between the first two leaves no triple and gives 100. Repeated whitespace costs 25 structure points once. Blank text is excluded. Test tier boundaries 60 and 80. |
| M04 | Two rows with complementary missing labels in two columns yield 50%, any 2 and all 0. No detected columns gives N/A. All missing in an explicit column gives 0 under current code. Preserve 0 and False. Test 60 and 90. |
| M05 | Counts 3 and 1 with smaller target give NDDS 81.13%, HHI 0.625, DCI 62.5%, DDA 75%, share 25%, gap −25 points, ratio 0.5, balance 50% and three additions for strict dominance. Also test ties, one category, partial labels, outside choices, all predictions failing and stale checkpoints. |
| Cross-run | Same inputs and settings retain stable row joins. Changed reviews, prompts or model revisions invalidate dependent results. Concurrent runs keep artifacts isolated. |

The original metric thresholds and formulas remain unchanged. MQS aggregates their evidence under a separately versioned rubric.
