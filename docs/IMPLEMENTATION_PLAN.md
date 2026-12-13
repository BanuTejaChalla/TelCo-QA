# Integration and dashboard plan

**Phase 5E validated · 2026-12-13.** See [integration validation](INTEGRATION_VALIDATION.md), [Phase 2 reference checks](BASELINE_VALIDATION.md) and the [current architecture](ARCHITECTURE.md). The engine and CLI now cover all five selected methods. The Streamlit dashboard supports exploratory and frozen MQS assessments. Full model runs remain deferred.

## 1. Resolve method choices and protect evidence

| Decision | Phase 2 reference | Scope and open questions |
|---|---|---|
| M01 | V5 IndicLID notebook. | Real FTN/FTR smoke tested in isolated Python 3.12. V3 has a different methodology. |
| M02 | Hybrid discovery and reviewed-cluster entropy. | Use the versioned [review snapshot](../data/reviews/metric_02/README.md). Dominant share remains historical. |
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

Streamlit supports uploads, column mapping, evaluation, metric details, run history and downloads. M02 review remains file-based. The user controls model scope. Hosted deployment, retention policies and full-corpus model inference remain outside the validated scope.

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
