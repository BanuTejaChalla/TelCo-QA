# Integration and dashboard plan

**Phase 2 baseline scope complete · 2026-12-12.** The audit is complete. The five proposed implementations are now the reference methods for baseline testing. See [baseline validation](BASELINE_VALIDATION.md) for commands, measured results, scope and blockers. Phases 3–5 remain proposals. Use [metric specifications](METRIC_SPECIFICATIONS.md) for behavior and [architecture](ARCHITECTURE.md) for proposed interfaces.

## 1. Resolve method choices and protect evidence

| Decision | Phase 2 reference | Scope and open questions |
|---|---|---|
| M01 | V5 IndicLID notebook. | Real FTN/FTR smoke tested in isolated Python 3.12. V3 has a different methodology. |
| M02 | Hybrid discovery and reviewed-cluster entropy. | Use the versioned [review snapshot](../data/reviews/metric_02/README.md). Dominant share remains historical. |
| M03 | Preserve V1 and original text. | Normalization can mask the formatting penalties. |
| M04 | Current availability API. | No columns gives N/A. Selected but wholly missing labels give evaluated zero. Reliability is outside this baseline. |
| M05 | Use notebook definitions for the complete measure set. Keep label-based statistics and Yama comparison separately identifiable. | Decide whether to permit label-only runs, target omission, absent targets, alternative reference distributions and single-category inputs. |
| Delivery | Build the shared engine and CLI first. Defer UI framework and deployment selection. | Confirm local versus hosted processing, data retention, hardware, model access and dashboard audience. |

**Evidence** — Method choices, dependencies, review fingerprint and test populations are recorded in the validation report. Preserve original decisions and tracked reports as inputs.

## 2. Establish executable baselines

- **Completed** — Added synthetic and workbook checks under `tests/`, repaired the obsolete M04 tests and deferred the demo's thx01 import. Tests direct report writes to temporary directories. The two older empty placeholders remain unused.
- **Completed** — Replayed M02 with the preserved review and wordfreq, compared M03 with the tracked summary and records, and verified M04 on both workbooks. Tested V5 with controlled responses and the M05 notebook with fixtures, full topic arithmetic and a cached CPU sample in both modes.
- **Completed** — Created an isolated Python 3.12.16 environment, recorded archive and model hashes and exercised real FTN/FTR on six fixture rows. Preserve the unexpected language predictions and slightly above-one raw scores as observations. Language accuracy remains unvalidated.
- **Completed** — Versioned all 546 review decisions and verified their hash. Corrected pandas dtype handling only after comparing old and new scorer results. All generated files matched byte for byte. The warning regression is now covered.
- **Deferred by decision** — Keep the 32-row labelled and unlabelled CPU benchmark. Run full Yama inference only after the unified pipeline is implemented, with an explicit dataset and target selection.

**Exit check met for the requested scope.** The validation report documents the tested environments, reproducible checks and model limitations. No permission for integration or dashboard work is implied.

## 3. Unify ingestion, results and deterministic methods

1. Parameterize dataset location and column mappings while retaining the default workbook path. Validate supported formats, missing columns, duplicate IDs and empty inputs. Keep a raw copy and stable row keys.
2. Establish the shared result and manifest contract. Represent null, inapplicable, pending review and failed states separately. Save results in isolated run directories with explicit schema versions.
3. Adapt M04 through its DataFrame API with output disabled and wrap M03 sentence evaluation and aggregation. Preserve original rounding and tier boundaries. Keep V5 model execution in the optional provider work below.
4. Separate hybrid discovery, review exchange and scoring. Confirm the English filter used, validate stale or contradictory decisions and show approval and eligibility counts. Estimate vocabulary memory before dense comparisons.

**Exit check** — Both workbooks load without manual source edits. A missing prerequisite affects only the relevant method. Rows retain identity, original spacing and duplicates. Repeated runs cannot overwrite each other.

## 4. Integrate optional models and orchestrate through main.py

- Separate V5 segmentation, model prediction, aggregation and reporting. Test rules and acceptance thresholds with deterministic fake responses before a real model check.
- Extract M05 distribution and target calculations independently of Colab. Replace uploads and prompts with supplied configuration or explicit pending selections. Implement prediction status handling, checkpoint validation and batch fallback. Keep original labels authoritative in labelled mode.
- Make `main.py` the CLI for the shared service. Support a full run, selected methods, review continuation and explicit run output. Include per-method progress, failure reasons, coverage and manifest location. Do not import the interactive export as a library.
- Compare real model smoke tests against a small reviewed sample when the runtime is available. Check cached and fresh runs separately. Record differences without treating confidence as accuracy.

**Exit check** — A single entry point attempts all five selected dimensions. With complete inputs and dependencies all five return appropriate results. In a core-only environment missing models and decisions are explicitly reported. A failed provider leaves completed reports readable.

## 5. Build and verify the dashboard

- Start with dataset selection, worksheet and column mapping, privacy controls, row counts and a preflight showing eligible methods, review requirements and model availability.
- Provide a run overview with method versions, state, coverage and named measures. Keep absent scores blank with reasons. Avoid an overall gauge pending a validated aggregation policy.
- Offer drill-down views for language/script distributions and segments, transliteration evidence and cluster review, naturalness component and issue filters, annotation completeness by field and row, and domain distribution with target comparison and prediction failures.
- Support review export/import, checkpoint progress, retry, run history and scoped downloads. Confirm that display filtering and target changes do not trigger unintended inference or change stored corpus results.

**Exit check** — CLI and dashboard display the same manifest values, units and denominators. Confirm accessible labels, keyboard operation, readable small-screen tables, partial results and safe export defaults.

## Acceptance cases and remaining coverage

This table is a design checklist. Only checks listed in the validation report have execution evidence. Historical V3 and dominant-share examples do not gate the selected methods.

| Area | Fixture and expected behavior under the inspected definitions |
|---|---|
| Input | Default first sheet retains 7,223 rows including 802 repeated texts. Second retains 19,868. Missing script blocks V3 only. No ID uses internal row identity. |
| M01 | V3 “team” with Latin declaration gives 100, with Telugu declaration 70. No extracted letters yields zero coverage. V5 supported confidence 0.60 is accepted, 0.59 rejected. Telugu rule segments stay outside model coverage. |
| M02 | Approved transitive A–B and B–C form one family. Counts 4 and 4 yield 50% dominant share and 0% entropy consistency. Counts 3 and 1 fail the default hybrid minimum. No review cannot yield a hybrid score. |
| M03 | Labels Telugu, English, Telugu give stability 0. Inserting an unknown between the first two leaves no triple and gives 100. Repeated whitespace costs 25 structure points once. Blank text is excluded. Test tier boundaries 60 and 80. |
| M04 | Two rows with complementary missing labels in two columns yield 50%, any 2 and all 0. No detected columns gives N/A. All missing in an explicit column gives 0 under current code. Preserve 0 and False. Test 60 and 90. |
| M05 | Counts 3 and 1 with smaller target give NDDS 81.13%, HHI 0.625, DCI 62.5%, DDA 75%, share 25%, gap −25 points, ratio 0.5, balance 50% and three additions for strict dominance. Also test ties, one category, partial labels, outside choices, all predictions failing and stale checkpoints. |
| Cross-run | Same inputs and settings retain stable row joins. Changed reviews, prompts or model revisions invalidate dependent results. Concurrent runs keep artifacts isolated. |

No threshold tuning, new scoring method, aggregate weighting, dashboard technology or deployment choice is implied by this plan.
