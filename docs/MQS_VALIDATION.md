# Phase 5E · Master Quality Score validation

**2026-12-13 · Windows, Python 3.14.7, Streamlit 1.68.0.** The [approved v0.1 rubric](MASTER_SCORE_SPECIFICATION.md) is implemented in the standalone scorer, engine, CLI and dashboard. Validation covers software behavior. Scientific calibration remains open.

## Final results

| Outcome | Unique pytest cases |
|---|---:|
| Passed | 101 |
| Failed or errored | 0 |
| Skipped by inference guards | 5 |
| Deselected by scope | 8 |
| Collected | 114 |

Final run took 20.97 seconds with zero pytest warnings. The 101 passes include 23 standalone scoring cases, 8 engine scoring cases, 13 dashboard cases and 57 other regressions. Parameterized cases count by distinct pytest node ID. Earlier passes and reruns are not added to these totals.

- Five skips cover engine IndicLID and Yama inference, notebook V5 smoke and cached inference, and notebook cached Yama inference.
- Eight deselections cover two engine workbook baselines, hybrid and naturalness workbook runs, two annotation workbook cases, V5 workbook scripts and domain workbook arithmetic. These would process complete benchmark datasets.
- No real inference, full benchmark evaluations, installations or historical report regeneration occurred. Tests used synthetic inputs, controlled model responses, temporary outputs and Streamlit AppTest.

## Reproduction

Run in a PowerShell session from the repository root with the existing environment. Set all inference gates explicitly, even when local models are installed.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$env:TELCO_SMOKE = '0'
$env:TELCO_YAMA = '0'
$env:TELCO_INDICLID = '0'
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q -rs --tb=short --show-capture=no -k "not (default_baselines or second_workbook or hybrid_workbook or naturalness_workbook or annotation_workbooks or v5_workbook_scripts or domain_workbook_arithmetic)"
```

## Evidence and findings

| Check | Verified behavior |
|---|---|
| Original five metrics | `git diff --exit-code 92a7941 -- src/metrics src/models.py src/reviews.py src/indic_worker.py` returned 0. Review of the engine diff found only the optional scoring boundary and snapshot handling. No original metric formula, threshold or handler changed relative to the pre-MQS revision. |
| Execution isolation | The mocked dashboard evaluator ran once. Editing exploratory weights after the run did not invoke it again. The engine handler-count test and historical test with no handlers also passed. |
| Historical integrity | Read all 14 local run manifests twice with `rescore_manifest(path, {})`. Each pair of assessments matched. Thirteen were partial and one unavailable. No reference was supplied. Missing objectives, legacy versions and omitted metrics remain unresolved. |
| Frozen profiles | AppTest changed the exploratory weights and returned to the original assessment. The original manifest and frozen settings matched their initial values. Exploratory results stay provisional even with full weight coverage. |
| JSON export | Captured actual download payloads, parsed them and replayed both modes against the same synthetic manifest. Frozen replay used `freeze_profile(export["profile"])`. Exploratory replay used the profile dictionary. Assessments matched in full, including run identity, configuration, profile hash, evidence, warnings, contributions and bounds. |
| Missing evidence | A synthetic dashboard run showed 24.00–94.00 with a null full score. Pending M02 never contributed. In the standalone five-component example, pending review reserved 15% and yielded 69.50–84.50. Genuine measured zero remained numeric. |
| M04 | A documented annotation-free task gave M04 zero effective weight and M03 a 30/90 share under default weights. An engine N/A alone left weight unresolved. Missing justification blocked exclusion. |
| Input validation | All-zero weights, missing target minimum, incomplete or invalid reference proportions, malformed saved objectives and unsupported targets did not yield misleading full scores. |

The ordered aggregate SHA-256 fingerprint of the 14 historical files was identical before and after rescoring, `afdec82bb82c9007104c0fcaf18d11eee98bca3f566921afe4937a7dd737a505`. Sort `outputs/runs/*/manifest.json` by path, concatenate the binary SHA-256 digests of their bytes and hash that sequence. A different inventory will have a different fingerprint.

## Defect corrected

The initial existing suite passed 96 cases. Three new AppTest cases reproduced a crash when opening **Explore a copy** with an out-of-range target minimum, invalid reference shares or a null domain object. The editor now warns, clears the invalid objective in the copy and leaves M05 unresolved. Two additional cases verify valid integer proportions open as percentages in Streamlit. The calculations, saved assessments and underlying metric results are unchanged.

## Manual acceptance checklist

These browser steps are for operator acceptance. AppTest covered behavior programmatically. Visual appearance, keyboard access and actual browser downloads were not manually verified.

1. Start `.\.venv\Scripts\python.exe -m streamlit run dashboard.py`. Select **Overview** and an existing run. Do not start model evaluation. Check execution status separately from score state.
2. Open **Explore a copy** if shown. Adjust one weight, check effective weights and contributions, then reset. Set all weights to zero and verify an actionable error. Confirm the run ID and report count remain unchanged.
3. Inspect a pending-review or incomplete run. Expect a range with no scalar, or unavailable if there is no usable evidence. Check sampled-row warnings and M02 withholding. In an annotation-free profile, verify both justification fields are required before M04 redistribution.
4. With a compatible M05 run, select general-purpose scoring. Verify no automatic uniform choice. Try a custom total other than 100%, then a valid independent reference with provenance and intended use. Switch to a target and minimum and check the observed share and attainment.
5. Open a saved frozen assessment. Change weights in a copy and switch back. Compare the saved profile ID and configuration. Download the JSON and original ZIP, verify their run IDs match and replay the exported profile against the archived manifest.
6. Check the layout on narrow screens, tab order, error readability and navigation back to the original run.

## Limits

Keep the original manifest alongside exported JSON. The assessment is not a replacement for source data, model files or review records. A profile digest cannot prove when settings were registered or whether reference evidence is independent. Comparisons require compatible subsets, weights, versions, domain objectives and sampling protocols. Completion bounds hold available estimates fixed and do not quantify sampling uncertainty. No full-corpus quality or model-accuracy claim follows from these tests.
