# Master Quality Score (MQS) · approved specification v0.1

**Approved with evidence-handling amendments, implemented in Phase 5C, 2026-12-13.** MQS is a 0–100 index of fit to a declared Telugu–English dataset use case. A higher value means closer fit under that rubric. It is neither an estimated probability of correctness nor a certification of linguistic quality. Publish the component vector and evidence alongside every score. Opt-in scoring adds a separate assessment to the finished manifest. Metric formulas, reports and execution statuses are unchanged.

## Automatic M02 exploratory extension

Phase 7 adds a separate exploratory method `auto-7`. The reviewed M02 requirements below continue to apply to V1. V2 review remains unresolved. Default weights stay 10/15/30/10/35. Compare only like methods, sample scopes, taxonomies, objectives and policies. Automatic agreement and reviewed entropy measure different properties.

The [executable protocol](../src/m02_protocol.py) is a design choice, without empirical calibration. Require at least two distinct spellings in a direct-positive clique with uniformly Telugu classifications, matching gap-accepted IndicXlit anchors, at least five total occurrences and no adjacent withheld or tentative positive. Uncertain alternatives remain in the report. No singleton or transitive credit. For family counts c and n = Σc, distinct-occurrence agreement is Σ c(c−1) / [n(n−1)]. Report 100 times the n-weighted mean, null without support. This estimates agreement within selected families only. Family discovery can miss variants and inflate agreement.

**Release policy.** The exploratory default (`exploratory-conditional-v1`) includes finite automatic agreement from a compatible evaluated result after checking protocol identity, counts, denominators, coverage and recomputed agreement. The original `exploratory-7.1` evidence identifier remains in metric provenance for compatibility. Thresholds of two supported families, 10% Roman occurrence coverage, prediction beams for all selected types and zero dropped postings now act as warnings in default exploratory scoring. Coverage uses all extracted Roman alphabetic occurrences in scope, including English. Do not multiply the score by coverage. Zero is measurable. A missing, nonfinite or inconsistent value leaves the weight unresolved. An explicit stricter profile requirement still applies.

**Research safeguards.** The thresholds remain available for strict validation and have no empirical calibration. Frozen research (`research-frozen-v1`, exported mode `frozen`) continues to withhold automatic M02 even when all thresholds pass. It requires V1 review for an active M02 contribution. V2 remains outside MQS. All numerical exploratory results are provisional. Component warnings and counts travel with the assessment. Retain the scoring policy alongside the profile hash because identical weights can produce different eligibility under older policies.

## 1. Evidence and scope

Verified against [engine](../src/engine.py), [model adapters](../src/models.py), [IndicLID V5](../src/metrics/indiclid_v5.py), [Yama statistics](../src/metrics/yama_indic.py), [metric specifications](METRIC_SPECIFICATIONS.md) and local schema-1 manifests under `outputs/runs/`. The metric specifications describe earlier experiments too. Current M05 3.1B permits a single existing category, optional targets and unseen Yama targets. It separates original labels from generated labels. Historical labelled Yama comparisons and V3 language scores are outside this rubric.

The following are **verified inputs**. Names refer to `results.Mxx.measurements.<name>.value` unless otherwise specified. Check the matching unit, population and denominator. These synthesis rules are approved design choices, including the within-M01 exponents. [metric_weights.json](../config/metric_weights.json) is the authoritative source for runtime defaults. The table documents the v0.1 configuration.

| Component | Default | Input and population |
|---|---:|---|
| M01 Language and script fit | 10% | V5 language counts in `details.language_segment_character_distribution`, `latin_plus_telugu_character_share_pct` over alphabetic characters and `unicode_text_validity_pct` over all characters |
| M02 Transliteration consistency | 15% | Exploratory automatic `conditional_agreement` per the extension above, or V1 `consistency` over eligible reviewed occurrences |
| M03 Code-mix naturalness | 30% | `naturalness` over nonblank records, V1 |
| M04 Annotation availability | 10% | `availability` over selected annotation columns, each measured across records |
| M05 Domain representativeness | 35% | `details.distribution[].domain` and `record_count` over `coverage.primary_rows`, with `target_share` or `dda` usable under the conditions below |

**Freeze the evaluation profile before seeing results.** Record intended use, rubric version, weights, applicable tasks and exclusions, dataset digest and sheet, mappings, expected annotations, review policy, model versions, sampling plan, evidence requirements and M05 reference. Results from the same dataset must describe the same snapshot. Never choose a target, reference or exclusion because it raises the score.

## 2. Component scores

### M01 · Conditional language fit, script fit and text integrity

Let $c_l$ be `alphabetic_character_count` for predicted language $l$ in the V5 character distribution. Verify that the sum $D$ equals `coverage.segment_letters`. A missing category in a valid sparse distribution has count zero. A missing distribution is missing evidence. V5 maps rejected or unsupported predictions to Unknown. Keep accepted Other and every unexpected identified language in the denominator.

$$
K=D-c_{\mathrm{Unknown}},\quad
L=100\frac{c_{\mathrm{Telugu}}+c_{\mathrm{English}}}{K},\quad
S_1=(L\,S\,U)^{1/3}.
$$

Here $S$ and $U$ are the script-share and Unicode-validity percentages in the table. The equal-exponent geometric mean gives each dimension equal relative influence and reduces compensation for a weak dimension. A measured zero makes the result zero. Any zero required denominator (including $K=0$), invalid count or absent component makes M01 unresolved. V5's zero-denominator percentage helper cannot establish a measured zero. Do not drop an undefined factor.

- V5's `telugu_english_alphabetic_character_share_pct` uses **all** segment letters. Equivalently divide that unrounded percentage by $K/D$ to obtain $L$. Prefer counts. This conditions on identification so that abstention is not automatically classified as linguistic error. Report $K/D$, raw share and unknown count together. At full identification the two language shares coincide. A high conditional score can hide selective abstention.
- For sensitivity, replacing $L$ by the raw share or by $100(c_{\mathrm{Telugu}}+c_{\mathrm{English}}+D-K)/D$ gives two extreme assignments of unknown letters. These bounds address abstentions only. They cannot bound misclassification of identified letters.
- Keep `telugu_english_segment_share_pct`, `identified_language_segment_coverage_pct`, `model_segment_prediction_coverage_pct`, `script_character_detection_coverage_pct` and `mean_confidence_of_accepted_model_segments` as diagnostics. Segment and character populations differ. A script-only dataset can have no model segments. Preserve raw confidence outside [0,1] and unexpected predictions without clipping, rescaling or relabelling.
- Report `declared_script_agreement_pct` and comparable record count separately. This checks metadata agreement and is optional. Missing script declarations neither reward nor penalize the corpus.
- Telugu script contributes rule-derived language evidence. Romanized text can receive one incorrect language for a whole segment. Script and language evidence overlap. Unicode validity cannot establish readability. Even monolingual English can score 100. The scalar measures compatibility with the permitted language/script set, not bilingual balance, grammar or actual language identification accuracy.

### M02, M03 and M04 · Identity mappings

Use $S_2=\text{consistency}$, $S_3=\text{naturalness}$, $S_4=\text{availability}$ exactly as published in percent, including source rounding. No secondary averaging, tier conversion or reliability multiplier.

- M02 already occurrence-weights reviewed eligible cluster entropy scores. Retain candidate, reviewed, pending and eligible counts. Equal-frequency variants can legitimately score zero. Candidate similarity, dominant share and lexical correctness are different quantities.
- M03 already combines its five heuristics. Retain empty-row counts. A high heuristic score can coexist with poor language identification or punctuation-only text.
- M04 averages column availability. Preserve selected column names and record counts. All missing cells in an existing selected column can yield a real zero. Availability says nothing about correctness. Do not count generated M05 labels as original annotations.

### M05 · Alignment to intended use

Use one declared label source throughout. Existing mode counts all trimmed nonblank labels, including those on blank-text rows. Yama mode counts successful predictions only. Report source, taxonomy version, mapping, input, sampled, attempted, successful, missing and unsampled populations where relevant. A 100% sample success rate does not imply full-corpus coverage. Retain unexpected categories. No agreement or confidence term enters MQS.

**General-purpose profile.** Declare a reference distribution $q$ representing intended use, for example an independent deployment sample with documented period and provenance or an explicitly designed mix. Require nonnegative finite proportions summing to one. Align labels on a predeclared common taxonomy with an explicit mapping for extra labels. Keep zero counts for expected but absent categories. Never discard unmatched mass or define $q$ from the evaluated counts. If mapping is ambiguous or reference missing, leave M05 unresolved.

For $N=\sum_i n_i>0$ matching primary rows and $p_i=n_i/N$, use distribution overlap

$$
S_5=100\left(1-\tfrac12\sum_i |p_i-q_i|\right)
   =100\sum_i\min(p_i,q_i).
$$

A perfect match scores 100 and disjoint support scores zero. This aggregation uses existing counts and leaves DDA unchanged. Existing `dda` equals this score only when the intended reference is uniform over exactly the observed support. Uniformity requires a stated purpose. With one observed class DDA is 100 even if a four-class uniform reference gives only 25.

**Target-domain profile.** For a preselected target $t$, use $p_t=\text{target_share}/100=n_t/N$. Declare a minimum desired proportion $0<\tau\le1$ before evaluation.

$$
S_5=100\min(1,p_t/\tau).
$$

This measures attainment of a minimum. Surplus earns no bonus or penalty. A pure-domain objective explicitly sets $\tau=1$, giving the existing target share percentage. For a required exact mix, use distribution overlap instead, optionally on target versus rest with $q=(\tau,1-\tau)$. Record which objective applies. A target name alone does not establish a minimum. No implicit threshold or uniform fallback.

Validate against `details.domains`. A known zero-count Yama choice scores zero under the minimum objective. A target absent from the existing-label taxonomy is invalid under 3.1B, not evidence of zero. A valid target may be scored from saved counts without inference. With no target, a declared general reference suffices. With neither objective specified, retain general statistics and leave the component unresolved.

Keep `ndds`, `entropy`, `hhi`, `dci`, `equal_share`, `target_gap`, `target_ratio`, `target_balance` and `additions_for_dominance` descriptive. HHI and DCI encode the same concentration. Target balance rewards proximity to the observed equal share and can penalize a successful specialist dataset. Adding these terms would duplicate evidence or change the objective.

## 3. Aggregation, missing evidence and score states

Let $w_i$ be finite, nonnegative configured weights, with at least one positive. Relative weights need not sum to 100. A predeclared zero disables a dimension and changes the profile. Reject invalid configurations. Among positive weights, remove only documented genuine inapplicability to obtain applicable set $A$. Let $E\subseteq A$ have valid scores, including clearly flagged provisional estimates.

$$
W=\sum_{i\in A}w_i,\qquad a_i=w_i/W,\qquad
MQS=\sum_{i\in A}a_i S_i\quad\text{only when }W>0,\ E=A.
$$

Each remaining weight increases proportionally after genuine exclusion. Each contribution is in points. A convex combination stays in [0,100]. Do not multiply by sample size, confidence, review fraction or missingness. Use full available precision until final display to two decimals. Reject nonfinite or out-of-range scores and inconsistent denominators rather than clipping them.

| Evidence | Treatment |
|---|---|
| Genuine inapplicability | Require recorded task rationale and evidence. Examples include M04 for an intentionally annotation-free task or M02 when completed assessment establishes no relevant transliteration phenomenon. Remove its weight. |
| Engine `not_applicable` | Inspect the reason. Missing required annotation columns, insufficient frequency despite relevant variants or an empty required domain column leave evidence unresolved. Absence of candidates alone cannot prove absence of variation. |
| Unavailable, omitted, failed, blocked, pending review | Keep applicable weight reserved. Include the reason, including missing models or an unselected metric. Never use incomplete review subsets. Historical pending targets require a valid objective and sufficient compatible counts. |
| Evaluated, positive required denominators | Use the score even if zero. Require M02 pending pairs to be zero. Record coverage specific to each method. |
| Sampled or incomplete evidence with a valid score | Include at configured weight and flag provisional. Detect `sample_rows < input_rows`, incomplete M01 identification, missing M05 labels, failed predictions or other material evidence gaps. Flag unresolved prediction anomalies for review. If a predeclared minimum evidence requirement fails, withhold that component instead. |

A method's defined population matters. M03 excludes empty rows by design. M02 eligible occurrences need not cover all tokens. M04 missing cells are measured outcomes. These distinctions alone do not make a run sampled. No universal sample-size or model-confidence cutoff is proposed.

Apply these rules in order, independently of the engine's run status.

1. **Unavailable** — invalid profile, $W=0$, or no valid positive-weight contributions. Return null, with reasons.
2. **Partial** — some applicable scores are unresolved and some usable. Return null for the full MQS. Retain any sampling flags. Report known points $B=\sum_{i\in E}a_iS_i$, weight coverage $C=\sum_{i\in E}a_i$ and conditional completion range $[B,B+100(1-C)]$. This holds available estimates fixed and is not a confidence interval. Never promote $B/C$ to MQS.
3. **Provisional** — all applicable scores exist and either the settings are exploratory or at least one component has a provisional flag. Display the weighted estimate with limitations. An ordered prefix has no guaranteed population representativeness.
4. **Complete** — all applicable scores exist and satisfy the frozen evidence protocol without provisional flags. This denotes protocol completion only. A reduced applicable set can be complete for its stated use.

Report state, profile ID, original and effective weights, exclusions and reasons, component versions, scores, denominators, coverage, warnings, contributions, unresolved weight and any bounds. Distinguish a true zero from null. Missing applicability decisions default to unresolved.

## 4. Worked checks

**Manifest-based illustration, not a benchmark result.** Local run `0df2eb…` reports 32 of 7,223 rows for M01. Of 892 segment letters, 560 are labelled Telugu, 55 English and 25 Unknown. Thus raw share is 68.95%, $L=100(615/867)=70.93\%$, and $S=U=100$ give $S_1=89.18$. Model acceptance is 30/32 segments, a different denominator. Unexpected non-target predictions stay in the counts.

The same run gives 19.60 over 9,191 reviewed occurrences, 90.79 over 7,223 nonblank rows and 100 over two annotation columns. For illustration only, suppose a prespecified uniform reference matched the seven observed categories exactly. The existing all-row DDA of 60.291529 would apply.

$$
0.10(89.18367)+0.15(19.60)+0.30(90.79)+0.10(100)+0.35(60.291529)
=70.20\ \text{(rounded, provisional)}.
$$

Without that hypothetical reference or another approved objective, the same evidence yields **partial**, 65% weight coverage and [49.10, 84.10]. The engine's complete status alone cannot authorize the hypothetical score.

**Purpose sensitivity.** For counts (60,30,10) and reference (0.50,0.30,0.20), overlap is 90. A first-domain minimum of 80% gives 75. With a minimum of 50% it gives 100. These are distinct questions about identical data.

**Exclusion versus missing work.** For synthetic full-evidence scores (80,60,90,100,70), default MQS is 78.50, complete. If M04 is genuinely outside scope, the remaining weights are (10,15,30,35)/90 and MQS is 68.50/0.90 = 76.11. If instead all five apply and M02 awaits review, coverage is 85%, known points are 69.50 and the partial range is [69.50,84.50]. A blocked M02 alone in an M02-only profile gives unavailable. Local run `ac4d5c…` illustrates why review and sampling flags coexist, with 122,269 pending pairs and 32 successful Yama predictions from 19,868 rows.

## 5. Comparisons and limitations

- Compare scores directly only under the same rubric, active subset, normalized weights, component versions, annotation definitions, review standards, domain source, taxonomy, reference or target objective, and compatible population and sampling protocols. Label changes in dataset composition and coverage. Never rank partial ranges as point estimates.
- For differing profiles, compare shared components first. If sufficient evidence remains, rescore both under one common, justified profile and label that analysis separately. A common-subset analysis answers a narrower question. Do not erase a failure by retrospectively declaring it inapplicable. Differences in references or target minima cannot be fixed by merely rescaling the final number.
- The default weights are configurable priorities, **not empirically validated scientific weights**. A ten-point change in M05 moves the default total by 3.5 points versus one point for M01. The additive rule permits compensation. M01 and M03 share script evidence, and a topic field may contribute to M04 and M05. Inspect individual results for unacceptable weaknesses.
- The conditional M01 interpretation and equal exponents are approved. For each study, predeclare domain references or minima, exclusion authority, evidence sufficiency rules and the weight profile. Validate against independent Telugu–English expert judgements and downstream tasks. Check model errors by script, label-source bias, missingness, review reproducibility and ranking stability across plausible weights and reference mixes. Use representative sampling for population claims. No pass bands, accuracy claims or uncertainty calibration are established here.

## 6. Phase 5C interfaces

[Engine](../src/engine.py) scoring defaults to exploratory with the default weights and no implied domain objective. Explicit `scoring=None` requests a metrics-only manifest. The engine completes all selected metrics and sets `status` and `finished` before passing an isolated JSON snapshot to the [standalone scorer](../src/master_score.py). This makes in-memory numbers equivalent to persisted JSON. No metrics run twice.

```python
from src.engine import Options, evaluate, rescore_manifest
from src.master_score import freeze_profile

# Illustrative minimum for a hypothetical study. Choose before seeing data.
settings = {
    "purpose": "Sports language study",
    "sampling_plan": "First 32 rows for model inference",
    "review_policy": "Require decisions for all candidate pairs",
    "domain": {"source": "existing", "target": "Sports", "minimum": 0.8},
}
frozen = freeze_profile(settings)
run = evaluate("study.csv", options=Options(domain="topic"), scoring=frozen)
assessment = run["master_score"]
exploration = rescore_manifest(run, settings)
historical = rescore_manifest("archive/manifest.json", frozen)
```

- Ordinary settings dictionaries are exploratory even when their values match a frozen profile. Freeze before evaluation and archive `frozen.canonical`. A frozen profile requires `purpose`, `sampling_plan`, `review_policy` and a valid objective for active M05. The profile hash identifies the settings. It cannot prove registration time, reference independence or external evidence quality. Retain study-specific context under `metadata`.
- Optional `weights` replaces all five defaults. Use `exclusions[code]` with both `reason` and `evidence`. Failed, blocked or pending results override conflicting exclusions. V1 M02 requires zero pending pairs and matching positive reviewed and candidate counts. Engine `not_applicable` alone reserves weight. Empty evidence is distinct from a measured zero.
- `evidence[code].min_denominator` applies to identified segment letters, eligible reviewed occurrences, nonblank rows, annotation columns or primary labels respectively. `require_full: true` withholds a flagged component. The engine retains original coverage, warnings, measured values, component flags, provenance and M01 abstention bounds. Review substantive anomalies separately even when no automated flag fires.
- M05 `source` must match the recorded label source. For general-purpose scoring replace the example domain with a predeclared object such as `{"source":"existing","reference":{"Sports":0.3,"News":0.7},"provenance":"Study design section 4"}`. Include every reported category or map it explicitly via `mapping`, including zero-count Yama choices. Never infer a reference or minimum from observed results, engine `target` or CLI `--target`. Missing objectives leave exploratory M05 unresolved.
- Read execution status from `run["status"]` and scoring status from `run["master_score"]["state"]`. Use `mqs` only when non-null. For partial scores, `weight_coverage`, `unresolved_weight` and component `effective_weight` are fractions. `known_points`, `completion_range` and component `contribution` are points. Unexpected scoring exceptions or nonfinite output produce an unavailable assessment with a reason. The original metric results survive.
- `rescore_manifest(source, scoring=None)` accepts a manifest dict or file path and returns only a detached assessment. Without settings it reuses the saved profile as an exploratory copy, falling back to defaults. Pass `{}` for fresh defaults. Supply the archived frozen profile for research replay. It reads no dataset and writes no files. Historical metrics with incompatible versions or missing measurements remain unresolved. The standalone `score_manifest(manifest, profile=None)` API remains available for JSON-native dictionaries.

### CLI

```powershell
python main.py --input study.csv --domain topic --scoring settings.json
python main.py --input study.csv --domain topic --m02-version v1 --review review.csv --frozen-profile archived-profile.json
python main.py --rescore archive/manifest.json --scoring settings.json
```

`--scoring` reads a settings object. `--frozen-profile` reads the archived canonical string and validates it without creating a new research profile. Choose one. Normal evaluation prints the score state separately and retains metric-based exit codes. `--rescore` prints only the assessment JSON to stdout and returns 1 for an unavailable assessment. Invalid CLI inputs can fail before evaluation starts.
