# Phase 6F · Transliteration family recovery and scoring validation

**Decision · retain V1.** On the previously examined Dakshina panel the new pass preserved all 40 Phase 6E links and recovered another 19, with no observed cross-reference merges. Only 23 of 88 multi-form reference families were fully recovered. Conditional spelling diagnostics remain appropriate for independently resolved families. Withhold a production M02 V2 score.

## Evidence and limits

All figures are **development results**. The [runner](../experiments/m02_v2_family_scoring.py) uses the [6C frozen classifier](M02_V2_HYBRID_RESULTS.md), [6D sample, model cache and structural checks](M02_V2_INDEPENDENT_VALIDATION.md) and [6E language evidence](M02_V2_LANGUAGE_IDENTIFICATION.md). Rules and error analysis share the same panel. Repeated evaluation checks reproducibility only.

The previously sampled Dakshina lexicon contains 256 Roman forms, 111 assigned native spellings, 23 singleton spellings and 216 within-spelling links. Group by native spelling **only for evaluation**. Shared spelling is a narrow reference, with ambiguous alignments filtered in 6D. It cannot resolve homographs, semantic identity, natural token frequencies or equivalent alternative native spellings. CMTET-LID supplies independent token-language tags, without family decisions. Neither source provides a complete mixed-language family partition.

## Where the links went

Count each reference link once in the following diagnostic order. Structural checks precede language for attribution, even though 6D checks language first in code. Conjunctive decisions are unchanged.

| Stage | Newly lost | Still present | Explanation |
|---|---:|---:|---|
| Retrieval |12|204|3,094 candidate pairs, no posting overflow |
| Hybrid classification |90|114|26 distinct, 45 weak overlaps, 15 uncertain decodes, four short inputs |
| Whole-component clique |30|84|A missing or nonpositive edge disqualifies unrelated direct edges in the same component |
| Decoder gap |21|63|At least one member lacks an accepted hypothesis |
| Common top spelling |15|48|Accepted top spellings disagree |
| 6E language |8|40|All members must be Telugu. With 6D FTR instead, 30 of the 48 are lost |

Before ordering these checks, 54 of the 114 direct positives failed language somewhere in their component, including overlaps with structural failures. The language labels were 178 Telugu, 42 uncertain, 27 other and nine English. These are predictions on human-aligned forms. No label correction was applied.

### One-check ablations

Starting from 6E, omit one requirement while retaining the others. For diagnostics count direct positive edges only. Ignoring completeness never authorizes transitive closure. No external cannot-links were supplied on this panel. Synthetic tests exercise them separately.

| Change | TP | Gain | Recall | F1 | Families any / complete |
|---|---:|---:|---:|---:|---:|
| None |40|0|18.52%|31.25%|25 / 22|
| Ignore whole-component completeness |44|4|20.37%|33.85%|27 / 22|
| Ignore gap, require identical raw top |41|1|18.98%|31.91%|26 / 22|
| Ignore top equality, retain gap |46|6|21.30%|35.11%|31 / 24|
| Ignore language |48|8|22.22%|36.36%|31 / 24|
| Keep strict evidence inside smaller complete groups |58|18|26.85%|42.34%|41 / 22|
| Smaller groups plus anchored beam support |59|19|27.31%|42.91%|42 / 23|

Every row had zero observed false links and 100% observed precision on this panel. The first four gains are unique failures. Of the 74 withheld proposals, 55 fail multiple checks. The final two rows change the unit of validation. The strongest result is that rejecting an entire component discards otherwise supported subgroups. The evidence for relaxing decoder requirements is much weaker. Keep the strict smaller-group variant as a comparator for future independent validation.

## Recovery protocol

1. Reuse sorted direct positive edges from spelling-only 6C. Remove explicit cannot-links. Prioritize equal nonempty gap-passing hypotheses, then use lexical pair order for deterministic ties. No reference labels enter construction.
2. Start each predicted Telugu type alone. Merge two groups only when every cross-edge is a direct positive, all accepted hypotheses agree on one nonempty anchor and each member has that anchor within its top three. This permits a small-gap member supported by an anchored neighbor. Reject unions containing conflicting accepted canonicals. Missing, negative, blocked or abstained edges cannot be bridged. Never count a singleton. Greedy ties can select a suboptimal partition.
3. Retain uncertain forms as unresolved. Suggest an attachment separately only with an accepted matching key, English Zipf below 2 (6E conflict cutoff), direct links to every member and exactly one compatible anchored group. Suggestions do not join groups, anchor subsequent merges, or earn consistency credit. Multiple suggestions are alternatives to inspect, without a claim of joint compatibility. English, other, missing and conflicting type labels are excluded. These evidence tiers are uncalibrated.
4. Evaluate the returned link sets against the external reference. No neural inference or propagation from annotated answers. Even a complete clique can be consistently wrong.

### Matched comparisons

These are replays on the **same** panel. The 6C row is its no-context pair classifier, separate from the historical reviewed-pair experiment. Precision = TP / proposed, recall = TP / 216, F1 = 2TP / (216 + proposed). Family coverage counts reference groups with any correct direct link and with every reference link recovered. Neither count certifies an exact partition. Abstentions count 898 undecided candidate pairs plus withheld direct positives out of 3,094. The last column restricts abstentions to reference positives. Twelve unretrieved links and 26 explicit negatives remain recall misses outside these counts.

| Method | TP / false links | Precision | Recall | F1 | Any / full of 88 | Abstentions | Positive abstentions |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6C proposals |114 / 0|100%|52.78%|69.09%|69 / 39|898|64|
| 6D FTR + strict |18 / 0|100%|8.33%|15.38%|14 / 12|994|160|
| 6E hybrid + strict |40 / 0|100%|18.52%|31.25%|25 / 22|972|138|
| 6F accepted |59 / 0|100%|27.31%|42.91%|42 / 23|953|119|
| Sensitivity including two suggestions |61 / 0|100%|28.24%|44.04%|42 / 23|951|117|

**Mixed-language check.** Reused both previously inspected 6E CMTET-LID splits (512 and 256 occurrences). Use predictions for inference, quarantine types with conflicting uses, and flag a proposal if either endpoint has any human English tag. Among nine and four raw proposals, 6E retained one and zero, 6F retained two and zero, with zero flagged links throughout. No suggestions arose. Adding the 93 nonoverlapping English distractor types from the later split to Dakshina retained 40 strict links, 59 recovered links and two suggestions, none involving those types. This stress test excludes shared spellings across panels and has very few hard negatives. It establishes neither a reduction in English contamination nor mixed-family precision. The [original 6C review panel](M02_V2_HYBRID_RESULTS.md#discovery-coverage-and-errors) already documents false merges on a different task. Jointly annotated natural occurrences, contextual families and hard negatives remain a validation blocker.

## Scoring reliability

Reuse the 6C occurrence-weighted diagnostics for independently resolved, disjoint families. With n ≥ 2 occurrences, counts c, k spellings and proportions p = c/n, A = Σ c(c−1)/[n(n−1)], D = max p and E = 1 − H₂(p)/log₂ k. A samples distinct occurrences without replacement. D measures majority share. E measures concentration relative to the observed number of spellings. For an independently verified repeated single spelling E = 1. Weight by eligible n and scale by 100. Coverage is eligible occurrences divided by all supplied occurrences. Preserve null when none qualify. Unsupported singletons, unresolved groups and tentative assignments receive no credit.

**Controlled counts only.** No natural frequencies were inferred from the lexicon. Two-family scenarios use 9:1 and 5:5. The merged case combines all four forms.

| Scenario | A | D | E | Coverage |
|---|---:|---:|---:|---:|
| Verified repeated single ×10 |100|100|100|100%|
| Unsupported single or split 9 and 1 |—|—|—|0%|
| Balanced 1:1 |0|50|0|100%|
| Balanced 500:500 |49.95|50|0|100%|
| 8:2 |64.44|80|27.81|100%|
| Miss one minority occurrence, 8:1 |77.78|88.89|49.67|90%|
| Both families |62.22|70|26.55|100%|
| Balanced family unresolved |80|90|53.10|50%|
| Dominant family unresolved |44.44|50|0|50%|
| Incorrectly merged |29.47|45|13.28|100%|
| 2:2 plus 200 unresolved occurrences |33.33|50|0|1.96%|

The same 50% coverage can shift agreement by ±17.78 points. Losing one minority occurrence raises A by 13.33 points. Even 100% apparent coverage can conceal a false merge. D ignores minority composition, E is sensitive to observed support, and A depends strongly on small family sizes. Retain A as a conditional description alongside D, E, eligible counts, unresolved evidence and discovery coverage. No extrapolation from the observed families, calibrated uncertainty interval, automatic full score or coverage multiplier is justified. The synthetic sensitivity rows are scenarios, not statistical confidence bounds. The runner returns null dataset scores.

## Reproduction and cost

Use the existing [6E caches](M02_V2_LANGUAGE_IDENTIFICATION.md#reproduction) and core environment. Run from the repository root.

```powershell
.\.venv\Scripts\python.exe -B -m experiments.m02_v2_family_scoring
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q --tb=short tests/test_m02_v2_family_scoring.py tests/test_m02_v2_language_identification.py tests/test_m02_v2_independent_validation.py tests/test_m02_v2_hybrid.py
```

One cached run measured 0.183 s loading evidence and computing language decisions, 0.194 s retrieving and classifying the reference candidates, 1.53 ms recovering families, and 0.682 s total in main including mixed checks and scoring. Excludes Python startup, imports and original neural decoding. No new inference, downloads or training. Search uses 6C capped postings, graph-local checks and within-reference pairs only. Costs can grow on dense components.

**55 targeted tests passed** with no reported warnings or skips. Tests cover contradictions, blocked links, missing edges, English contamination, uncertain attachments, deterministic ordering, attribution and score sensitivity. Production remains blocked by low recall, uncertain precision on hard negatives and unmeasured selection bias on real frequencies. A fresh, independently annotated mixed-language family sample is needed before choosing safeguards or a final scoring protocol.
