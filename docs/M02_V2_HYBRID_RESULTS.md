# Phase 6C · Hybrid M02 V2 experiment

**Decision · 2026-12-13.** Keep V1. The fixed hybrid improved recall and F1 on this evaluation panel and its largest word-disjoint component. On that component it found eight additional approved links at the cost of one additional false merge versus the phonetic control. There is no approved precision-loss tolerance or independent external holdout. This experiment does **not** establish acceptable precision for automatic merging. No corpus consistency or MQS claim follows.

## Protocol and independence

The [standalone experiment](../experiments/m02_v2_hybrid.py) predicts links before loading any reviewed decisions. No training, fitted thresholds, dictionary of decisions, label-dependent blocking or threshold sweep. Rules were fixed before the first hybrid measurement and unchanged after inspecting errors. A second run adding family diagnostics reproduced all counts and errors. The experiment follows the [design](M02_V2_DESIGN.md) and uses the [pilot](M02_V2_PILOT_RESULTS.md) without any new neural inference.

- The unlabelled Phase 6B prediction cache contains 262 unique keys (256 review endpoints plus six other probe types). The input universe consequently reflects prior V1 candidate selection. The missing full vocabulary can change bucket sizes and retrieval. **All labels were held out from fitting**, but previously published evaluations exposed this panel. Treat these as fixed-rule regression results, never a new blind benchmark.
- For an additional component holdout, join endpoints of **every** review edge, including negatives and unsure. Take the largest connected component by token count, breaking ties on smallest spelling. This choice uses graph structure only. It has 171 types, 481 definite decisions and one unsure. The other 28 components have 85 types and 64 decisions. No token or review edge crosses partitions. Neither partition was used for tuning. The giant component carries 48 of 51 positives. Its complement is too small in positives for stable estimates.
- No model-independent token-language labels exist for these endpoints. All panel runs are spelling-only diagnostics. The optional language gate requires independently validated Telugu evidence on both types if a map is supplied. Missing, ambiguous or non-Telugu entries then abstain. Do not populate it from script outputs or V5 segment predictions. No unverified token is counted toward a dataset grade.
- The separate V1 **unreviewed** export supplied pair-level context Jaccard only after retrieval. Its decision column was blank and the loader rejects populated decisions. It covers the same selected pairs, so context availability is biased. The no-context run measures dependence on that evidence. For new data, `from_texts` accepts an arbitrary iterable from the mapped column, counts Roman forms and builds V1 neighboring-token context sets. The caller supplies a matching prediction cache. No benchmark path or word exceptions are built into discovery.

## Retrieval and decision rules

Build inverted postings for V1 phonetic keys, consonant skeletons of at least two characters, NFC Telugu beam strings, words and their one-character deletions, and Roman trigrams. Use Roman forms of length 2–32. Discard an entire posting above 32 types. Deduplicate pairs from retained postings. With P token-to-key memberships and cap b, posting comparisons are bounded by O(Pb), plus key construction, sorting, edit distance and context work. No dense vocabulary similarity matrix. Posting overflow may suppress positives. Missing retrieval is never an automatic true negative.

For an eligible pair use the first applicable rule. Independent language gating, if enabled, and abstention below three characters precede these rules.

1. Propose a link for equal V1 phonetic keys.
2. Propose a link for equal non-null Phase 6B gap-passing hypotheses and V1 normalized edit similarity ≥0.68.
3. Abstain if either Telugu candidate list is empty. Otherwise require edit ≥0.75 for either contextual override. Accept when one top output appears in the other's top three and context Jaccard ≥0.10, or when consonant skeletons match and Jaccard ≥0.50.
4. Abstain on remaining overlapping alternatives or an uncertain decoder output. Otherwise predict distinct.

The skeleton removes vowels from the phonetic key. Edit cutoffs and the lower context cutoff come from V1 evidence rules. The stronger overlap cutoff is an experimental majority-overlap requirement. The pilot gap is 0.10 mean log-score units. None is a calibrated probability. A proposed link does not authorize transitive clustering.

## Measured results

The V1 comparator is the existing **phonetic-key equality control** from Phase 6A, not an automated version of V1's human decisions. IndicXlit-only uses Phase 6B gap-gated equality. Both controls directly compare listed pairs. They have no independent retrieval stage. End-to-end recall divides TP by all reviewed positives, including abstained and unretrieved positives. F1 = 2TP / (TP + FP + positives). Coverage counts binary decisions over definite pairs. The single unsure decision is excluded everywhere.

### Full panel · 51 yes and 494 no

| Method | TP / FP / FN / TN on decided pairs | Precision | Recall | F1 | Coverage | Abstained | Unretrieved |
|---|---|---:|---:|---:|---:|---:|---:|
| Phonetic | 30 / 1 / 21 / 493 | 96.77% | 58.82% | 73.17% | 100% | 0 | 0 |
| IndicXlit | 19 / 0 / 24 / 426 | 100% | 37.25% | 54.29% | 86.06% | 76 | 0 |
| Hybrid without context | 31 / 1 / 16 / 423 | 96.88% | 60.78% | 74.70% | 86.42% | 73 | 1 |
| Hybrid | 38 / 3 / 12 / 422 | 92.68% | 74.51% | 82.61% | 87.16% | 69 | 1 |

**Retrieval** proposed 2,350 of 34,191 possible pairs (6.87%) and discarded two oversized postings. It recovered 51/51 reviewed positives and 545/546 reviewed pairs including unsure. The missing negative was `prathi / prithvi`. This 100% candidate recall applies only to known positives. Recall outside V1's generator remains unknown.

**Classification** accepted 38/51 retrieved positives (74.51%). Among decided positives it recovered 38/50 (76%). One positive and 68 negatives were abstained (12.66% of definite pairs). Including the retrieval miss, 70/545 had no decision. Against the phonetic rule the hybrid gained 15.69 percentage points recall and 9.44 F1 points, losing 4.09 precision points. Context added seven true and two false links beyond the context-free version.

### Component holdout and conflict sensitivity

| Slice | Method | Precision | Recall | F1 | Decision coverage | Abstained / missed retrieval |
|---|---|---:|---:|---:|---:|---:|
| Largest component | Phonetic | 96.43% | 56.25% | 71.05% | 100% | 0 / 0 |
| Largest component | IndicXlit | 100% | 37.50% | 54.55% | 91.06% | 43 / 0 |
| Largest component | Hybrid without context | 96.55% | 58.33% | 72.73% | 91.27% | 42 / 0 |
| Largest component | Hybrid | 94.59% | 72.92% | 82.35% | 91.89% | 39 / 0 |
| Other components | Hybrid | 75% | 100% | 85.71% | 51.56% | 30 / 1 |
| Conflict quarantine | Phonetic | 96.43% | 62.79% | 76.06% | 100% | 0 / 0 |
| Conflict quarantine | IndicXlit | 100% | 37.21% | 54.24% | 84.66% | 75 / 0 |
| Conflict quarantine | Hybrid without context | 96.55% | 65.12% | 77.78% | 85.07% | 72 / 1 |
| Conflict quarantine | Hybrid | 91.43% | 74.42% | 82.05% | 85.89% | 68 / 1 |

Largest component hybrid TP/FP/FN/TN = 35/2/12/393. Candidate recall 48/48, selective recall 35/47. Relative to phonetic, F1 improved 11.30 points and recall 16.67 points, with 1.83 points lower precision. Relative to IndicXlit, F1 improved 27.81 points and recall 35.42 points, with 5.41 points lower precision. The remaining components contributed just three true links and one false merge. A precision floor must be agreed independently of these results.

**Conflicts.** The six direct negative edges connected by positive paths are `anipinchindi` against `anipisthundi`, `anipisthondi`, `anipistondi`, `anipisthundhi`, and `anipinchindhi` against `anipisthundi`, `anipisthondi`. All six were classified distinct. The approved bridge `anipinchindhi / anipisthundhi` was also classified distinct. The raw analysis retains its FN. For sensitivity, remove all edges touching any token in the affected positive component, including supporting positives and external negatives. This removes 8 positives and 48 negatives. On 43 positives and 446 negatives the hybrid gave 32/3/10/375, with candidate recall 43/43. No annotations changed. Quarantine is a sensitivity analysis, not correction of the labels.

## Discovery coverage and errors

Use positive connected components as a diagnostic index only. Count components with at least one recovered direct yes link and with every direct yes link recovered. These counts do not certify cluster purity or resolve contradictory edges.

| Method | Any / 23 | All / 23 |
|---|---:|---:|
| Phonetic | 17 | 12 |
| IndicXlit | 10 | 5 |
| Hybrid without context | 18 | 13 |
| Hybrid | 19 | 15 |

Quarantine leaves 22 positive components. The hybrid found some evidence for 18 and recovered all known links in 15. No complete reference partition exists for B-cubed evaluation.

**Every false merge.** `ani / anni` collapsed under consonant deduplication despite zero context overlap and distinct top forms అని / అన్ని. `valla / valle` (Jaccard .9231) and `chesina / chusina` (.5714) shared consonant skeletons despite different vowels and distinct top forms. Similar neighborhoods need not imply equivalence.

**Every missed positive.** No approved link was missed in retrieval.

- `avuthondi` with `avuthundi`, `avuthundhi`, `avutundi`, and `anipisthundi / anipistondi` had related Roman forms and different native endings. Context .45–.48 did not clear the skeleton rule.
- `cheyali / cheyyalee` and `nunchi / nundi` had high context similarity but edit .667. Both fell short of the context override.
- `penchuthundi / peruguthundi`, `avuthondi / nadusthondi`, `chesaaru / chesadu`, `icharu / ichesaru`, and `vachaka / vachina` produced distinct strings without sufficient corroboration. These may involve different roots or inflection. Verify in context before inferring label errors.
- The disputed bridge described above had zero overlap in context. `chesadu / chesaru` was the sole abstained positive due to decoder uncertainty.

### Synthetic scoring checks

Reuse the pilot's occurrence-weighted agreement, dominance and normalized entropy calculations on disjoint supplied families only. Exclude ambiguous groups and unverified one-spelling buckets. A measured conditional value never becomes a dataset grade here.

| Controlled counts | Agreement | Dominance | Entropy consistency |
|---|---:|---:|---:|
| Independently confirmed single spelling (10) | 100 | 100 | 100 |
| Balanced (2,2) | 33.33 | 50 | 0 |
| Dominant (99,1) | 98 | 99 | 91.92 |
| Missed split (50) and (50), unverified | null | null | null |

An ambiguous (10,10) family alongside a resolved (2,2) leaves only 4/24 occurrences covered. Overlapping input families are rejected. No mechanical singleton credit or dataset-wide consistency score was assigned to the review panel.

## Reproduction and scope

Run from the project root in PowerShell with the existing environment. The ignored local cache and unreviewed export are required for exact reproduction. Omit the context argument for a spelling-only ablation. The JSON goes to stdout.

```powershell
.\.venv\Scripts\python.exe -B -m experiments.m02_v2_hybrid --cache data/external/xlit-pilot/panel.json --contexts outputs/metric_02/transliteration_candidates_for_review.csv --reviews data/reviews/metric_02/transliteration_candidates_reviewed.csv
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q --tb=short tests/test_m02_v2_hybrid.py tests/test_m02_v2_pilot.py tests/test_metric_baselines.py::test_hybrid_review_states tests/test_metric_baselines.py::test_review_snapshot tests/test_engine.py::test_blocked_candidates_match_dense_reference
```

Input SHA-256 digests:

- Cached Phase 6B JSON · `91a61c57bf0eaabe18df7072ef1eb5569f6983806ac46cbe8621b11971890d73`
- Unreviewed context CSV · `dd9fda7fe74115cccbe5848224a3feb187c7a299bb4cf7f53ab8801c813ac92b`
- Frozen reviews · `685bc4b2d8fbecb7bd45f2559d009fee16b2b79a32e7227188383a4efeed0e59`

Windows, core Python 3.14.7, cached predictions. Final run loaded inputs in 6.03 ms, first discovery took 155.54 ms, median of five further passes 111.17 ms. Separate traced discovery peak 973.82 KiB of incremental Python allocations. This excludes imports, cache residency, native memory, evaluation joins, neural initialization and decoding. It is not process RSS. All five repeats agreed. **21 targeted tests passed** in 7.10 s, including nine new cases. No workbook inference, training, installations or baseline changes.

Before considering replacement, preregister a precision floor and coverage target, validate language evidence independently and run a genuinely unseen, domain-diverse evaluation including non-candidates. The observed gains are panel-specific. Do not tune against this panel or use its decisions as inference inputs.
