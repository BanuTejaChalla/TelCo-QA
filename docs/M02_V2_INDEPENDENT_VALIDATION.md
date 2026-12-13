# Phase 6D · Independent M02 V2 validation

**2026-12-13 · Keep V1 in production.** The frozen hybrid retrieved many spelling variants but proposed only 114 of 216 human-aligned links. After family checks and an experimental language gate, 18 remained. Independent support for an automatic dataset score is insufficient. No V1, MQS, engine, dashboard or review changes.

## Scope and independence

The [runner](../experiments/m02_v2_independent_validation.py) pinned SHA-256 digests of the [6C classifier](../experiments/m02_v2_hybrid.py), [6B decoder](../experiments/m02_v2_pilot.py) and V1 feature implementation before testing. It tolerates LF/CRLF differences. Top 3, strict decoder gap >0.10, 32-type posting limit and all [6C rules](M02_V2_HYBRID_RESULTS.md) were fixed. The decoder gap is uncalibrated. No training, threshold search or reuse of review decisions. Family filters, language probes and error strata are separate diagnostics. No full workbook or corpus was evaluated.

- **CMTET-LID.** [Varma, Chaluvadi and Mamidi, RANLP 2021](https://aclanthology.org/2021.ranlp-1.85/) describe human token annotations in English–Telugu blogs and tweets. Used [the public repository](https://github.com/ksubbu199/cmtet-lid) test partitions. No explicit dataset license located. Keep excerpts private, clarify permission before redistribution or broader use. Take the first 256 ASCII alphabetic te/en occurrences per domain, retaining case, order and repeats (219 blog and 226 Twitter case-folded types). Exclude named entities, universal tags and nonmatching tokens. These labels test language only. Ordered prefixes can overrepresent particular authors or topics.
- **[Dakshina v1.0](https://github.com/google-research-datasets/dakshina)** by Roark et al., Google Research, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Wikipedia-derived native words with human romanizations. Used bounded Telugu test and Kannada dev lexicon excerpts. Discard truncated rows and last boundary group, NFC-normalize, case-fold Roman strings, retain ASCII letters length 1–32, deduplicate and ignore attestation counts. Exclude forms associated with multiple native strings within the slice. Across 1,237 Telugu groups, order native strings then variants within group by SHA-256 and take 256 distinct forms after exclusions. A final group may be truncated. This enriches positives and omits difficult ambiguous cases. No sentence context or natural occurrence frequencies.
- Exclude 277 prior pilot types (union of panel, smoke and UD cache keys) for spelling evaluation. Also report a CMTET subset outside those keys. “Unseen” is relative to these keys. Independent public sources do not guarantee absence from uninspected benchmark text or model training. Neither source supplies joint contextual equivalence, dialect and language labels. Sentiment cannot establish any of these.

## Token language results

Real IndicLID V5 fastText FTR on single Roman tokens and FTN on native controls. Keep V5 acceptance at 0.60. Unknown becomes uncertain. Other pools accepted labels outside English and Telugu. A separate veto retains a token prediction only if it agrees with the prediction on the token and up to one neighboring token on either side within the sentence (alphabetic ASCII neighbors only). No neighbor labels enter prediction. Precision, recall and F1 below are percentages against published human tags. Recall includes abstentions and wrong-language calls. Coverage includes Other. The last column counts predictions actually usable as a te/en decision.

| Panel | Telugu / English support | Telugu P/R/F1 | English P/R/F1 | Uncertain | Coverage | te or en |
|---|---:|---:|---:|---:|---:|---:|
| Blog |154 / 102|96.8 / 39.0 / 55.6|80.0 / 11.8 / 20.5|20|92.2%|77/256|
| Blog + veto |154 / 102|98.1 / 33.8 / 50.2|75.0 / 8.8 / 15.8|112|56.3%|65/256|
| Blog unseen, token |135 / 95|96.4 / 39.3 / 55.8|83.3 / 10.5 / 18.7|19|91.7%|67/230|
| Twitter |141 / 115|92.1 / 41.1 / 56.9|96.0 / 20.9 / 34.3|18|93.0%|88/256|
| Twitter + veto |141 / 115|98.0 / 35.5 / 52.1|100 / 15.7 / 27.1|106|58.6%|69/256|
| Twitter unseen, token |119 / 107|92.3 / 40.3 / 56.1|95.8 / 21.5 / 35.1|17|92.5%|76/226|

Of 512 tokens, 309 went to Other. Seven English occurrences were called Telugu, falling to two under the veto while correct Telugu calls fell from 118 to 102. English wordfreq Zipf ≥3.5 (V1 lexical signal) flagged 87/102 and 103/115 English occurrences but also 27/154 and 20/141 Telugu occurrences respectively. A lexical flag can trigger uncertainty. Using it as proof of English would remove valid Telugu evidence. The veto also loses evidence at code switches.

In hash-ordered script controls, FTN called 31/32 Telugu native, one uncertain, and all 32 Kannada Other. This checks broad routing only. A different non-Telugu label also counts as Other. FTR on 256 human romanizations produced 127 Telugu, 102 Other, two English and 25 uncertain. No English negatives in this control. Native script and transliteration provenance do not establish lexical origin.

The prototype quarantines flagged ambiguous forms and routes co-occurring Latin and Telugu script to a mixed-script bucket. Same-script mixed morphology can evade this rule. No independent gold for mixed language, lexical ambiguity, dialect or broad other-language discrimination. A separate audited occurrence-level gate is necessary before trusting type-level assignments.

## Spelling recovery and contamination

The 256 forms represent 111 native strings (23 singletons, 42 doubles, 38 triples, five groups of four and three of five). Reference links sum n(n−1)/2 within each group. A match means identical assigned native spelling. Homographs, alternative standard spellings and assignments outside the excerpt limit linguistic interpretation. The no-context path runs on Roman inputs only. Native references enter sampling and evaluation, never pair classification. Human romanizations matched the intended native form in reverse decoding at rank one for 174/256 and within three for 214/256. The pilot accepted 212 hypotheses and withheld 44 for small gaps.

Retrieval returned 3,094 candidate pairs, including 204/216 reference links (94.44%), zero overflowing postings. Hybrid abstained on 898/3,094, decision coverage 70.98%. Compute link precision over proposals, recall over **all** reference links, including unretrieved and withheld links. Controls use the same retrieval set.

| Stage or control | Correct / proposed | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Equal V1 phonetic key |77/77|100%|35.65%|52.56%|
| Equal accepted IndicXlit key |79/79|100%|36.57%|53.56%|
| Frozen 6C hybrid |114/114|100%|52.78%|69.09%|
| Hybrid + structural checks, Telugu panel assumed eligible |48/48|100%|22.22%|36.36%|
| Hybrid + structural checks + FTR stress test |18/18|100%|8.33%|15.38%|

Zero observed cross-reference links gives little assurance on hard negatives or contextual equivalents. All 36 pairs differing only in repeated vowel runs were linked. Of 180 remaining links, 78 were found, 12 missed retrieval, 45 had weak beam overlap, 15 uncertain decoding, four short inputs and 26 explicit distinct decisions. This post hoc stratum describes spelling, without assigning dialect.

Unrestricted positive closure would yield 129 links, including 15 unsupported by direct positives, with zero observed cross-reference errors. In the synthetic A–B–C test, one erroneous bridge turns one direct error into two closure errors. The independent family pass requires every member to have Telugu evidence, every pair a direct positive, no cannot-link and a shared nonempty accepted canonical representation. A missing, abstained or negative edge blocks a clique. Reject the entire component on conflict. A complete but consistently wrong clique can still pass. Predicted FTR evidence was used only for the stress test. Of 69 components, first-failure counts were 42 language, four incomplete/conflicting and nine canonical. Fourteen families survived (30/256 types). No external cannot-links were supplied. This coverage cannot stand in for corpus occurrence coverage.

## Controlled score stress tests

Synthetic counts only. Reused [6C family diagnostics](../experiments/m02_v2_hybrid.py). For counts c, total n ≥ 2, k observed forms, p = c/n, use A = Σ c(c−1)/[n(n−1)], D = max p, E = 1 − H₂(p)/log₂ k (E = 1 for a verified single form). Weight eligible families by n and scale by 100. Eligibility excludes unresolved families and unsupported single spellings. Coverage divides eligible occurrences by all supplied occurrences.

| Scenario | A | D | E | Coverage |
|---|---:|---:|---:|---:|
| Verified single ×10 |100|100|100|100%|
| Same observation without verification |—|—|—|0%|
| 1:1 |0|50|0|100%|
| 2:2 |33.33|50|0|100%|
| 500:500 |49.95|50|0|100%|
| 99:1 |98|99|91.92|100%|
| 8:2 reference |64.44|80|27.81|100%|
| Missed link, 8 and 2 split |—|—|—|0%|
| 8:1 plus one unresolved |77.78|88.89|49.67|90%|
| Two verified uniform families ×5 wrongly merged |44.44|50|0|100%|
| 8:2 plus 10 misassigned English occurrences |38.95|50|14.13|100%|
| 2:2 plus 200 unresolved |33.33|50|0|1.96%|

A measures agreement between two distinct occurrences within a size-weighted eligible family. It distinguishes sample sizes that D and E collapse. Keep A as a **conditional diagnostic** with counts and coverage. Withhold a final dataset formula. Losing minority forms can inflate all three scores, even when coverage looks high. Perfect coverage can conceal false merges. No imputation for missing evidence or automatic credit for isolated spellings. Dataset score stays null throughout.

## Cost on this Windows CPU run

Single-thread Torch pilot, one cold process, initialization 24.935 s including import and checkpoint verification. Cumulative first-pass times on nested prefixes, each new type decoded once. Each cache pass hit every key. Process peak working set 571.48 MiB including initialization. Separate core process timings are medians of five calls per stage with preloaded predictions. Values after slash are peak additional Python allocations in KiB from a separate tracemalloc call. They exclude native allocations, input cache and interpreter.

| Types | Cold s | Cache ms | RSS MiB | Pairs | Retrieval ms / KiB | Classification ms / KiB | Guarded families ms / KiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
|32|3.044|0.038|309.56|74|0.91 / 82|2.44 / 5|0.09 / 10|
|64|7.089|0.052|310.02|200|2.54 / 166|9.75 / 15|0.11 / 18|
|128|20.271|0.081|310.25|871|3.94 / 399|40.51 / 61|0.23 / 33|
|256|40.553|0.223|310.31|3,094|9.25 / 1,053|154.30 / 240|0.51 / 54|

At 256 types, decoding alone averaged 6.31 new types/s. Initialization plus decoding took 65.49 s. Concurrent LID work may affect cold timings. These measurements exclude separate LID, file preparation, context creation, process startup and validation diagnostics. No end-to-end production latency estimate. Larger or denser vocabularies can change overflow and candidate growth.

## Blinded verification packet · unscored

Original constructed prompts for rubric development only. Copy this table alone to two independent Telugu–English speakers in randomized order. Hide predictions, rules, existing tags and each other's responses. Label bracketed occurrences separately as Roman Telugu, English, native Telugu, other (specify), mixed (segment), name, ambiguous or insufficient evidence. Record native rendering if supported, meaning, possible regional evidence and uncertainty. For paired prompts record same underlying word in context, distinct or unresolved. Preserve inflection distinctions. Do not infer speaker region from spelling.

| ID | Prompt A | Prompt B | Labels, rendering, meaning, relation and notes |
|---|---|---|---|
|01|[em] chestunnav today?|[yem] chestunnav today?| |
|02|[mana] plan ready.|Game lo [mana] refill chey.| |
|03|Nenu [meetingki] velta.|[meetingకి] vastava?| |
|04|[vachchadu] ani chepparu.|[occhindu] ani annaru.| |
|05|Coffee [kaavali] please.|Tea [kavali] please.| |
|06|[kal] phone karo.|[call] cheyyi later.| |
|07|[చాలు] for now.|[chaalu] for now.| |
|08|[ra] next week.|[raa] next week.| |
|09|[chestunna] now.|[chestunnaa] now?| |
|10|[post] chusava?|[postlu] chusava?| |

Keep first-pass labels, disagreements and adjudication separately. Obtain consented natural examples with speaker-reported regional information for dialect evaluation. This packet cannot supply representative accuracy. No decisions collected or attributed to reviewers.

## Proposed future acceptance gates

Preregister before a fresh holdout. These are risk tolerances for discussion, without empirical calibration or deployment approval.

1. Require permitted natural code-mixed sources across domains and regional strata with independent double annotation, adjudicated contextual families, mixed words, ambiguous types and hard English negatives. Split by speaker/document and connected word family. Sample outside retrieval to measure missed links. Blind the reviewers. Freeze all rules before scoring.
2. Require lower 95% cluster-resampled bounds per adequately supported stratum of at least 95% Telugu precision, 80% Telugu recall, 95% retrieval recall, 98% final link precision and 75% final link recall. Report abstention, contamination by family size and coverage of eligible occurrences. Insufficient support leaves a gate unresolved. Do not treat dependent pairs as independent samples.
3. Verify zero accepted known contradictions and no unsupported singleton credit. Require agreement with independently constructed score references under realistically missing evidence, and a preapproved coverage floor, score-error tolerance and CPU/memory budget on larger bounded natural samples. Prioritize auditing a sample over exhaustive review. Current recall fails even before uncertainty bounds. Context, regional robustness, scale and score bias remain open.

## Reproduction

Use existing [pilot](M02_V2_PILOT_RESULTS.md) environments, official archive and pilot JSON caches in data/external/xlit-pilot, plus V5 FTR and FTN under data/external/indiclid-v1. Only previously cached vocabulary keys are read from prior experiments. Inputs and new private caches stay in ignored data/external/m02-validation. No downloads in the runner. SAMPLES pins the four excerpt hashes. For authorized replication request only HTTP 206 byte ranges (inclusive), preserving raw bytes.

- Blog.txt and Twitter.txt use bytes 0–32767 of the [blog](https://raw.githubusercontent.com/ksubbu199/cmtet-lid/master/Blog%20Dataset/test_data.txt) and [Twitter](https://raw.githubusercontent.com/ksubbu199/cmtet-lid/master/Twitter%20Dataset/test_data.txt) test files.
- In the [v1.0 TAR](https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar) use bytes 1618040832–1618139135 for te.tsv and 613549568–613557759 for kn.tsv. These are partial member contents. Verify digests before use.

Run neural and lid once only on a fresh validation directory with the four excerpts. Both refuse to overwrite caches. For existing caches start with evaluate. Timings vary. Tests require neither downloads nor model inference.

```powershell
.\data\external\xlit-pilot\env\Scripts\python.exe -B -m experiments.m02_v2_independent_validation neural
.\data\external\indic-venv\Scripts\python.exe -B -m experiments.m02_v2_independent_validation lid
.\.venv\Scripts\python.exe -B -m experiments.m02_v2_independent_validation evaluate
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q --tb=short tests/test_m02_v2_independent_validation.py tests/test_m02_v2_hybrid.py tests/test_m02_v2_pilot.py
```

**Validation** · 33 targeted tests passed, zero failures or skips, no warnings reported. Replaying cached evaluation reproduced the hybrid link counts. No changes to Phase 6B/6C files or reviewed annotations.
