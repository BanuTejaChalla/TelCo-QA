# Phase 6B · IndicXlit CPU pilot

**2026-12-13 · Standalone experiment.** CPU inference is feasible. Exact equality of decoded Telugu strings is **insufficient as a universal family identifier**. Of 51 approved links it recovered 19, missed 24 and abstained on 8. Even confident-looking decodes occur for English words. Keep V1 and its review gates. No production scoring change is justified by this pilot.

## What ran

- [Standalone script](../experiments/m02_v2_pilot.py) and [tests](../tests/test_m02_v2_pilot.py). Windows, Intel Core i5-13500H, one PyTorch compute thread, deterministic algorithms, CPU float32. Isolated CPython 3.12.16 under ignored `data/external/xlit-pilot/env`. Installed torch 2.8.0+cpu, NumPy 2.2.6 and psutil 7.0.0 there. The existing project and IndicLID environments were not modified.
- Only [AI4Bharat's official v1.0 Roman-to-Indic archive](https://github.com/AI4Bharat/IndicXlit/releases/expanded_assets/v1.0) was acquired as a model. It includes the multilingual checkpoint and dictionaries. ZIP SHA-256 `31dabc448c14dfac03015763d35cc4c895d8ee2b831fe23c64a5c5aea4f169ca`. Inner `transformer/indicxlit.pt` SHA-256 `2f03fe0dfb2edc40f3c11f9293c4feda4fa8ed5366fec2981391606f224a09f7`. No reverse model, optional 811 MB dictionary bundle, additional LID model or full workbook was used.
- A small native PyTorch adapter reads the pinned checkpoint with restricted weights loading and an explicit argparse Namespace allowlist. It uses the checkpoint's six pre-normalized encoder and decoder layers, four heads, 256-wide embeddings, sinusoidal positions, GELU and learned output projection. The source is a Telugu language tag (ID 52 per the [official language order](https://github.com/AI4Bharat/IndicXlit/blob/master/app/ai4bharat/transliteration/transformer/models/en2indic/lang_list.txt)), lowercase characters and EOS. See [upstream preprocessing](https://github.com/AI4Bharat/IndicXlit/blob/master/app/ai4bharat/transliteration/transformer/base_engine.py). This avoids installing Fairseq in the existing runtimes. The bounded beam implementation has **not** been compared bit-for-bit with the legacy wrapper. These results describe this adapter with real IndicXlit weights.
- Process up to 1,024 rows per input file, at most 300 unique inputs combined and 40 decoding steps per word. Only ASCII letters of length 1–32 after NFC, trim and case folding are decoded. Keep unsupported input, empty output, missing runner-up, invalid script and close alternatives as explicit abstentions. No corpus vocabulary, variant dictionary, reviewed decision or frequency enters the decoder. Cache normalized inputs in memory for one fixed provider configuration. No all-vocabulary pair enumeration.
- Pilot settings fixed before inspecting pair outcomes: beam 4, top 3 completed hypotheses, no dictionary rescoring. Each score is the sum of emitted natural-log softmax values divided by emitted length including EOS. Keep a candidate only when the top output is Telugu-block text and the gap over rank two exceeds 0.10. The gap is an **uncalibrated heuristic**. It is neither a probability nor evidence of lexical identity. Rank lists survive abstention. A separate token-language field gates the hypothetical Telugu family scores. No supplied language evidence means no Telugu assignment. This pilot does not solve automated token LID.

## Actual outputs and external token checks

The seven-token fixture below is keyed by externally attested lexical senses. Labels were checked against dictionary entries independently of model output. They are input conditions, not a blind annotated code-mixed test or proof of the language of arbitrary occurrences. Assign frequency 1 for each probe. No speaker review or automatic language classifier was used.

| Input | Evidence for probe label | Ranked hypotheses 1 / 2 / 3 | Gap decision |
|---|---|---|---|
| amma | te · [అమ్మ, mother](https://en.wiktionary.org/wiki/అమ్మ#Telugu) | అమ్మ / అమ్మా / ఆమ్మా | Abstain |
| illu | te · [ఇల్లు, house](https://en.wiktionary.org/wiki/ఇల్లు#Telugu) | ఇల్లు / ఇళ్ళు / ఇళ్లు | Candidate |
| mana | ambiguous · [మన](https://en.wiktionary.org/wiki/మన#Telugu) and [English mana](https://en.wiktionary.org/wiki/mana#English) | మానా / మన / మనా | Script candidate only |
| anna | ambiguous · [అన్న](https://en.wiktionary.org/wiki/అన్న#Telugu) and [English coin sense](https://en.wiktionary.org/wiki/anna#English) | అన్న / అన్నా / ఆన్నా | Abstain |
| house | en · [dwelling](https://simple.wiktionary.org/wiki/house) | హౌస్ / హౌజ్ / హౌసు | Script candidate only |
| water | en · [liquid](https://simple.wiktionary.org/wiki/water) | వాటర్ / వాటెర్ / వేటర్ | Script candidate only |
| book | en · [reading material](https://simple.wiktionary.org/wiki/book) | బుక్ / బూక్ / భూక్ | Script candidate only |

All three English probes cleared the script gap. None entered Telugu scoring. The two ambiguous probes were withheld regardless of the beam. For `amma`, scores −0.11349 and −0.15104 had a gap of only 0.03755 despite a matching first choice. The seven probes had zero eligible repeat occurrences, so all aggregate scores were null. Token language precision/recall cannot be inferred from this experiment.

**Independent Telugu reference check.** Used the first 300 physical lines of the published [UD Telugu-MTG test file](https://github.com/UniversalDependencies/UD_Telugu-MTG/blob/master/te_mtg-ud-test.conllu#L1-L300), taking non-PROPN token rows whose supplied Translit field consists solely of lowercase ASCII letters. Group by that field and count token rows. Compare predictions to the supplied native FORM, separately from decoding. This produced 20 occurrences and 18 types. These are externally paired transliterations of native text. They do not represent natural typing variability. Pretraining overlap is unknown.

- Exact native form top 1 on 15/18 types, top 3 on 16/18. The gap retained 14/18, with 13/14 exact first choices. These tiny sample fractions have substantial uncertainty.
- `ceppi` cleared the gap with సెప్పి, although the reference చెప్పి appeared third. `teccina` and `iccina` lacked the reference among the three alternatives. `ninna` was correct first but withheld.
- Two types recurred. Only `pedda` → పెద్ద (two occurrences) qualified. Agreement, dominance and entropy consistency were each **100% on 2/20 occurrences**. Both occurrences use the same spelling. A shared surface does not guarantee a shared sense. Evidence is inadequate for a dataset-level claim.

## Reviewed-pair experiment

The [frozen CSV](../data/reviews/metric_02/transliteration_candidates_reviewed.csv) retained SHA-256 `685bc4b2d8fbecb7bd45f2559d009fee16b2b79a32e7227188383a4efeed0e59`. Decode 256 distinct endpoints once. Of these, 220 passed the gap and 36 abstained. For each listed pair, predict a proposed link when both pass and their NFC top strings coincide. Predict a non-link for different accepted strings and abstain if either is withheld. This tests **canonical collisions conditional on presenting these strings to the model**. The CSV does not establish endpoint languages or gold Telugu forms. It is not an end-to-end test of automatic Telugu detection.

| Reviewed decision | Proposed link | Non-link | Abstained |
|---|---:|---:|---:|
| Yes (51) | 19 | 24 | 8 |
| No (494) | 0 | 426 | 68 |

The sole unsure pair `anthe / ante` produced అంతే / అంటే. It was excluded from binary counts and denominators. The 545 definite pairs had 469 decisions (86.06%) and 76 abstentions (13.94%). Positive coverage was 43/51 and negative coverage 426/494.

| Decision policy | Precision | Recall | F1 |
|---|---:|---:|---:|
| Gap rule, all definite positives including abstained positives as misses | 100% | 37.25% | 54.29% |
| Gap rule, decided pairs only | 100% | 44.19% | 61.29% |
| Ungated top-1 equality diagnostic (20 TP, 0 FP, 31 FN, 494 TN) | 100% | 39.22% | 56.34% |

The apparent perfect precision rests on **19 predicted links** under the gap policy. It does not establish perfect precision on unseen pairs. The fixed phonetic control in the [feasibility study](M02_V2_DESIGN.md) reached 73.17% F1 on this V1-selected panel. The panel favors V1 retrieval, shares endpoints and omits unseen positives. It cannot measure corpus-wide recall. No threshold search was performed.

### Six contradictions

All six explicit negative pairs below have positive paths in a single connected component. Each shortest path shown crosses the same accepted bridge `anipinchindhi ↔ anipisthundhi`. The two endpoints of each row are marked **no**. Adjacent steps are **yes**.

| Negative endpoints | Intermediate forms on a positive path |
|---|---|
| anipisthundi → anipinchindi | anipisthundhi → anipinchindhi |
| anipinchindi → anipisthondi | anipinchindhi → anipisthundhi |
| anipinchindi → anipistondi | anipinchindhi → anipisthundhi |
| anipinchindi → anipisthundhi | anipinchindhi |
| anipinchindhi → anipisthundi | anipisthundhi |
| anipinchindhi → anipisthondi | anipisthundhi |

The model separates these six forms into three two-member buckets, అనిపించింది, అనిపిస్తుంది and అనిపిస్తోంది. It respects all six direct negatives but misses the approved bridge and several other positive links. Transitive closure would violate all six negatives. No hard partition can satisfy every label. Keep direct comparisons, never score this closure as a gold partition, and seek context-aware adjudication before using it for cluster validation. No review was edited.

## Score sensitivity on actual model buckets

For counts cᵢ of Roman forms within a proposed bucket, n = Σcᵢ ≥ 2, pᵢ = cᵢ/n, k = number of forms. Compute 100 Σcᵢ(cᵢ−1)/(n(n−1)), 100 max pᵢ and 100(1 − H₂(p)/log₂ k) respectively. Use entropy consistency 100 for k=1 and weight each bucket by n. No eligible buckets gives null. This is descriptive arithmetic on hypotheses. Independent lexical and context checks remain necessary.

Using cached panel outputs, take each distinct endpoint's source frequency once after checking duplicate counts agree. There are 27,521 occurrences attached to 256 endpoints. The following is a **counterfactual sensitivity diagnostic on unlabelled inputs**, not a Telugu score. It uses neither the yes/no decisions nor an assumption that English inputs are Telugu.

| Population | Buckets | Occurrences | Agreement | Dominance | Entropy consistency |
|---|---:|---:|---:|---:|---:|
| All gap-passing output buckets | 205 | 22,903 | 93.58 | 95.02 | 87.21 |
| Only buckets with multiple Roman spellings | 12 | 3,482 | 57.74 | 67.26 | 15.85 |

For example, `baagundi`, `baagundhi`, `bagundhi` and `bagundi` shared బాగుంది with respective frequencies 33, 18, 14 and 79. The 193 single-spelling buckets account for 19,421 occurrences. Their apparent perfect consistency could result from fragmentation or missing alternates. This large sensitivity to the denominator is the strongest reason to withhold a universal scalar.

## Measured resources and determinism

Separate processes, one run per condition. The combined panel included the seven lexical probes, one overlapping endpoint (`mana`), for 262 unique strings. All 262 returned three candidates. Timing uses `perf_counter` from after CLI argument parsing through diagnostics, before JSON serialization. Initialization includes importing torch, hashing the archive, loading on CPU and building the adapter. Cold throughput excludes initialization. RSS is a snapshot and peak is the Windows process peak working set.

| Condition | Unique | Init s | Cold pass s | Types/s | Warm lookup ms | Wall s | RSS / peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lexical probes | 7 | 16.49 | 1.04 | 6.75 | 0.024 | 19.00 | 308.6 / 572.5 |
| Probes and reviewed endpoints | 262 | 13.14 | 39.13 | 6.70 | 0.142 | 53.25 | 311.3 / 572.4 |
| UD excerpt | 18 | 9.41 | 2.35 | 7.66 | 0.016 | 12.48 | 311.7 / 573.9 |

Each cache trial first requested each unique type once (0% hits), then repeated the entire list (100% hits). Combined controlled hit rate 50%, e.g. 262 hits in 524 requests. This is not a production hit-rate estimate. Uncached re-decodes matched every rank and floating-point score on 7/7, 8/8 and 8/8 checked inputs respectively. All seven shared lexical outputs were identical across the first two processes. The bounded experiment did not repeat all 262 decodes, test other hardware or assess parallel throughput. The optional collision summary was reproduced separately from cached output after the timed runs.

## Synthetic tests and reproduction

**11 passed in 7.74 s** including nine pilot cases and two V1 checks. No neural model is needed for these tests. A synthetic (3,1) family gives 50 agreement, 75 dominance and 18.87 entropy consistency. Combining (4,1) and (5) gives 80, 90 and 63.90 respectively. These are arithmetic checks, separate from all measurements above.

From the repository root in PowerShell, use the existing isolated environment. Local pilot inputs, model and JSON are ignored. Review paths below are invocation arguments only. Supply a UTF-8 CSV with `token,frequency,language` and positive integer counts. Only explicit `te` evidence allows provisional grouping. Unknown or absent language labels, `ambiguous` and `en` remain outside the scored sample. Do not infer labels from the spelling itself. Use a fresh output path if saving stdout.

```powershell
$root = 'data/external/xlit-pilot'
$py = "$root/env/Scripts/python.exe"
$model = "$root/indicxlit-en-indic-v1.0.zip"
& $py -B experiments/m02_v2_pilot.py --model $model --tokens "$root/probe.csv" --cap 7
& $py -B experiments/m02_v2_pilot.py --model $model --tokens "$root/probe.csv" --pairs data/reviews/metric_02/transliteration_candidates_reviewed.csv --cap 263 --top-k 3 --margin 0.10
& $py -B experiments/m02_v2_pilot.py --model $model --tokens "$root/ud.csv" --cap 18
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q tests/test_m02_v2_pilot.py tests/test_metric_baselines.py::test_hybrid_review_states tests/test_metric_baselines.py::test_review_snapshot
```

To recreate elsewhere, create a fresh Python 3.12 environment, install the three pinned packages above from compatible CPU wheels and obtain only [the forward archive](https://github.com/AI4Bharat/IndicXlit/releases/download/v1.0/indicxlit-en-indic-v1.0.zip). Verify the digest before loading. The fixture table and UD selection procedure specify the local CSV inputs. Keep model and generated files outside version control.

**Decision:** the decoder is a useful proposal generator. Its margin cannot resolve language or lexical identity. Require independent contextual token identification, held-out dialect/domain validation, ambiguity handling and coverage gates before considering any production use. No V1, MQS, dashboard or historical output changes were made.
