"""Experimental family review. No V1 decisions or vocabulary-specific rules."""
from collections import Counter, defaultdict
from hashlib import sha256
from math import comb
import json
from pathlib import Path

from wordfreq import zipf_frequency

from experiments import m02_v2_hybrid as hybrid
from experiments.m02_v2_family_scoring import recover
from experiments.m02_v2_independent_validation import positive_components
from experiments.m02_v2_language_identification import identify
from .m02_evidence import evidence, automatic_evidence
from .m02_protocol import AUTO, POLICY, POPULATION, limitations
from .metrics.metric_02_transliteration_score import TOKEN_RE

VERSION = "V2-6G"
LIMIT = 256


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def frequency(word):
    return zipf_frequency(word, "en")


def propose(data, opt, notify=None):
    auto = opt.m02_version == "auto"
    rows, counts, examples = [], Counter(), defaultdict(list)
    texts = data.frame[opt.text]
    if auto:
        texts = texts.head(opt.model_limit)
    for number, text in enumerate(texts, 1):
        if not isinstance(text, str):
            continue
        tokens = TOKEN_RE.findall(text)
        rows.append(tokens)
        for w in {token.lower() for token in tokens if token.isascii() and token.isalpha()}:
            if len(examples[w]) < 2:
                pos = text.lower().find(w)
                examples[w].append(dict(record_id=number, text=text[max(0, pos-70):pos+len(w)+70]))
        counts.update(w.lower() for w in tokens if w.isascii() and w.isalpha())

    words = [w for w in sorted(counts, key=lambda w: (-counts[w], w)) if 2 <= len(w) <= 32]
    if auto:
        preds, hints, native, inferred = automatic_evidence(words, opt.m02_batch_size, opt.indic_python, notify)
        notify("Finding families · types", len(words), len(words))
    else:
        words = words[:LIMIT]
        preds, hints, native, inferred = evidence(words, 0 if opt.review else opt.m02_limit, opt.indic_python)
    uses = defaultdict(Counter)
    for row in rows:
        for i, raw in enumerate(row):
            w = raw.lower()
            if w in preds:
                neighbors = [row[j] for j in (i-1, i+1) if 0 <= j < len(row) and row[j].isascii()]
                label = identify(raw, neighbors, preds, native, frequency, hints.get(raw, hints.get(w)))
                uses[w][label] += 1

    labels = {w: next(iter(tags)) if len(tags) == 1 else "conflict" for w, tags in uses.items()}
    contexts = hybrid.build_contexts([[w.lower() for w in row] for row in rows])

    def context(a, b):
        if contexts.get(a) and contexts.get(b):
            return hybrid.context_similarity(a, b, contexts)
        return None

    decisions, overflow = hybrid.discover(words, preds, context)
    core, tentative = recover(decisions, preds, labels)
    relationships = []
    for pair, (value, reason) in decisions.items():
        if value is False:
            continue
        a, b = pair
        state = ("proposed" if pair in core else "tentative" if pair in tentative
                 else "withheld" if value else "abstained")
        relationships.append(dict(a=a, b=b, state=state, evidence=reason,
                                  context_similarity=context(a, b)))
    members = {}
    for w in words:
        pred = preds.get(w, {})
        members[w] = dict(count=counts[w], examples=examples[w], language=labels.get(w, "missing"),
                          language_counts=dict(uses[w]), english_zipf=frequency(w),
                          phonetic=hybrid.phonetic_key(w), prediction=pred,
                          native_matches=[v for v in hybrid.beam(pred) if v in native])
    families = []
    adjacent_ids = defaultdict(set)
    for i, link in enumerate(relationships):
        if link["state"] != "proposed":
            adjacent_ids[link["a"]].add(i)
            adjacent_ids[link["b"]].add(i)
    for group, _ in positive_components({p: (True, "") for p in core}):
        variants = sorted(group)
        total = sum(counts[w] for w in group)
        anchor = next(preds[w]["hypothesis"] for w in variants if preds[w]["hypothesis"])
        weak = any(not preds[w]["hypothesis"] for w in group)
        adjacent = len(set().union(*(adjacent_ids[w] for w in group)))
        # n times distinct-occurrence disagreement, plus review urgency for uncertainty.
        impact = (total**2 - sum(counts[w]**2 for w in group)) / (total-1)
        families.append(dict(id=digest(variants), members=variants, canonical=anchor,
                             occurrences=total, confidence="beam-supported" if weak else "matching anchors",
                             unresolved=adjacent, impact=impact,
                             priority=total + impact + (total if weak or adjacent else 0)))
    families.sort(key=lambda f: (-f["priority"], f["id"]))
    packet = dict(version=AUTO if auto else VERSION, dataset=data.digest, sheet=data.sheet, text=opt.text,
                  counts=dict(counts), members=members, families=families, relationships=relationships,
                  overflow=overflow, candidates=len(decisions), predicted=len(preds))
    return packet, inferred


def automatic(data, opt, folder, result, notify):
    from .engine import save_json

    if opt.review:
        raise ValueError("Choose V1 for a pair CSV or V2 for a family JSON. Automatic M02 uses no review.")
    packet, inferred = propose(data, opt, notify)
    states = Counter(r["state"] for r in packet["relationships"])
    disputed = {w for r in packet["relationships"] if r["state"] in ("tentative", "withheld")
                for w in (r["a"], r["b"])}
    accepted = {}
    for family in packet["families"]:
        group = family["members"]
        reasons = []
        if family["occurrences"] < POLICY["min_family_occurrences"]:
            reasons.append("low support")
        if family["confidence"] != "matching anchors":
            reasons.append("weak anchor")
        if disputed.intersection(group):
            reasons.append("unresolved positive link")
        family["exclusions"] = reasons
        if not reasons:
            accepted[family["id"]] = {w: packet["counts"][w] for w in group}
    diagnostic = hybrid.family_diagnostic(accepted)["conditional"]
    n = diagnostic["eligible_occurrences"]
    total = sum(packet["counts"].values())
    sample = min(len(data.frame), opt.model_limit)
    usable = sum(bool(hybrid.beam(item["prediction"])) for item in packet["members"].values())
    c = result.coverage
    c.update(sample_rows=sample, sampling="first rows in source order", evaluated_rows=sample,
             roman_types=len(packet["counts"]), selected_types=len(packet["members"]),
             predicted_types=usable, inferred_types=inferred,
             cached_types=packet["predicted"]-inferred, roman_occurrences=total,
             unselected_types=len(packet["counts"])-len(packet["members"]),
             language_types=dict(Counter(item["language"] for item in packet["members"].values())),
             eligible_occurrences=n, occurrence_coverage=n/total if total else None,
             overflow=packet["overflow"], candidate_pairs=packet["candidates"],
             unresolved_relationships=sum(states.values())-states["proposed"],
             proposed_families=len(packet["families"]), supported_families=len(accepted))
    reasons = limitations(c)
    result.details.update(evidence_protocol=POLICY.copy(), family_counts=[list(x.values()) for x in accepted.values()],
                          relationship_counts=dict(states), limitations=reasons, dataset_score=None)
    result.measure("conditional_agreement", (diagnostic["scores"] or {}).get("agreement"),
                   "percent", n, POPULATION)
    result.warnings.append("Automatic agreement covers supported families only. Exploratory, not a validated dataset score.")
    if sample < len(data.frame):
        result.warnings.append(f"Sample only: first {sample} rows.")
    result.warnings.extend(reasons)
    save_json(folder / "families.json", packet)


def new_review(packet):
    return dict(review_id=digest(packet), decisions={
        f["id"]: dict(action="pending", members=f["members"][:]) for f in packet["families"]})


def summarize(packet, review):
    if not isinstance(review, dict) or review.get("review_id") != digest(packet):
        raise ValueError("Family review fingerprint mismatch. Check dataset, sheet, text column and evidence.")
    decisions = review.get("decisions")
    if not isinstance(decisions, dict) or set(decisions) != {f["id"] for f in packet["families"]}:
        raise ValueError("Review must include exactly the proposed families")
    actions = Counter()
    accepted = {}
    for f in packet["families"]:
        item = decisions[f["id"]]
        if not isinstance(item, dict) or item.get("action") not in ("pending", "confirm", "reject", "defer"):
            raise ValueError("Invalid family decision")
        selected = item.get("members")
        if (not isinstance(selected, list) or any(w not in f["members"] for w in selected)
                or len(selected) != len(set(selected))):
            raise ValueError("Invalid or duplicate family members")
        actions[item["action"]] += 1
        if item["action"] == "confirm":
            if len(selected) < 2:
                raise ValueError("Confirm at least two distinct spellings or defer the family")
            accepted[f["id"]] = {w: packet["counts"][w] for w in selected}
    total = sum(packet["counts"].values())
    removed = sum(len(f["members"]) - len(decisions[f["id"]]["members"])
                  for f in packet["families"] if decisions[f["id"]]["action"] == "confirm")
    diagnostic = hybrid.family_diagnostic(accepted)["conditional"]
    n = diagnostic["eligible_occurrences"]
    return dict(agreement=(diagnostic["scores"] or {}).get("agreement"), dataset_score=None,
                roman_occurrences=total, eligible_occurrences=n, outside_confirmed=total-n,
                occurrence_coverage=n/total if total else None, proposed_families=len(decisions),
                confirmed=actions["confirm"], rejected=actions["reject"], deferred=actions["defer"],
                pending=actions["pending"], reviewed=actions["confirm"]+actions["reject"],
                removed_members=removed,
                family_actions=len(decisions)-actions["pending"],
                proposed_pairs=sum(comb(len(f["members"]), 2) for f in packet["families"]),
                unresolved_relationships=sum(r["state"] != "proposed" for r in packet["relationships"]),
                unresolved_family_pairs=sum(comb(len(f["members"]), 2)
                    for f in packet["families"] if decisions[f["id"]]["action"] in ("pending", "defer")))


def evaluate(data, opt, folder, result):
    from .engine import save_json

    packet, inferred = propose(data, opt)
    review = json.loads(Path(opt.review).read_text(encoding="utf-8-sig")) if opt.review else new_review(packet)
    summary = summarize(packet, review)
    save_json(folder / "families.json", packet)
    save_json(folder / "family_review.json", review)
    result.details.update(review_id=digest(packet), review_sha256=digest(review), summary=summary,
                          evidence_protocol="V2 confirmed family agreement, outside MQS")
    result.coverage.update({k: v for k, v in summary.items() if k not in ("agreement", "dataset_score")})
    result.coverage.update(roman_types=len(packet["counts"]), selected_types=len(packet["members"]),
                           predicted_types=packet["predicted"], inferred_types=inferred,
                           overflow=packet["overflow"], candidate_pairs=packet["candidates"])
    result.measure("conditional_agreement", summary["agreement"], "percent",
                   summary["eligible_occurrences"], "confirmed multi-spelling family occurrences only")
    result.status = "pending_review" if summary["pending"] or summary["deferred"] else "evaluated"
    result.warnings.append("Experimental V2. Conditional agreement only. Dataset score and MQS contribution withheld.")
    if packet["predicted"] < len(packet["counts"]):
        result.warnings.append("Partial vocabulary evidence. Missing or out-of-scope spellings receive no credit.")
    if packet["overflow"]:
        result.warnings.append("Oversized candidate buckets were skipped. Family coverage may be incomplete.")
    if not packet["families"]:
        result.warnings.append("No supported families proposed. Agreement is unavailable.")
