"""Standalone, label-free M02 candidate discovery. Run with python -m experiments.m02_v2_hybrid.

Only evaluate_panel reads reviewed decisions. Links are proposals, never gold
clusters, language assignments or a corpus quality score.
"""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter
import tracemalloc

from experiments.m02_v2_pilot import consistency, contradictions, normalize, ratio
from src.metrics.metric_02_transliteration_score import (
    build_contexts, context_similarity, edit_similarity, is_roman_token, phonetic_key, tokenize,
)


def ordered(a, b):
    return tuple(sorted((a, b)))


def beam(prediction):
    return tuple(text for text, _ in prediction.get("alternatives", [])[:3]
                 if re.fullmatch(r"[\u0c00-\u0c7f]+", text))


def skeleton(word):
    return re.sub("[aeiou]", "", phonetic_key(word))


def index_keys(word, prediction):
    yield "phone", phonetic_key(word)
    consonants = skeleton(word)
    if len(consonants) >= 2:
        yield "skeleton", consonants
    for candidate in beam(prediction):
        yield "native", candidate
    # A string and all its one-character deletions cover inserts and substitutions.
    yield "delete", word
    for i in range(len(word)):
        yield "delete", word[:i] + word[i+1:]
    for i in range(len(word) - 2):
        yield "trigram", word[i:i+3]


def retrieve(words, predictions, limit=32):
    """Discard entire oversized postings, independent of vocabulary order."""
    if limit < 2:
        raise ValueError("Posting limit must be at least two")
    postings = defaultdict(list)
    overflow = set()
    for word in sorted(set(words)):
        if not 2 <= len(word) <= 32 or not is_roman_token(word):
            continue
        for key in set(index_keys(word, predictions.get(word, {}))):
            if key in overflow:
                continue
            if len(postings[key]) == limit:
                overflow.add(key)
                del postings[key]
            else:
                postings[key].append(word)
    pairs = {pair for bucket in postings.values() for pair in combinations(bucket, 2)}
    return pairs, len(overflow)


def classify(a, b, predictions, context=None, languages=None):
    """Fixed rules. An absent language map selects spelling-only mode.

    With independently validated type labels, require both types to be
    unambiguously Telugu. Mixed uses must remain unresolved at type level.
    """
    if languages is not None and any(languages.get(t) != "te" for t in (a, b)):
        return None, "language"
    if min(len(a), len(b)) < 3:
        return None, "short"
    left, right = (predictions.get(t, {}) for t in (a, b))
    x, y = beam(left), beam(right)
    edit = edit_similarity(a, b)
    if phonetic_key(a) == phonetic_key(b):
        return True, "phonetic"
    if left.get("hypothesis") and left["hypothesis"] == right.get("hypothesis") and edit >= .68:
        return True, "canonical"
    if not x or not y:
        return None, "no beam"
    linked = x[0] in y or y[0] in x
    if context is not None and edit >= .75:
        if linked and context >= .10:
            return True, "ranked + context"
        if context >= .50 and len(skeleton(a)) >= 2 and skeleton(a) == skeleton(b):
            return True, "skeleton + context"
    if linked or set(x).intersection(y):
        return None, "weak overlap"
    if not left.get("hypothesis") or not right.get("hypothesis"):
        return None, "uncertain decoder"
    return False, "distinct"


def discover(words, predictions, context_lookup=None, languages=None, limit=32):
    """Use normalized token keys. Missing context supplies no supporting vote."""
    pairs, overflow = retrieve(words, predictions, limit)
    decisions = {}
    for a, b in sorted(pairs):
        ctx = context_lookup(a, b) if context_lookup else None
        decisions[a, b] = classify(a, b, predictions, ctx, languages)
    return decisions, overflow


def from_texts(texts, predictions, languages=None, limit=32):
    """Optional entry point for any mapped text iterable, independent of review files."""
    sentences = [tokenize(text) for text in texts if isinstance(text, str)]
    words = Counter(normalize(w) for row in sentences for w in row if is_roman_token(w))
    contexts = build_contexts(sentences)

    def lookup(a, b):
        if contexts.get(a) and contexts.get(b):
            return context_similarity(a, b, contexts)
        return None

    decisions, overflow = discover(words, predictions, lookup, languages, limit)
    return dict(frequencies=words, decisions=decisions, overflow=overflow,
                language_mode="gated" if languages is not None else "spelling only")


def family_diagnostic(families, verified_single=(), ambiguous=()):
    """No transitive closure. Accept externally resolved disjoint candidate families only."""
    ambiguous = set(ambiguous)
    verified_single = set(verified_single)
    accepted = {}
    total = 0
    seen = set()
    for name, counts in families.items():
        if seen.intersection(counts) or any(type(n) is not int or n <= 0 for n in counts.values()):
            raise ValueError("Require disjoint families and positive integer counts")
        seen.update(counts)
        total += sum(counts.values())
        if name not in ambiguous and (len(counts) > 1 or name in verified_single):
            accepted[name] = counts
    measures = consistency(accepted)
    return dict(conditional=measures, occurrence_coverage=ratio(measures["eligible_occurrences"], total),
                multi_form_families=sum(len(v) > 1 for v in accepted.values()),
                dataset_score=None)


def components(rows):
    graph = defaultdict(set)
    for row in rows:
        a, b = row["token_a"], row["token_b"]
        graph[a].add(b)
        graph[b].add(a)
    groups = []
    seen = set()
    for start in sorted(graph):
        if start in seen:
            continue
        stack = [start]
        group = set()
        while stack:
            node = stack.pop()
            if node not in group:
                group.add(node)
                stack.extend(graph[node] - group)
        seen.update(group)
        groups.append(group)
    return sorted(groups, key=lambda g: (-len(g), min(g)))


def metrics(rows, decisions):
    counts = Counter({k: 0 for k in ("tp", "fp", "fn", "tn", "miss_yes", "miss_no",
                                      "abstain_yes", "abstain_no", "unsure")})
    errors = []
    for row in rows:
        pair = ordered(row["token_a"], row["token_b"])
        truth = row["decision"]
        if truth == "unsure":
            counts["unsure"] += 1
            continue
        if truth not in ("yes", "no"):
            raise ValueError("Unexpected review decision")
        pred, why = decisions.get(pair, (None, "not retrieved"))
        if pair not in decisions:
            counts["miss_" + truth] += 1
        elif pred is None:
            counts["abstain_" + truth] += 1
        else:
            counts[{(True, "yes"): "tp", (True, "no"): "fp",
                    (False, "yes"): "fn", (False, "no"): "tn"}[pred, truth]] += 1
        if (truth == "yes" and pred is not True) or (truth == "no" and pred is True):
            errors.append([*pair, truth, why])
    tp, fp, fn, tn = (counts[k] for k in ("tp", "fp", "fn", "tn"))
    retrieved_yes = tp + fn + counts["abstain_yes"]
    positives = retrieved_yes + counts["miss_yes"]
    total = len(rows) - counts["unsure"]
    decided = tp + fp + fn + tn
    # Link coverage only. A positive component need not be a coherent gold cluster.
    groups = components([r for r in rows if r["decision"] == "yes"])
    owners = {token: i for i, group in enumerate(groups) for token in group}
    positives_by_group = defaultdict(list)
    for row in rows:
        if row["decision"] == "yes":
            key = ordered(row["token_a"], row["token_b"])
            positives_by_group[owners[key[0]]].append(decisions.get(key, (None,))[0] is True)
    family_coverage = dict(groups=len(groups),
                           any_link=sum(any(v) for v in positives_by_group.values()),
                           all_links=sum(all(v) for v in positives_by_group.values()))
    return dict(counts=counts, retrieval_recall=ratio(retrieved_yes, positives),
                precision=ratio(tp, tp + fp), selective_recall=ratio(tp, tp + fn),
                recall_given_retrieval=ratio(tp, retrieved_yes), recall=ratio(tp, positives),
                f1=ratio(2 * tp, tp + fp + positives), coverage=ratio(decided, total),
                abstention=ratio(counts["abstain_yes"] + counts["abstain_no"], total),
                family_coverage=family_coverage, errors=errors)


def evaluate_panel(rows, predictions, hybrid, no_context):
    # All predictions fixed before reading decisions. Baselines are direct lookup
    # comparisons on listed pairs, not calls to V1's exhaustive retrieval path.
    methods = {"hybrid": hybrid, "no_context": no_context, "phone": {}, "xlit": {}}
    for row in rows:
        a, b = pair = ordered(row["token_a"], row["token_b"])
        methods["phone"][pair] = (phonetic_key(a) == phonetic_key(b), "phonetic control")
        x, y = (predictions.get(t, {}).get("hypothesis") for t in pair)
        methods["xlit"][pair] = (x == y if x and y else None, "canonical control")
    groups = components(rows)
    conflict_edges = {ordered(path[0], path[-1]) for path in contradictions(rows)}
    affected = {w for edge in conflict_edges for w in edge}
    # Exclude the entire positive component, keeping both sides of every dispute out.
    yes_groups = components([r for r in rows if r["decision"] == "yes"])
    quarantined = set().union(*(g for g in yes_groups if g & affected))
    subsets = {
        "raw": rows,
        "largest_component": [r for r in rows if r["token_a"] in groups[0]],
        "remaining_components": [r for r in rows if r["token_a"] not in groups[0]],
        "conflict_free": [r for r in rows if not {r["token_a"], r["token_b"]} & quarantined],
    }
    return dict(component_sizes=list(map(len, groups)), conflicts=sorted(conflict_edges),
                quarantined=sorted(quarantined),
                panels={name: {m: metrics(part, outputs) for m, outputs in methods.items()}
                        for name, part in subsets.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Phase 6B pilot JSON")
    parser.add_argument("--reviews", type=Path, required=True, help="Evaluation only")
    parser.add_argument("--contexts", type=Path, help="Optional unlabelled precomputed pair contexts")
    args = parser.parse_args()
    start = perf_counter()
    with args.cache.open(encoding="utf-8-sig") as f:
        cache = json.load(f)
    predictions = cache["predictions"]
    context = {}
    if args.contexts:
        with args.contexts.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("decision", "").strip():
                    parser.error("Context export must not contain review decisions")
                key = ordered(normalize(r["token_a"]), normalize(r["token_b"]))
                context[key] = float(r["context_jaccard"])

    def lookup(a, b):
        return context.get((a, b))

    def run():
        return discover(predictions, predictions, lookup)

    loaded = perf_counter()
    hybrid, overflow = run()
    first = perf_counter() - loaded
    timings = []
    for _ in range(5):
        tick = perf_counter()
        again = run()
        timings.append(perf_counter() - tick)
        if again != (hybrid, overflow):
            raise RuntimeError("Inconsistent results")
    tracemalloc.start()
    run()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    no_context, _ = discover(predictions, predictions)
    with args.reviews.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    report = evaluate_panel(rows, predictions, hybrid, no_context)
    report.update(unique_types=len(predictions), proposed=len(hybrid), overflow=overflow,
                  reasons=Counter(reason for _, reason in hybrid.values()),
                  context_available=len(context.keys() & hybrid.keys()),
                  load_ms=1000 * (loaded - start), first_ms=1000 * first,
                  median_ms=1000 * median(timings), peak_traced_kib=peak / 1024)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
