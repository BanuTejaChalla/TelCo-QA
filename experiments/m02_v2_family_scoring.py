"""Phase 6F development diagnostics. Cached evidence only, no corpus score."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from time import perf_counter

from wordfreq import zipf_frequency

from experiments import m02_v2_hybrid as hybrid
from experiments import m02_v2_independent_validation as prior
from experiments import m02_v2_language_identification as lid


def positives(decisions):
    return {pair for pair, (value, _) in decisions.items() if value is True}


def links(groups):
    return {p for group in groups for p in combinations(sorted(group), 2)}


def strict(decisions, predictions, labels):
    groups, _ = prior.safe_families(decisions, predictions, labels)
    return links(groups)


def audit(decisions, predictions, labels):
    """Overlapping component failures on direct proposals. No inferred closure."""
    flags = {}
    for group, graph in prior.positive_components(decisions):
        failed = set()
        if any(labels.get(w) != "te" for w in group):
            failed.add("language")
        if any(len(graph[w]) != len(group)-1 for w in group):
            failed.add("incomplete")
        if any(not predictions[w]["hypothesis"] for w in group):
            failed.add("gap")
        tops = [hybrid.beam(predictions[w])[:1] for w in group]
        if not all(tops) or len(set(tops)) != 1:
            failed.add("different_top")
        for a in group:
            for b in graph[a]:
                if a < b:
                    flags[a, b] = failed
    return flags


def recover(decisions, predictions, labels, cannot_link=(), *, allow_beam=True):
    """Build disjoint complete-link cores, then suggest uncertain attachments separately."""
    blocked = {hybrid.ordered(a, b) for a, b in cannot_link}
    edges = positives(decisions) - blocked
    neighbors = defaultdict(set)
    for a, b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
    keys = {w: predictions.get(w, {}).get("hypothesis") for w in neighbors}
    beams = {w: hybrid.beam(predictions.get(w, {})) for w in neighbors}

    def rank(pair):
        a, b = pair
        return (not (keys[a] and keys[a] == keys[b]), pair)

    # Accepted keys must agree. A small-gap member needs the anchor in its beam.
    owner = {w: frozenset([w]) for w in neighbors if labels.get(w) == "te"}
    for a, b in sorted(edges, key=rank):
        if a not in owner or b not in owner or owner[a] == owner[b]:
            continue
        union = owner[a] | owner[b]
        anchors = {keys[w] for w in union if keys[w]}
        if len(anchors) != 1:
            continue
        anchor, = anchors
        if all((keys[w] == anchor or (allow_beam and anchor in beams[w]))
               and union - {w} <= neighbors[w] for w in union):
            for w in union:
                owner[w] = union

    cores = set(owner.values())
    confirmed = links(group for group in cores if len(group) > 1)
    # A suggestion never expands a core, supplies another anchor or earns credit.
    tentative = set()
    for w in sorted(neighbors):
        if labels.get(w) != "uncertain" or not keys[w] or zipf_frequency(w, "en") >= 2:
            continue
        options = {owner[v] for v in neighbors[w] if v in owner and keys[v] == keys[w]
                   and owner[v] <= neighbors[w]}
        if len(options) == 1:
            group, = options
            tentative.update(hybrid.ordered(w, v) for v in group)
    return confirmed, tentative


def reference_pairs(targets):
    groups = defaultdict(list)
    for w, native in targets.items():
        groups[native].append(w)
    return {key: links([group]) for key, group in groups.items() if len(group) > 1}


def metrics(proposals, decisions, targets):
    families = reference_pairs(targets)
    gold = set().union(*families.values())
    hits = len(proposals & gold)
    raw = positives(decisions)
    if not proposals <= raw:
        raise ValueError("Indirect link")
    abstained = {pair for pair, (v, _) in decisions.items() if v is None}
    return dict(tp=hits, fp=len(proposals)-hits, precision=prior.ratio(hits, len(proposals)),
                recall=prior.ratio(hits, len(gold)), f1=prior.ratio(2*hits, len(proposals)+len(gold)),
                any_family=sum(bool(group & proposals) for group in families.values()),
                full_family=sum(group <= proposals for group in families.values()),
                withheld=len(raw - proposals), abstained=len(abstained) + len(raw - proposals),
                positive_abstained=len(gold & (abstained | (raw - proposals))))


def component_study(decisions, preds, labels, targets):
    flags = audit(decisions, preds, labels)
    base = {p for p, reasons in flags.items() if not reasons}
    if base != strict(decisions, preds, labels):
        raise ValueError("Strict replay mismatch")
    gold = set().union(*reference_pairs(targets).values())
    losses = Counter()
    for p in gold:
        value, reason = decisions.get(p, (None, "retrieval"))
        if value is True:
            reason = next((r for r in ("incomplete", "gap", "different_top", "language")
                           if r in flags[p]), "kept")
        losses[reason] += 1
    ablations = {}
    for omit in ("incomplete", "gap", "different_top", "language"):
        available = {p for p, reasons in flags.items() if not reasons - {omit}}
        ablations[omit] = metrics(available, decisions, targets)
    return dict(losses=losses, ablations=ablations,
                overlap=Counter("+".join(sorted(flags[p])) or "kept" for p in flags if p in gold))


def scoring():
    """Controlled counts only. Unresolved counts stay in the coverage denominator."""
    cases = prior.robustness()
    for name, counts, unresolved in (
        ("both", [{"a": 9, "b": 1}, {"c": 5, "d": 5}], ()),
        ("lost_balanced", [{"a": 9, "b": 1}, {"c": 5, "d": 5}], (1,)),
        ("lost_dominant", [{"a": 9, "b": 1}, {"c": 5, "d": 5}], (0,)),
        ("split", [{"a": 9}, {"b": 1}], ()),
        ("merged", [{"a": 9, "b": 1, "c": 5, "d": 5}], ()),
    ):
        cases[name] = hybrid.family_diagnostic(dict(enumerate(counts)), ambiguous=unresolved)
    return cases


def inputs():
    splits, words, targets, predictions = lid.cached()
    extra = lid.load(lid.ROOT / "6e-xlit.json")
    if set(extra) != words - predictions.keys():
        raise ValueError("Missing or unexpected 6E predictions")
    predictions.update(extra)
    data = lid.load(lid.ROOT / "6e-lid.json")
    baseline = lid.load(lid.ROOT / "lid.json")["labels"]
    rows = [(w, (), None) for w in targets]
    native = set(data["native"])
    labels = dict(zip(targets, lid.predict_rows(rows, predictions, native, baseline)))
    return targets, predictions, baseline, labels, splits, data


def mixed_probe(splits, predictions, data, targets, reference_labels):
    out = {}
    for name, domains in splits.items():
        rows = [row for domain in domains.values() for row in domain]
        panel = {lid.normalize(w): predictions[lid.normalize(w)] for w, _, _ in rows}
        guesses = lid.predict_rows(rows, panel, set(data["native"]), data["baseline"])
        uses, english = defaultdict(set), set()
        for (w, _, gold), guess in zip(rows, guesses):
            uses[lid.normalize(w)].add(guess)
            if gold == "en":
                english.add(lid.normalize(w))
        labels = {w: next(iter(v)) if len(v) == 1 else "conflict" for w, v in uses.items()}
        decisions, _ = hybrid.discover(panel, panel)
        core, tentative = recover(decisions, panel, labels)
        out[name] = {}
        for method, proposed in (("raw", positives(decisions)), ("strict", strict(decisions, panel, labels)),
                                 ("core", core), ("tentative", tentative)):
            out[name][method] = (len(proposed), sum(bool(set(p) & english) for p in proposed))
        if name == "evaluation":
            distractors = english - targets.keys()
            mixed = reference_labels | {w: labels[w] for w in distractors}
            graph, _ = hybrid.discover(mixed, predictions)
            firm, pending = recover(graph, predictions, mixed)
            out["stress"] = {"types": len(distractors)}
            for key, pairs in (("strict", strict(graph, predictions, mixed)),
                               ("core", firm), ("tentative", pending)):
                out["stress"][key] = (len(pairs), sum(bool(set(p) & distractors) for p in pairs))
    return out


def main():
    start = perf_counter()
    targets, preds, ftr, labels, splits, data = inputs()
    loaded = perf_counter()
    decisions, overflow = hybrid.discover(targets, preds)
    discovered = perf_counter()
    core, tentative = recover(decisions, preds, labels)
    recovered = perf_counter()
    report = component_study(decisions, preds, labels, targets)
    split_only, _ = recover(decisions, preds, labels, allow_beam=False)
    report["ablations"]["split_only"] = metrics(split_only, decisions, targets)
    methods = {"6C": positives(decisions), "6D": strict(decisions, preds, ftr),
               "6E": strict(decisions, preds, labels), "6F": core, "suggestions_included": core | tentative}
    report["comparison"] = {name: metrics(pairs, decisions, targets) for name, pairs in methods.items()}
    report["retained"] = len(core & methods["6E"])
    report["languages"] = Counter(labels.values())
    report["candidates"] = len(decisions)
    report["overflow"] = overflow
    report["mixed"] = mixed_probe(splits, preds, data, targets, labels)
    report["synthetic"] = scoring()
    report["seconds"] = dict(load_and_language=loaded-start, discovery=discovered-loaded,
                             recovery=recovered-discovered, total=perf_counter()-start)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
