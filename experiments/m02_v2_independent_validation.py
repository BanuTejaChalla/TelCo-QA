"""Phase 6D: independent bounded validation only. Run as a module from repository root."""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re
from statistics import median
from time import perf_counter
import tracemalloc
import unicodedata

from experiments.m02_v2_pilot import IndicXlitCPU, Pilot, normalize, ratio

ROOT = Path(__file__).resolve().parents[1]
FROZEN = {
    "experiments/m02_v2_hybrid.py": "0c24169a3b0a0fde6d8e0d09d3f41dbe63488673a137e5c8624201a5af66de2e",
    "experiments/m02_v2_pilot.py": "494a20b057f5fc130670bc971b0b951cd438acbef1d406f9bda46f1a293ecdc8",
    "src/metrics/metric_02_transliteration_score.py": "c578e55ad20ee0672a7ee95f66a2ec2fbfe7b9a8b0fa19d87b0888468f701725",
}
K, MARGIN, POSTING_LIMIT = 3, 0.10, 32
SIZES = (32, 64, 128, 256)
SAMPLES = {
    "Blog.txt": "5240985b8ae3a69daf2bb43d080d89ed71674895b3856be43aa7a97756284216",
    "Twitter.txt": "8b70d435c939df91893cb8d3b12fa6df9c1e3d22c07d4bf6b22176dc9976a19a",
    "te.tsv": "07934b6a5db7a88e7137fbf128614c8ee51934d8247a05d18dff7bdaecaafea8",
    "kn.tsv": "4aa10e21ecbde65fb29ac8c1347b17ffdb195cd3cdd5f3cdb315cca73a7c186d",
}


def verify_freeze():
    for name, expected in FROZEN.items():
        data = (ROOT / name).read_bytes()
        if expected not in {hashlib.sha256(raw).hexdigest() for raw in
                            (data, data.replace(b"\r\n", b"\n"), data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))}:
            raise ValueError(f"Frozen source mismatch: {name}")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def lexicon(path):
    """Ignore incomplete final line and boundary group of the range excerpt."""
    lines = path.read_bytes().split(b"\n")[:-1]
    if not lines:
        raise ValueError("No complete lexicon rows")
    groups = defaultdict(set)
    for line in lines:
        native, roman, _ = line.decode().split("\t")
        native = unicodedata.normalize("NFC", native)
        roman = normalize(roman)
        if re.fullmatch("[a-z]{1,32}", roman):
            groups[native].add(roman)
    groups.pop(native, None)
    return groups


def select_words(groups, excluded, cap=256):
    """Hash-ordered native groups. Never use model scores to choose the panel."""
    targets = defaultdict(set)
    for native, forms in groups.items():
        for form in forms:
            targets[form].add(native)
    selection = {}
    for native in sorted(groups, key=digest):
        for form in sorted(groups[native], key=digest):
            if form not in excluded and len(targets[form]) == 1:
                selection[form] = native
                if len(selection) == cap:
                    return selection
    raise ValueError("Too few unambiguous unseen types")


def cm_examples(path, cap=256):
    """Bounded, sentence-local windows. Neither neighbors nor labels enter token predictions."""
    rows = path.read_bytes().split(b"\n")[:-1]
    sentences = [[]]
    for raw in rows:
        fields = raw.decode().split()
        if not fields:
            sentences.append([])
        elif len(fields) == 2:
            sentences[-1].append(fields)
    examples = []
    for sentence in sentences:
        for i, (word, label) in enumerate(sentence):
            if label not in {"te", "en"} or not re.fullmatch("[A-Za-z]+", word):
                continue
            window = " ".join(w for w, _ in sentence[max(0, i-1):i+2] if w.isascii() and w.isalpha())
            examples.append((word, window, label))
            if len(examples) == cap:
                return examples
    return examples


def token_class(word, predict, ambiguous=False):
    if ambiguous:
        return "uncertain"
    if re.search("[A-Za-z]", word) and re.search("[\u0c00-\u0c7f]", word):
        return "mixed_script"
    if not re.fullmatch(r"[a-zA-Z]+(?: [a-zA-Z]+)*|[\u0900-\u0d7f]+", word):
        return "uncertain"
    native = bool(re.search(r"[^\x00-\x7f]", word))
    language = predict(word, native)
    return {"Unknown": "uncertain", "Telugu": "native" if native else "te",
            "English": "en"}.get(language, "other")


def label_report(gold, guesses):
    if len(gold) != len(guesses):
        raise ValueError("Mismatched labels")
    matrix = Counter(zip(gold, guesses))
    classes = {}
    for label in sorted(set(gold)):
        tp = matrix[label, label]
        found, actual = guesses.count(label), gold.count(label)
        classes[label] = dict(support=actual, tp=tp, predicted=found, precision=ratio(tp, found),
                              recall=tp / actual, f1=2 * tp / (actual + found))
    withheld = guesses.count("uncertain")
    return dict(count=len(gold), counts={f"{x}>{y}": n for (x, y), n in matrix.items()},
                abstentions=withheld, coverage=ratio(len(gold)-withheld, len(gold)), classes=classes)


def lid_trial(root, previous, targets):
    import fasttext
    from src.metrics.indiclid_v5 import predict_segment
    models = {}
    for name in ("ftr", "ftn"):
        path, = (ROOT / "data/external/indiclid-v1" / name).rglob("*.bin")
        models[name] = fasttext.load_model(str(path))

    def predict(text, native):
        key = "ftn" if native else "ftr"
        return predict_segment(models[key], text, key.upper())["predicted_language"]

    report = {}
    for domain in ("Blog", "Twitter"):
        examples = cm_examples(root / (domain + ".txt"))
        gold = [tag for _, _, tag in examples]
        tokens = [token_class(w, predict) for w, _, _ in examples]
        veto = [tag if token_class(window, predict) == tag else "uncertain"
                for tag, (_, window, _) in zip(tokens, examples)]
        unseen = [i for i, (w, _, _) in enumerate(examples) if normalize(w) not in previous]
        report[domain] = dict(token=label_report(gold, tokens), context=label_report(gold, veto),
                              unseen=label_report([gold[i] for i in unseen], [tokens[i] for i in unseen]))
    native = sorted(set(targets.values()), key=digest)[:32]
    other = sorted(lexicon(root / "kn.tsv"), key=digest)[:32]
    report["native_control"] = label_report(["native"]*len(native) + ["other"]*len(other),
                                            [token_class(w, predict) for w in native + other])
    labels = {w: token_class(w, predict) for w in targets}
    report["roman_control"] = label_report(["te"]*len(labels), list(labels.values()))
    return dict(report=report, labels=labels)


def neural_trial(words, archive):
    import psutil
    process = psutil.Process()
    start = perf_counter()
    model = IndicXlitCPU(archive)
    init = perf_counter() - start
    pilot = Pilot(model, k=K, margin=MARGIN, cap=max(SIZES))
    timing = {}
    elapsed = 0
    offset = 0
    for n in SIZES:
        start = perf_counter()
        for word in words[offset:n]:
            pilot.predict(word)
        elapsed += perf_counter() - start
        offset = n
        start = perf_counter()
        for word in words[:n]:
            pilot.predict(word)
        warm = perf_counter() - start
        mem = process.memory_info()
        timing[n] = dict(cold_s=elapsed, cached_ms=warm*1000, rss_mib=mem.rss/2**20,
                         peak_mib=getattr(mem, "peak_wset", 0)/2**20 or None)
    return dict(init_s=init, timing=timing, predictions=pilot.cache)


def positive_components(decisions):
    graph = defaultdict(set)
    for (a, b), (linked, _) in decisions.items():
        if linked is True:
            graph[a].add(b)
            graph[b].add(a)
    seen = set()
    for start in sorted(graph):
        if start in seen:
            continue
        group, stack = set(), [start]
        while stack:
            w = stack.pop()
            if w not in group:
                group.add(w)
                stack.extend(graph[w] - group)
        seen.update(group)
        yield group, graph


def closure_report(decisions, targets):
    """Diagnose implied errors without expanding all pairs in a component."""
    links = errors = contaminated = 0
    for group, _ in positive_components(decisions):
        labels = Counter(targets[w] for w in group)
        size = math.comb(len(group), 2)
        links += size
        errors += size - sum(math.comb(n, 2) for n in labels.values())
        contaminated += len(labels) > 1
    return dict(links=links, errors=errors, contaminated=contaminated)


def safe_families(decisions, predictions, languages, cannot_link=()):
    """Quarantine whole positive components unless every edge and member agrees."""
    blocked = {tuple(sorted(p)) for p in cannot_link}
    accepted, rejected = [], Counter()
    for group, graph in positive_components(decisions):
        keys = {predictions.get(w, {}).get("hypothesis") for w in group}
        if any(languages.get(w) != "te" for w in group):
            rejected["language"] += 1
        elif any(len(graph[w]) != len(group)-1 for w in group):
            rejected["incomplete_or_contradictory"] += 1
        elif any(p in blocked for p in combinations(sorted(group), 2)):
            rejected["cannot_link"] += 1
        elif len(keys) != 1 or not all(keys):
            rejected["canonical"] += 1
        else:
            accepted.append(sorted(group))
    return accepted, rejected


def timed(fn):
    times = []
    for _ in range(5):
        start = perf_counter()
        result = fn()
        times.append((perf_counter() - start)*1000)
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, dict(ms=median(times), peak_kib=peak/1024)


def link_report(pairs, targets):
    support = sum(math.comb(n, 2) for n in Counter(targets.values()).values())
    matches = sum(targets[a] == targets[b] for a, b in pairs)
    return dict(proposed=len(pairs), matches=matches, positives=support,
                precision=ratio(matches, len(pairs)), recall=ratio(matches, support),
                f1=ratio(2*matches, len(pairs)+support))


def variant_report(gold, decisions):
    """Audit only pairs within external reference groups, after classification."""
    groups = defaultdict(list)
    for word, native in gold.items():
        groups[native].append(word)
    counts = defaultdict(Counter)
    for forms in groups.values():
        for a, b in combinations(sorted(forms), 2):
            left, right = (re.sub(r"([aeiou])\1+", r"\1", w) for w in (a, b))
            key = "vowel_repetition" if left == right else "remaining"
            link, reason = decisions.get((a, b), (None, "unretrieved"))
            counts[key]["linked" if link else reason] += 1
    return counts


def evaluate(targets, predictions, languages):
    from experiments.m02_v2_hybrid import classify, retrieve
    from src.metrics.metric_02_transliteration_score import phonetic_key
    words = list(targets)
    if set(words) != set(predictions) or set(words) != set(languages):
        raise ValueError("Cached vocabulary mismatch")
    report = {}
    for n in SIZES:
        (pairs, overflow), retrieval = timed(lambda: retrieve(words[:n], predictions, POSTING_LIMIT))
        decisions, classification = timed(lambda: {
            pair: classify(*pair, predictions) for pair in sorted(pairs)})
        (families, rejected), construction = timed(lambda: safe_families(decisions, predictions, languages))
        links = [p for p, (v, _) in decisions.items() if v is True]
        guarded = [p for g in families for p in combinations(g, 2)]
        gold = {w: targets[w] for w in words[:n]}
        canonical = [p for p in pairs if predictions[p[0]]["hypothesis"] and
                     predictions[p[0]]["hypothesis"] == predictions[p[1]]["hypothesis"]]
        phone = [p for p in pairs if phonetic_key(p[0]) == phonetic_key(p[1])]
        # Isolate structural checks on the known Telugu reference panel.
        structural, _ = safe_families(decisions, predictions, dict.fromkeys(gold, "te"))
        clean = [p for g in structural for p in combinations(g, 2)]
        report[n] = dict(retrieval=retrieval, classification=classification, construction=construction,
                         variants=variant_report(gold, decisions),
                         closure=closure_report(decisions, gold), structural=link_report(clean, gold),
                         top1=sum(predictions[w]["alternatives"][0][0] == gold[w]
                                  for w in gold if predictions[w]["alternatives"]),
                         top3=sum(gold[w] in dict(predictions[w]["alternatives"]) for w in gold),
                         guarded_types=sum(map(len, families)),
                         overflow=overflow, candidates=link_report(pairs, gold),
                         abstain=sum(v is None for v, _ in decisions.values()),
                         hybrid=link_report(links, gold), guarded=link_report(guarded, gold),
                         phonetic=link_report(phone, gold), canonical=link_report(canonical, gold),
                         rejected=rejected, accepted=len(families))
    return report


def lexical_counts(root):
    from wordfreq import zipf_frequency
    return {domain: dict(Counter(label for w, _, label in cm_examples(root / (domain + ".txt"))
                                 if zipf_frequency(normalize(w), "en") >= 3.5))
            for domain in ("Blog", "Twitter")}


def robustness():
    from experiments.m02_v2_hybrid import family_diagnostic
    cases = {
        "verified": ({"a": 10}, {}, True),
        "unsupported": ({"a": 10}, {}, False),
        "tiny": ({"a": 1, "b": 1}, {}, False),
        "balanced": ({"a": 2, "b": 2}, {}, False),
        "large": ({"a": 500, "b": 500}, {}, False),
        "dominant": ({"a": 99, "b": 1}, {}, False),
        "reference": ({"a": 8, "b": 2}, {}, False),
        "missed": ({"a": 8}, {"b": 2}, False),
        "partial": ({"a": 8, "b": 1}, {"u": 1}, False),
        "merge": ({"a": 5, "b": 5}, {}, False),
        "intrusion": ({"a": 8, "b": 2, "en": 10}, {}, False),
        "unresolved": ({"a": 2, "b": 2}, {"u": 100, "v": 100}, False),
    }
    return {name: family_diagnostic({"known": counts, "unknown": unknown},
                                    verified_single=("known",) if verified else (),
                                    ambiguous=("unknown",))
            for name, (counts, unknown, verified) in cases.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("neural", "lid", "evaluate"))
    action = parser.parse_args().action
    verify_freeze()
    root = ROOT / "data/external/m02-validation"
    for name, expected in SAMPLES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected validation sample: {name}")
    old = ROOT / "data/external/xlit-pilot"
    previous = {w for name in ("panel", "ud", "smoke")
                for w in json.loads((old / (name + ".json")).read_bytes())["predictions"]}
    if digest("\n".join(sorted(previous))) != "01c6e717bad6b45cf90abbe72bc85563c51613d2b2acca53068337f66612bdad":
        raise ValueError("Phase 6B exclusion vocabulary changed")
    targets = select_words(lexicon(root / "te.tsv"), previous)
    if action == "evaluate":
        neural = json.loads((root / "neural.json").read_bytes())
        lid = json.loads((root / "lid.json").read_bytes())
        result = evaluate(targets, neural["predictions"], lid["labels"])
        result["lexical_counts"] = lexical_counts(root)
        result["synthetic"] = robustness()
        print(json.dumps(result, allow_nan=False))
        return
    path = root / (action + ".json")
    if path.exists():
        raise FileExistsError(path)
    if action == "neural":
        result = neural_trial(list(targets), old / "indicxlit-en-indic-v1.0.zip")
    else:
        result = lid_trial(root, previous, targets)
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)
    print(json.dumps({k: v for k, v in result.items() if k not in ("labels", "predictions")}))


if __name__ == "__main__":
    main()
