"""Bounded Phase 6E probes. Run as a module from the repository root."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
import re

from experiments import m02_v2_independent_validation as prior
from experiments.m02_v2_pilot import IndicXlitCPU, Pilot, normalize

ROOT = prior.ROOT / "data/external/m02-validation"
OLD = ROOT.parent / "xlit-pilot"
DOMAINS = ("Blog", "Twitter")


def split_samples(files, dev_size=256, test_size=128):
    """Hold out later sentences and remove development spellings across both domains."""
    development, later, seen = {}, {}, set()
    for domain, path in files.items():
        dev, pool = [], []
        for line in path.read_bytes().split(b"\n")[:-1]:
            # Keep raw sentence boundaries even for excluded tags.
            fields = line.decode().split()
            if not fields:
                pool.append([])
            elif len(fields) == 2:
                if not pool:
                    pool.append([])
                pool[-1].append(fields)
        later[domain] = []
        for rows in pool:
            early = len(dev) < dev_size
            if early:
                seen.update(normalize(w) for w, _ in rows)
            for i, (w, label) in enumerate(rows):
                if label not in ("te", "en") or not re.fullmatch("[A-Za-z]+", w):
                    continue
                neighbors = tuple(normalize(rows[j][0]) for j in (i-1, i+1)
                                  if 0 <= j < len(rows) and rows[j][0].isascii()
                                  and rows[j][0].isalpha())
                item = (w, neighbors, label)
                if not early:
                    later[domain].append(item)
                elif len(dev) < dev_size:
                    dev.append(item)
        development[domain] = dev
    evaluation = {d: [r for r in rows if normalize(r[0]) not in seen][:test_size]
                  for d, rows in later.items()}
    if any(len(development[d]) != dev_size or len(evaluation[d]) != test_size for d in files):
        raise ValueError("Insufficient examples for the fixed split")
    return {"development": development, "evaluation": evaluation}


def load(path):
    return json.loads(path.read_bytes())


def save(path, values):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(values, stream, allow_nan=False)


def cached():
    prior.verify_freeze()
    for name, expected in prior.SAMPLES.items():
        if sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected sample: {name}")
    splits = split_samples({d: ROOT / (d + ".txt") for d in DOMAINS})
    words = {normalize(w) for domains in splits.values() for rows in domains.values()
             for w, _, _ in rows}
    preds = {}
    for name in ("panel", "smoke", "ud"):
        cache = load(OLD / (name + ".json"))
        if (cache["top_k"], cache["margin"]) != (prior.K, prior.MARGIN):
            raise ValueError("Pilot cache configuration mismatch")
        preds.update(cache["predictions"])
    targets = prior.select_words(prior.lexicon(ROOT / "te.tsv"), set(preds))
    reference = load(ROOT / "neural.json")["predictions"]
    if set(targets) != set(reference):
        raise ValueError("Reference cache mismatch")
    preds.update(reference)
    return splits, words, targets, preds


def fill_cache(missing, path):
    if path.exists() or len(missing) > 768:
        raise ValueError("Cache exists or inference cap exceeded")
    model = IndicXlitCPU(OLD / "indicxlit-en-indic-v1.0.zip")
    result = {}
    for i in range(0, len(missing), 256):
        pilot = Pilot(model, k=prior.K, margin=prior.MARGIN, cap=256)
        for word in missing[i:i+256]:
            result[word] = pilot.predict(word)
    save(path, result)
    print("New unique predictions", len(result))


def language_cache(splits, predictions, targets, path):
    """Cache case-sensitive baseline calls and native vocabulary membership only."""
    import fasttext
    from src.metrics.indiclid_v5 import predict_segment

    if path.exists():
        raise FileExistsError(path)

    def model(key):
        binary, = (ROOT.parent / "indiclid-v1" / key).rglob("*.bin")
        return fasttext.load_model(str(binary))

    ftr = model("ftr")
    words = {w for domains in splits.values() for rows in domains.values() for w, _, _ in rows}

    def predict(text, native):
        return predict_segment(ftr, text, "FTR")["predicted_language"]

    baseline = {w: prior.token_class(w, predict) for w in sorted(words)}
    del ftr
    ftn = model("ftn")
    native = {form for w in set(targets) | {normalize(w) for w in words}
              for form, _ in predictions[w]["alternatives"][:3]
              if re.fullmatch(r"[\u0c00-\u0c7f]+", form)}
    hits = sorted(w for w in native if ftn.get_word_id(w) >= 0)
    save(path, dict(baseline=baseline, native=hits))
    print("Baseline calls, native hits", len(baseline), len(hits))


def identify(word, neighbors, predictions, native, frequency, hint=None, *, ambiguous=False):
    """Classify one occurrence. Inputs contain no corpus labels. Hint is optional."""
    if ambiguous:
        return "uncertain"
    w = normalize(word)
    if re.fullmatch(r"[\u0c00-\u0c7f]+", w) and any(c.isalpha() for c in w):
        return "te"
    if re.fullmatch(r"[\u0c80-\u0cff]+|[\u0900-\u097f]+|[\u0b80-\u0bff]+", w) and any(c.isalpha() for c in w):
        return "other"
    if not re.fullmatch("[a-z]{1,32}", w):
        return "uncertain"

    entry = predictions.get(w, {})
    strong = bool(entry.get("hypothesis")) and entry["hypothesis"] in native
    weak = any(form in native for form, _ in entry.get("alternatives", [])[:3])
    english = frequency(w)
    context = [frequency(normalize(x)) for x in neighbors if normalize(x) != w]
    english_context = bool(context) and min(context) >= 3.5
    telugu_context = any(predictions.get(normalize(x), {}).get("hypothesis") in native
                         and frequency(normalize(x)) < 2.5 for x in neighbors if normalize(x) != w)

    if english >= 3.5:
        if hint == "te" or (strong and len(w) <= 3 and not english_context):
            return "uncertain"
        return "en"
    if hint == "en":
        return "uncertain" if strong else "en"
    if english >= 2.5 and (english_context or not weak) and hint != "te":
        return "en" if not strong else "uncertain"
    if english >= 2.0 and hint != "te":
        return "uncertain"
    if hint == "te" or strong or (weak and telugu_context and not english_context):
        return "te"
    if hint == "other" and not weak and english < 2.5:
        return "other"
    return "uncertain"


def predict_rows(rows, predictions, native, baseline):
    from wordfreq import zipf_frequency

    def frequency(w):
        return zipf_frequency(w, "en")

    guesses = [identify(w, neighbors, predictions, native, frequency, baseline.get(w))
               for w, neighbors, _ in rows]
    return guesses


def summarize(rows, guesses):
    report = prior.label_report([label for _, _, label in rows], guesses)
    report["binary"] = sum(g in {"te", "en"} for g in guesses)
    return report


def token_results(domains, predictions, native, baseline):
    return {d: dict(ftr=summarize(rows, [baseline[w] for w, _, _ in rows]),
                    no_hint=summarize(rows, predict_rows(rows, predictions, native, {})),
                    hybrid=summarize(rows, predict_rows(rows, predictions, native, baseline)))
            for d, rows in domains.items()}


def family_test(targets, predictions, baseline, native, extra=()):
    """Replay the frozen spelling graph. Optional English distractors stress the gate."""
    from experiments.m02_v2_hybrid import discover

    rows = [(w, (), "te") for w in targets] + list(extra)
    words = {normalize(w) for w, _, _ in rows}
    decisions, _ = discover(words, predictions)
    results = {}
    for name, guesses in (
        ("ftr", [baseline[w] for w, _, _ in rows]),
        ("no_hint", predict_rows(rows, predictions, native, {})),
        ("hybrid", predict_rows(rows, predictions, native, baseline)),
    ):
        uses = defaultdict(set)
        for (w, _, _), label in zip(rows, guesses):
            uses[normalize(w)].add(label)
        labels = {w: "te" for w, values in uses.items() if values == {"te"}}
        families, _ = prior.safe_families(decisions, predictions, labels)
        pairs = [pair for group in families for pair in combinations(group, 2)]
        internal = [(a, b) for a, b in pairs if a in targets and b in targets]
        results[name] = dict(links=prior.link_report(internal, targets),
                             admitted=len(set(labels) & targets.keys()),
                             families=len(families), english_admitted=len(set(labels) - targets.keys()),
                             english_links=len(pairs)-len(internal))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("xlit", "lid", "development", "evaluation"))
    action = parser.parse_args().action
    splits, words, targets, predictions = cached()
    missing = sorted(words - predictions.keys())
    xlit_path, lid_path = ROOT / "6e-xlit.json", ROOT / "6e-lid.json"
    if action == "xlit":
        fill_cache(missing, xlit_path)
        return
    extra = load(xlit_path)
    if set(extra) != set(missing):
        raise ValueError("Unexpected transliteration cache keys")
    predictions.update(extra)
    if action == "lid":
        language_cache(splits, predictions, targets, lid_path)
        return
    cache = load(lid_path)
    baseline, native = cache["baseline"], set(cache["native"])
    domains = splits[action]
    # Restrict context lookup to this panel, without borrowing another split's cache.
    panel = {normalize(w): predictions[normalize(w)] for rows in domains.values() for w, _, _ in rows}
    report = token_results(domains, panel, native, baseline)
    if action == "development":
        original = load(ROOT / "lid.json")["report"]
        for d in domains:
            if report[d]["ftr"]["counts"] != original[d]["token"]["counts"]:
                raise ValueError("Phase 6D baseline mismatch")
    else:
        english = [r for rows in domains.values() for r in rows
                   if r[2] == "en" and normalize(r[0]) not in targets]
        ftr = baseline | load(ROOT / "lid.json")["labels"]
        report["reference"] = family_test(targets, predictions, ftr, native)
        report["english_types"] = len({normalize(r[0]) for r in english})
        report["stress"] = family_test(targets, panel | {w: predictions[w] for w in targets},
                                       ftr, native, english)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()

