"""Bounded, offline IndicXlit CPU experiment. No engine or MQS imports.

Input CSV: token,frequency and optional language (te/en/ambiguous/unknown).
Without independent Telugu evidence only counterfactual mappings are reported.
"""
import argparse
from collections import Counter, defaultdict, deque
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
from time import perf_counter
import unicodedata
import zipfile

ARCHIVE_SHA = "31dabc448c14dfac03015763d35cc4c895d8ee2b831fe23c64a5c5aea4f169ca"
MAX_TYPES = 300
MAX_LENGTH = 32
MAX_ROWS = 1024
MAX_STEPS = 40


class IndicXlitCPU:
    """Inference only, pinned to the v1.0 en-indic Fairseq transformer.

    Direct CPU application of the pre-norm blocks. No dictionary rescoring.
    The bounded beam is a pilot decoder, not claimed identical to Fairseq.
    """
    def __init__(self, archive):
        import torch
        self.t = torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with Path(archive).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != ARCHIVE_SHA:
                raise ValueError("Expected the official en-indic v1.0 ZIP")
            with zipfile.ZipFile(f) as z:
                def vocab(lang):
                    lines = z.read(f"corpus-bin/dict.{lang}.txt").decode().splitlines()
                    return ["<s>", "<pad>", "</s>", "<unk>"] + [s.rsplit(" ", 1)[0] for s in lines]
                src, self.tgt = vocab("en"), vocab("te")
                with torch.serialization.safe_globals([argparse.Namespace]):
                    ckpt = torch.load(io.BytesIO(z.read("transformer/indicxlit.pt")),
                                      map_location="cpu", weights_only=True)
        cfg = ckpt["cfg"]["model"]
        # Official en2indic/lang_list.txt is en followed by checkpoint pair order.
        langs = ["en"] + [pair.split("-")[1] for pair in cfg.lang_pairs.split(",")]
        self.tag = len(src) + langs.index("te")
        self.src = {c: i for i, c in enumerate(src)}
        self.w = ckpt["model"]
        if (self.tag != 52 or len(src) + len(langs) != self.w["encoder.embed_tokens.weight"].size(0)
                or len(self.tgt) + len(langs) != self.w["decoder.output_projection.weight"].size(0)):
            raise ValueError("Incompatible language dictionary")
        # Fairseq sinusoidal positions start at padding_idx + 1.
        freq = torch.exp(torch.arange(128) * (-math.log(10000) / 127))
        phase = torch.arange(2, MAX_STEPS + 5)[:, None] * freq
        self.pos = torch.cat([phase.sin(), phase.cos()], dim=1)
        self.mask = torch.ones(MAX_STEPS, MAX_STEPS, dtype=torch.bool).triu(1)

    def linear(self, x, name):
        return self.t.nn.functional.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias"))

    def norm(self, x, name):
        return self.t.nn.functional.layer_norm(x, (256,), self.w[name + ".weight"], self.w[name + ".bias"])

    def attend(self, query, memory, key, causal=False):
        def project(x, part):
            return self.linear(x, key + "." + part + "_proj").unflatten(-1, (4, 64)).transpose(1, 2)
        q = project(query, "q")
        k, v = project(memory, "k"), project(memory, "v")
        scores = (q / 8) @ k.transpose(-1, -2)
        if causal:
            scores.masked_fill_(self.mask[:query.size(1), :query.size(1)], -math.inf)
        values = scores.softmax(-1) @ v
        return self.linear(values.transpose(1, 2).flatten(2), key + ".out_proj")

    def stack(self, ids, memory=None):
        side = "encoder" if memory is None else "decoder"
        x = 16 * self.w[side + ".embed_tokens.weight"][ids] + self.pos[:ids.size(1)]
        x = self.norm(x, side + ".layernorm_embedding")
        for i in range(6):
            layer = f"{side}.layers.{i}."
            y = self.norm(x, layer + "self_attn_layer_norm")
            x = x + self.attend(y, y, layer + "self_attn", memory is not None)
            if memory is not None:
                y = self.norm(x, layer + "encoder_attn_layer_norm")
                x = x + self.attend(y, memory, layer + "encoder_attn")
            y = self.norm(x, layer + "final_layer_norm")
            y = self.t.nn.functional.gelu(self.linear(y, layer + "fc1"))
            x = x + self.linear(y, layer + "fc2")
        return self.norm(x, side + ".layer_norm")

    def __call__(self, token, k):
        t = self.t
        with t.inference_mode():
            memory = self.stack(t.tensor([[self.tag, *(self.src[c] for c in token), 2]]))
            paths = t.tensor([[2]])  # Fairseq uses EOS as the initial decoder input.
            beam = max(4, k)
            totals = t.zeros(1)
            completed = []
            for step in range(MAX_STEPS):
                hidden = self.stack(paths, memory)[:, -1]
                scores = self.linear(hidden, "decoder.output_projection").log_softmax(-1)
                scores[:, [0, 1, 3]] = -math.inf
                scores[:, len(self.tgt):] = -math.inf
                if not step:
                    scores[:, 2] = -math.inf
                values, indices = (scores + totals[:, None]).flatten().topk(beam * 2)
                active, next_scores = [], []
                for rank, (value, idx) in enumerate(zip(values.tolist(), indices.tolist())):
                    parent, symbol = divmod(idx, scores.size(1))
                    if symbol == 2:
                        if rank < beam:
                            text = "".join(self.tgt[j] for j in paths[parent, 1:].tolist())
                            completed.append((unicodedata.normalize("NFC", text), value / (step + 1)))
                    elif len(active) < beam:
                        active.append(paths[parent].tolist() + [symbol])
                        next_scores.append(value)
                if len(completed) >= beam:
                    break
                paths, totals = t.tensor(active), t.tensor(next_scores)
            return sorted(completed, key=lambda p: (-p[1], p[0]))[:k]


def normalize(token):
    return unicodedata.normalize("NFC", token.strip()).casefold()


def decide(alternatives, margin):
    if not alternatives:
        return None, "missing"
    if len(alternatives) < 2:
        return None, "no_runner_up"
    best, score = alternatives[0]
    if not re.fullmatch(r"[\u0c00-\u0c7f]+", best):
        return None, "non_telugu_output"
    gap = score - alternatives[1][1]
    if not math.isfinite(gap) or gap <= margin:
        return None, "small_gap"
    return best, "candidate"


class Pilot:
    def __init__(self, decoder, k=3, margin=0.10, cap=MAX_TYPES):
        if not (2 <= k <= 5 and 1 <= cap <= MAX_TYPES and math.isfinite(margin) and margin >= 0):
            raise ValueError("Use k 2–5, cap 1–300 and a finite nonnegative margin")
        self.decoder, self.k, self.margin, self.cap = decoder, k, margin, cap
        self.cache = {}
        self.hits = 0

    def predict(self, token):
        word = normalize(token)
        if word in self.cache:
            self.hits += 1
            return self.cache[word]
        if len(self.cache) >= self.cap:
            raise ValueError("Unique-token cap exceeded")
        if len(word) > MAX_LENGTH or not re.fullmatch("[a-z]+", word):
            choices, key, reason = [], None, "unsupported_input"
        else:
            choices = self.decoder(word, self.k)
            key, reason = decide(choices, self.margin)
        self.cache[word] = dict(alternatives=choices, hypothesis=key, status=reason)
        return self.cache[word]


def consistency(families):
    """Occurrence-weighted descriptive scores for eligible, independently gated forms."""
    totals = Counter()
    eligible = 0
    for counts in families.values():
        n = sum(counts.values())
        if n < 2:
            continue
        eligible += n
        totals["agreement"] += sum(c * (c - 1) for c in counts.values()) / (n - 1)
        totals["dominance"] += max(counts.values())
        entropy = -sum(c / n * math.log2(c / n) for c in counts.values())
        totals["entropy_consistency"] += n * (1 - entropy / math.log2(len(counts)) if len(counts) > 1 else 1)
    return dict(eligible_occurrences=eligible,
                scores={key: 100 * value / eligible for key, value in totals.items()} if eligible else None)


def group(rows, pilot):
    families = defaultdict(Counter)
    for row in rows:
        token = normalize(row["token"])
        n = int(row["frequency"])
        if n <= 0:
            raise ValueError("Frequencies must be positive")
        result = pilot.predict(token)
        # A script hypothesis alone must never supply the language label.
        if row.get("language") == "te" and result["hypothesis"]:
            families[result["hypothesis"]][token] += n
    return dict(families=families, **consistency(families))


def ratio(a, b):
    return a / b if b else None


def collision_diagnostic(rows, predictions):
    """Sensitivity to one-spelling buckets only. Neither language nor identity is verified."""
    frequencies = {}
    for row in rows:
        for side in ("a", "b"):
            token = normalize(row["token_" + side])
            count = int(row["frequency_" + side])
            if count < 1 or frequencies.setdefault(token, count) != count:
                raise ValueError("Missing or inconsistent endpoint counts")
    buckets = defaultdict(Counter)
    for token, count in frequencies.items():
        key = predictions[token]["hypothesis"]
        if key:
            buckets[key][token] = count
    multi = {k: v for k, v in buckets.items() if len(v) > 1}
    return dict(types=len(frequencies), occurrences=sum(frequencies.values()),
                buckets=len(buckets), multi_buckets=len(multi),
                all_buckets=consistency(buckets), collisions_only=consistency(multi))


def compare(rows, predictions):
    """Pair-only collision diagnostic. No inference of endpoint language."""
    counts = Counter(dict.fromkeys(("tp", "fp", "fn", "tn", "abstain_yes", "abstain_no", "unsure"), 0))
    for row in rows:
        a, b = (predictions[normalize(row[key])]["hypothesis"] for key in ("token_a", "token_b"))
        truth = row["decision"]
        if truth == "unsure":
            counts["unsure"] += 1
        elif truth not in ("yes", "no"):
            raise ValueError("Expected yes/no/unsure")
        elif a is None or b is None:
            counts["abstain_" + truth] += 1
        else:
            counts[{(True, "yes"): "tp", (True, "no"): "fp",
                    (False, "yes"): "fn", (False, "no"): "tn"}[a == b, truth]] += 1
    tp, fp, fn, tn = (counts[k] for k in ("tp", "fp", "fn", "tn"))
    missed = counts["abstain_yes"]
    return dict(counts=counts, precision=ratio(tp, tp + fp), selective_recall=ratio(tp, tp + fn),
                selective_f1=ratio(2 * tp, 2 * tp + fp + fn),
                recall=ratio(tp, tp + fn + missed), f1=ratio(2 * tp, 2 * tp + fp + fn + missed),
                coverage=ratio(tp + fp + fn + tn, len(rows) - counts["unsure"]))


def contradictions(rows):
    graph = defaultdict(set)
    for row in rows:
        if row["decision"] == "yes":
            a, b = row["token_a"], row["token_b"]
            graph[a].add(b)
            graph[b].add(a)
    conflicts = []
    for row in rows:
        if row["decision"] != "no":
            continue
        start, end = row["token_a"], row["token_b"]
        queue, seen = deque([[start]]), {start}
        while queue:
            path = queue.popleft()
            if path[-1] == end:
                conflicts.append(path)
                break
            for neighbor in sorted(graph[path[-1]] - seen):
                seen.add(neighbor)
                queue.append(path + [neighbor])
    return conflicts


def read_rows(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if len(rows) >= MAX_ROWS:
                raise ValueError("Pilot limited to 1024 rows per file")
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--margin", type=float, default=.10, help="Raw mean log-score gap, not probability")
    parser.add_argument("--cap", type=int, default=MAX_TYPES)
    args = parser.parse_args()
    start = perf_counter()
    import psutil
    process = psutil.Process()
    rows = read_rows(args.tokens) if args.tokens else []
    pairs = read_rows(args.pairs) if args.pairs else []
    vocabulary = dict.fromkeys(normalize(r["token"]) for r in rows)
    for row in rows:
        if int(row["frequency"]) < 1:
            parser.error("Frequencies must be positive integers")
    for pair in pairs:
        for key in ("token_a", "token_b"):
            vocabulary[normalize(pair[key])] = None
    if not vocabulary or len(vocabulary) > args.cap or args.cap > MAX_TYPES:
        parser.error("Supply a nonempty vocabulary within the unique-token cap (maximum 300)")
    init = perf_counter()
    decoder = IndicXlitCPU(args.model)
    pilot = Pilot(decoder, args.top_k, args.margin, args.cap)
    ready = perf_counter()
    for token in vocabulary:
        pilot.predict(token)
    cold = perf_counter() - ready
    # Bypass the cache for a bounded repeatability check.
    repeat = [w for w in vocabulary if pilot.cache[w]["status"] != "unsupported_input"][:8]
    deterministic = [decoder(w, args.top_k) == pilot.cache[w]["alternatives"] for w in repeat]
    warm_start = perf_counter()
    for token in vocabulary:
        pilot.predict(token)
    warm = perf_counter() - warm_start
    hits = pilot.hits
    report = dict(predictions=pilot.cache, sample=group(rows, pilot), input_rows=rows,
                  comparison=compare(pairs, pilot.cache) if pairs else None,
                  contradictions=contradictions(pairs), top_k=args.top_k, margin=args.margin,
                  status_counts=Counter(r["status"] for r in pilot.cache.values()))
    if pairs and {"frequency_a", "frequency_b"} <= pairs[0].keys():
        report["unlabelled_collision_diagnostic"] = collision_diagnostic(pairs, pilot.cache)
    memory = process.memory_info()
    report["performance"] = dict(
        unique=len(vocabulary), torch=decoder.t.__version__, threads=decoder.t.get_num_threads(),
        init_s=ready - init, cold_s=cold, unique_per_s=len(vocabulary) / cold, warm_s=warm,
        hits=hits, misses=len(vocabulary), hit_rate=hits / (hits + len(vocabulary)),
        repeat_tokens=repeat, exact_repeats=sum(deterministic), rss_mib=memory.rss / 2**20,
        peak_mib=memory.peak_wset / 2**20 if hasattr(memory, "peak_wset") else None,
        wall_s=perf_counter() - start)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
