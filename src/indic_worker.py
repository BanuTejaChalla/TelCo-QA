"""Isolated Python 3.12 entry point, invoked with -m src.indic_worker."""
import json
import hashlib
import sqlite3
import sys
from importlib.metadata import version
from pathlib import Path


class CachedModel:
    """The parent verifies the fixed V5 weight hashes before invoking this worker."""

    def __init__(self, db, kind, load):
        self.db, self.kind, self.load = db, kind, load
        self.model = None
        self.hits = 0

    def predict(self, text, k=1):
        key = hashlib.sha256(f"{self.kind}:{k}:{text}".encode()).hexdigest()
        row = self.db.execute("SELECT reply FROM predictions WHERE key=?", (key,)).fetchone()
        if row:
            self.hits += 1
            return json.loads(row[0])
        if self.model is None:
            self.model = self.load()
        labels, scores = self.model.predict(text, k=k)
        reply = [list(labels), list(map(float, scores))]
        self.db.execute("INSERT OR IGNORE INTO predictions VALUES (?,?)", (key, json.dumps(reply)))
        self.db.commit()
        return reply


def main():
    if sys.version_info[:2] != (3, 12):
        raise ImportError("V5 requires Python 3.12")
    for name, expected in (("numpy", "1.26.4"), ("fasttext-wheel", "0.9.2")):
        if version(name) != expected:
            raise ImportError(f"V5 requires {name}=={expected}")
    import fasttext
    import pandas as pd
    from .metrics.indiclid_v5 import profile

    folder, ftn, ftr = sys.argv[1:]
    class ProgressFrame(pd.DataFrame):
        def iterrows(self):
            for i, row in super().iterrows():
                yield i, row
                if (i+1) % 64 == 0 or i+1 == len(self):
                    print(f"processed {i+1}", flush=True)

    df = ProgressFrame(json.load(sys.stdin))
    db = sqlite3.connect("data/external/indiclid-v1/predictions-v5.sqlite", timeout=60)
    db.execute("CREATE TABLE IF NOT EXISTS predictions (key TEXT PRIMARY KEY, reply TEXT)")
    native = CachedModel(db, "ftn", lambda: fasttext.load_model(ftn))
    roman = CachedModel(db, "ftr", lambda: fasttext.load_model(ftr))
    records, tokens, segments, summary = profile(df, native, roman)
    db.close()
    summary["cached_segment_calls"] = native.hits + roman.hits
    for name, table in (("records", records), ("tokens", tokens), ("segments", segments)):
        if not table.empty:
            table.to_csv(Path(folder) / f"{name}.csv", index=False)
    scores = segments.get("model_confidence", pd.Series(dtype=float)).dropna()
    summary["runtime"] = {"python": sys.version.split()[0], **{
        name: version(name) for name in ("fasttext-wheel", "numpy", "pandas", "regex")
    }}
    summary["outside_unit_interval"] = int((~scores.between(0, 1)).sum())
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
