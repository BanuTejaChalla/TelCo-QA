"""Isolated Python 3.12 entry point, invoked with -m src.indic_worker."""
import json
import sys
from importlib.metadata import version
from pathlib import Path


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
    df = pd.DataFrame(json.load(sys.stdin))
    records, tokens, segments, summary = profile(
        df, fasttext.load_model(ftn), fasttext.load_model(ftr)
    )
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
