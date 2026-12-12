"""Command line interface for the shared TelCo-QA evaluation engine."""
import argparse
from pathlib import Path

from src.engine import DATASET_PATH, DEFAULT_OUTPUT, METHODS, Options, evaluate


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate Telugu-English dataset quality")
    parser.add_argument("--input", type=Path, default=DATASET_PATH, help="CSV, XLSX or XLS")
    parser.add_argument("--sheet", default=0, help="Excel worksheet name (default first sheet)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Parent of new run directory")
    parser.add_argument("--metrics", nargs="+", type=str.upper, choices=METHODS, help="Default all five")
    parser.add_argument("--text", default="text", help="Original text column")
    parser.add_argument("--source-id", default="id", help="Optional source identifier column")
    parser.add_argument("--script", default="script", help="Optional declared script column")
    parser.add_argument("--annotations", nargs="+", help="Explicit M04 column names")
    parser.add_argument("--domain", help="M05 label column. Omit for unlabelled mode")
    parser.add_argument("--target", help="M05 target from the observed labels")
    parser.add_argument("--review", help="M02 completed or partially edited review.csv")
    parser.add_argument("--model-limit", type=int, default=32, help="First N rows for M01 and M05 only")
    parser.add_argument("--indic-python", help="Isolated Python 3.12 executable")
    parser.add_argument("--ftn", help="IndicLID native model binary")
    parser.add_argument("--ftr", help="IndicLID Roman model binary")
    parser.add_argument("--yama-path", help="Local Yama-Indic snapshot directory")
    args = vars(parser.parse_args(argv))
    path, output = args.pop("input"), args.pop("output")
    metrics, sheet = args.pop("metrics"), args.pop("sheet")
    try:
        run = evaluate(path, output=output, metrics=metrics, sheet=sheet, options=Options(**args))
    except (ValueError, OSError, ImportError, IndexError) as exc:
        parser.error(str(exc))
    for code, result in run["results"].items():
        print(code, result["status"])
        for warning in result["warnings"]:
            print(" ", warning)
    print("Manifest", output.resolve() / run["run_id"] / "manifest.json")
    return int(any(r["status"] in {"blocked", "failed"} for r in run["results"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
