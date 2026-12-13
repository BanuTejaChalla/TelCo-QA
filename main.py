"""Command line interface for the shared TelCo-QA evaluation engine."""
import argparse
import json
from pathlib import Path

from src.data_loader import DATASET_PATH, read_source
from src.engine import DEFAULT_OUTPUT, METHODS, Options, evaluate, rescore_manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate Telugu-English dataset quality")
    parser.add_argument("--input", type=Path, default=DATASET_PATH, help="CSV, XLSX or XLS")
    parser.add_argument("--sheet", default=0, help="Excel worksheet name (default first sheet)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Parent of new run directory")
    parser.add_argument("--metrics", nargs="+", type=str.upper, choices=METHODS, help="Default all five")
    parser.add_argument("--text", help="Exact text header, overriding automatic suggestions")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--profile-only", action="store_true", help="Print dataset profile without scoring")
    action.add_argument("--rescore", type=Path, help="Read a saved manifest and print only MQS JSON")
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--scoring", type=Path, help="Exploratory MQS settings JSON")
    profiles.add_argument("--frozen-profile", type=Path, help="Archived canonical MQS research profile")
    parser.add_argument("--source-id", default="id", help="Optional source identifier column")
    parser.add_argument("--script", default="script", help="Optional declared script column")
    parser.add_argument("--annotations", nargs="+", help="Explicit M04 column names")
    parser.add_argument("--domain-mode", choices=("existing", "yama"),
                        help="M05 defaults to existing with --domain, otherwise yama")
    parser.add_argument("--domain", help="Existing M05 label column, ignored in yama mode")
    parser.add_argument("--target", help="Optional M05 target from the selected taxonomy")
    parser.add_argument("--review", help="M02 completed or partially edited review.csv")
    parser.add_argument("--model-limit", type=int, default=32, help="First N rows for M01 and Yama inference only")
    parser.add_argument("--indic-python", help="Isolated Python 3.12 executable")
    parser.add_argument("--ftn", help="IndicLID native model binary")
    parser.add_argument("--ftr", help="IndicLID Roman model binary")
    parser.add_argument("--yama-path", help="Local Yama-Indic snapshot directory")
    args = vars(parser.parse_args(argv))
    path, output = args.pop("input"), args.pop("output")
    metrics, sheet = args.pop("metrics"), args.pop("sheet")
    historical = args.pop("rescore")
    settings, frozen = args.pop("scoring"), args.pop("frozen_profile")
    try:
        if args.pop("profile_only"):
            if settings or frozen:
                parser.error("--profile-only cannot be combined with MQS scoring")
            source = read_source(path, sheet, text_column=args["text"])
            print(json.dumps(source.profile, ensure_ascii=False, indent=2))
            return 0
        scoring = None
        if settings:
            scoring = json.loads(settings.read_text(encoding="utf-8-sig"))
            if not isinstance(scoring, dict):
                parser.error("--scoring requires a JSON object")
        elif frozen:
            from src.master_score import FrozenProfile
            scoring = FrozenProfile(frozen.read_text(encoding="utf-8-sig").strip())
        if historical:
            assessment = rescore_manifest(historical, scoring)
            print(json.dumps(assessment, ensure_ascii=False, indent=2, allow_nan=False))
            return int(assessment["state"] == "unavailable")
        run = evaluate(path, output=output, metrics=metrics, sheet=sheet, options=Options(**args),
                       scoring=scoring)
    except (ValueError, OSError, ImportError, IndexError) as exc:
        parser.error(str(exc))
    for code, result in run["results"].items():
        print(code, result["status"])
        for warning in result["warnings"]:
            print(" ", warning)
    if "master_score" in run:
        score = run["master_score"]
        print("MQS", score["state"], f'{score["mqs"]:.2f}' if score["mqs"] is not None else "")
        if score.get("reason"):
            print(" ", score["reason"])
    print("Manifest", output.resolve() / run["run_id"] / "manifest.json")
    return int(any(r["status"] in {"blocked", "failed"} for r in run["results"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
