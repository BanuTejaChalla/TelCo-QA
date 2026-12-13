"""Dashboard-independent entry point. All paths in the manifest are run-relative."""
import json
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from platform import python_version
from pathlib import Path
from uuid import uuid4

from .data_loader import DATASET_PATH, PROJECT_ROOT, read_source
from .reviews import transliteration
from .models import domain, indiclid
from .m02_protocol import AUTO

METHODS = {
    "M04": ("Annotation availability", "02aface"),
    "M03": ("Code-mix naturalness", "V1"),
    "M02": ("Automatic conditional spelling agreement", AUTO),
    "M01": ("IndicLID", "V5"),
    "M05": ("Domain representativeness", "3.1B"),
}
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/runs"


@dataclass(frozen=True)
class Options:
    text: str | None = None
    source_id: str | None = "id"
    script: str | None = "script"
    annotations: tuple[str, ...] | None = None
    domain: str | None = None
    target: str | None = None
    review: str | None = None
    model_limit: int = 32
    indic_python: str | None = None
    ftn: str | None = None
    ftr: str | None = None
    yama_path: str | None = None
    domain_mode: str | None = None
    m02_version: str = "auto"
    m02_limit: int = 0
    m02_batch_size: int = 32
    full: bool = False


@dataclass
class Result:
    metric: str
    method: str
    version: str
    status: str = "evaluated"
    measurements: dict = field(default_factory=dict)
    coverage: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    details: dict = field(default_factory=dict)
    reports: list = field(default_factory=list)

    def measure(self, name, value, unit, denominator, population):
        self.measurements[name] = dict(value=value, unit=unit, denominator=denominator,
                                       population=population)


def save_json(path, payload):
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    temp = path.with_suffix(".tmp")
    temp.write_text(text, encoding="utf8")
    temp.replace(path)


def annotations(data, opt, folder, result):
    from .metrics.metric_04_annotation_availability import calculate_annotation_availability

    if opt.annotations and len(set(opt.annotations)) != len(opt.annotations):
        raise ValueError("Duplicate annotation selection")
    report = calculate_annotation_availability(data.frame, annotation_columns=opt.annotations)
    summary = report["summary"]
    result.details = summary
    if summary["status"] == "N/A":
        result.status = "not_applicable"
        result.warnings.append(summary["reason"])
        return
    count = summary["annotation_column_count"]
    result.coverage.update(evaluated_rows=len(data.frame), columns=count,
                           complete_rows=summary["records_with_all_annotations"])
    result.measure("availability", summary["overall_score"], "percent", count, "annotation columns")
    report["column_report"].to_csv(folder / "columns.csv", index=False)
    records = report["record_report"][[
        "metric04_available_annotation_count", "metric04_missing_annotation_count",
        "metric04_has_any_annotation", "metric04_has_all_annotations",
    ]].copy()
    records.insert(0, "record_id", data.keys())
    records.to_csv(folder / "records.csv", index=False)


def naturalness(data, opt, folder, result):
    from .metrics.metric_03_naturalness import evaluate_frame

    frame = data.frame[[opt.text]].copy()
    frame.columns = ["text"]
    records, summary = evaluate_frame(frame)
    records = records.drop(columns="text")
    records.insert(0, "record_id", data.keys())
    records.to_csv(folder / "records.csv", index=False)
    result.details = summary
    count = summary["evaluated_records"]
    result.coverage.update(evaluated_rows=count, empty_rows=summary["empty_records"])
    for name, value in {"naturalness": summary["overall_score"], **summary["component_scores"]}.items():
        result.measure(name, value, "percent", count, "nonblank records")


HANDLERS = {"M04": annotations, "M03": naturalness, "M02": transliteration,
            "M01": indiclid, "M05": domain}


def runtime_versions():
    packages = {"python": python_version()}
    for name in ("pandas", "numpy", "openpyxl", "xlrd", "scikit-learn", "wordfreq",
                 "rapidfuzz", "torch", "thx01", "transformers"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    return packages


def rescore_manifest(source, scoring=None):
    """Return a detached assessment from a manifest dict or file without running metrics."""
    if isinstance(source, (str, Path)):
        source = json.loads(Path(source).read_text(encoding="utf-8-sig"))
    if not isinstance(source, dict) or not isinstance(source.get("results"), dict):
        raise ValueError("Expected an evaluation manifest with metric results")
    try:
        # Keep optional scoring dependencies and errors outside metric execution.
        from .master_score import score_manifest

        # Match saved JSON types (including M03 NumPy floats) and isolate mutations.
        snapshot = {k: v for k, v in source.items() if k != "master_score"}
        evidence = json.loads(json.dumps(snapshot, allow_nan=False))
        if scoring is None:
            scoring = (source.get("master_score") or {}).get("profile")
        assessment = score_manifest(evidence, scoring)
        json.dumps(assessment, allow_nan=False)
        return assessment
    except Exception as exc:
        return dict(state="unavailable", mqs=None, run_id=source.get("run_id"),
                    components={}, known_points=None, weight_coverage=None,
                    unresolved_weight=None, completion_range=None,
                    reason=f"Scoring failed ({type(exc).__name__}): {exc}")


def evaluate(path=DATASET_PATH, *, metrics=None, options=None, sheet=0, output=DEFAULT_OUTPUT,
             scoring="exploratory", progress=None):
    """Score by default. Pass settings, a FrozenProfile, or None for metrics only."""
    if scoring == "exploratory":
        scoring = {}
    opt = options or Options()
    if opt.m02_version not in ("auto", "v1", "v2"):
        raise ValueError("Select auto, v1 or v2 for M02")
    if type(opt.m02_batch_size) is not int or not 1 <= opt.m02_batch_size <= 256:
        raise ValueError("M02 batch size must be 1–256")
    selected = list(METHODS if metrics is None else metrics)
    if not selected or set(selected) - METHODS.keys() or len(set(selected)) != len(selected):
        raise ValueError("Select one or more distinct metrics from " + ", ".join(METHODS))
    if type(opt.model_limit) is not int or opt.model_limit < 1:
        raise ValueError("model_limit must be a positive integer")
    data = read_source(path, sheet, text_column=opt.text)
    opt = replace(opt, text=data.profile["text_column"],
                  model_limit=len(data.frame) if opt.full else opt.model_limit)
    run_id = uuid4().hex
    root = Path(output).resolve() / run_id
    root.mkdir(parents=True, exist_ok=False)
    config = asdict(opt)
    if opt.annotations is not None:
        config["annotations"] = list(opt.annotations)
    for key in ("review", "indic_python", "ftn", "ftr", "yama_path"):
        if config[key]:
            config[key] = Path(config[key]).name
    manifest = dict(schema_version=1, run_id=run_id, started=datetime.now(timezone.utc).isoformat(),
                    dataset=dict(name=data.name, sha256=data.digest, sheet=data.sheet,
                                 rows=len(data.frame), columns=list(data.frame.columns),
                                 profile=data.profile),
                    runtime=runtime_versions(), config=config, selected=selected, results={}, status="running")
    ids = data.keys().to_frame()
    if opt.source_id in data.frame:
        ids["source_id"] = data.frame[opt.source_id]
    ids.to_csv(root / "records.csv", index=False)
    manifest["record_index"] = "records.csv"
    save_json(root / "manifest.json", manifest)
    for index, code in enumerate(selected):
        def notify(stage, done, total):
            if progress:
                progress(code, stage, done, total, index, len(selected))

        notify("Starting", 0, len(data.frame))
        folder = root / code
        experimental = code == "M02" and opt.m02_version == "v2"
        automatic = code == "M02" and opt.m02_version == "auto"
        method = ("Experimental family review", "V2-6G") if experimental else METHODS[code]
        if code == "M02" and opt.m02_version == "v1":
            method = ("Hybrid reviewed-cluster entropy", "7c40028")
        result = Result(code, *method, coverage={"input_rows": len(data.frame)})
        try:
            folder.mkdir()
            if automatic:
                from .m02_v2 import automatic as auto_evaluate
                auto_evaluate(data, opt, folder, result, notify)
            elif experimental:
                from .m02_v2 import evaluate as review_families
                review_families(data, opt, folder, result)
            elif code in ("M01", "M05"):
                HANDLERS[code](data, opt, folder, result, notify)
            else:
                HANDLERS[code](data, opt, folder, result)
                if code == "M02":
                    result.details.update(evidence_protocol="V1 reviewed pair entropy")
            json.dumps(asdict(result), allow_nan=False)
        except Exception as exc:
            status = "blocked" if isinstance(exc, (ImportError, FileNotFoundError)) else "failed"
            result = Result(code, *method, status=status, coverage=result.coverage,
                            warnings=[f"{type(exc).__name__}: {exc}"])
        result.reports = sorted(p.relative_to(root).as_posix() for p in folder.glob("*")
                                if p.suffix in {".csv", ".json"})
        manifest["results"][code] = asdict(result)
        save_json(root / "manifest.json", manifest)
        notify(result.status, 1, 1)
    states = {r["status"] for r in manifest["results"].values()}
    if states == {"evaluated"}:
        manifest["status"] = "complete"
    else:
        manifest["status"] = "partial" if len(states) > 1 else states.pop()
    manifest["finished"] = datetime.now(timezone.utc).isoformat()
    if scoring is not None:
        manifest["master_score"] = rescore_manifest(manifest, scoring)
    save_json(root / "manifest.json", manifest)
    return manifest
