"""Runtime boundaries for the two model-backed reference methods."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

from .data_loader import PROJECT_ROOT

EXTERNAL = PROJECT_ROOT / "data/external"
WEIGHTS = {
    "ftn": "ffadd99123b7a148e4c7de4f77fad8766f818793d37e16b15b847fea01a30805",
    "ftr": "b691f6c44ad1ba04e18d1d8c649ecd3f7f091075600c9d78f3ce5d6c930fa7bf",
}


def sample(data, opt, result):
    frame = data.frame.head(opt.model_limit)
    result.coverage.update(sample_rows=len(frame), sampling="first rows in source order")
    if len(frame) < len(data.frame):
        result.warnings.append(f"Sample only: first {len(frame)} of {len(data.frame)} rows")
    return frame


def indiclid(data, opt, folder, result):
    frame = sample(data, opt, result)
    default = EXTERNAL / "indic-venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python = Path(opt.indic_python or os.getenv("TELCO_INDIC_PYTHON") or default)
    if not python.is_file():
        raise FileNotFoundError("Missing IndicLID Python 3.12 interpreter")
    paths = []
    for kind, digest in WEIGHTS.items():
        base = EXTERNAL / "indiclid-v1" / kind / ("indiclid-" + kind)
        path = Path(getattr(opt, kind) or os.getenv("TELCO_" + kind.upper())
                    or base / "model_baseline_roman.bin")
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected {kind} model hash")
        paths.append(str(path.resolve()))
    columns = {"id": data.keys().head(len(frame)).tolist()}
    for name, key in (("text", opt.text), ("script", opt.script)):
        if key in frame:
            columns[name] = [None if missing else str(v)
                             for v, missing in zip(frame[key], frame[key].isna())]
    proc = subprocess.run(
        [str(python.absolute()), "-B", "-m", "src.indic_worker", str(folder), *paths],
        cwd=PROJECT_ROOT, input=json.dumps(columns), capture_output=True, encoding="utf8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    if proc.returncode:
        message = proc.stderr.strip().splitlines()[-1:] or ["IndicLID worker exited unexpectedly"]
        if any(t in message[0] for t in ("ImportError", "ModuleNotFoundError", "PackageNotFoundError")):
            raise ImportError(message[0])
        raise RuntimeError(message[0])
    summary = json.loads(proc.stdout)
    result.details = summary
    summary["weights_sha256"] = WEIGHTS.copy()
    counts = summary["counts"]
    values = summary["descriptive_measures"]
    segments = summary["language_segment_count"]
    comparable = values["declared_script_evaluable_record_count"]
    result.coverage.update(evaluated_rows=len(frame), segments=segments, **counts)
    populations = {
        "model_segment_prediction_coverage_pct": (counts["model_segments"], "model segments"),
        "identified_language_segment_coverage_pct": (segments, "segments"),
        "telugu_english_segment_share_pct": (segments, "segments"),
        "telugu_english_alphabetic_character_share_pct": (counts["segment_letters"], "segment letters"),
        "mean_confidence_of_accepted_model_segments": (counts["accepted"], "accepted predictions"),
        "script_character_detection_coverage_pct": (counts["alphabetic"], "alphabetic characters"),
        "latin_plus_telugu_character_share_pct": (counts["alphabetic"], "alphabetic characters"),
        "declared_script_agreement_pct": (comparable, "comparable records"),
        "unicode_text_validity_pct": (counts["characters"], "characters"),
    }
    for name, (n, population) in populations.items():
        result.measure(name, values[name], "percent" if name.endswith("_pct") else "raw score", n, population)
    if summary["outside_unit_interval"]:
        result.warnings.append("Raw confidence outside [0,1] retained in segments.csv")
    result.warnings.append("Predictions are unverified. Inspect raw labels in segments.csv.")


YAMA_REVISION = "9e9174fc43f93cb01a05989d9f0f0c8465b1ee91"
DEFAULT_YAMA = (Path.home() / ".cache/huggingface/hub/models--LatentAILabs--yama-indic"
                / "snapshots" / YAMA_REVISION)


def load_yama(path):
    if not (path / "model.safetensors").is_file():
        raise FileNotFoundError("Yama-Indic snapshot unavailable. Set --yama-path.")
    import thx01
    return thx01.load(str(path.resolve()), device="cpu")


def domain(data, opt, folder, result):
    import pandas as pd
    from .metrics.yama_indic import distribution, predict, question

    frame = sample(data, opt, result)
    labelled = opt.domain is not None
    existing = []
    if labelled:
        if opt.domain not in frame or opt.domain == opt.text:
            raise ValueError("Provide a domain column distinct from text")
        labels = frame[opt.domain].dropna().astype(str).str.strip()
        labels = labels[labels.ne("")]
        existing = sorted(labels.unique().tolist())
        if len(existing) < 2:
            raise ValueError("M05 labelled mode requires at least two distinct domains in the sample")
    prompt, mapping = question(existing)
    path = Path(opt.yama_path or DEFAULT_YAMA)
    agent = load_yama(path)
    rows, fallbacks = predict(frame[opt.text], agent, prompt, mapping)
    if labelled:
        rows["original_domain"] = frame[opt.domain]
    rows.to_csv(folder / "records.csv", index=False)
    successful = rows[rows.prediction_status.eq("success")].copy()
    result.coverage.update(prediction_counts=rows.prediction_status.value_counts().to_dict(),
                           successful_predictions=len(successful))
    if successful.empty:
        raise RuntimeError("No successful Yama predictions. Inspect records.csv")
    if fallbacks:
        result.warnings.append(f"Used single-record fallback for {fallbacks} batches")
    if len(successful) < len(rows):
        result.warnings.append("Some rows lack successful predictions. See prediction_counts.")
    confidence = pd.to_numeric(successful.yama_confidence, errors="coerce").dropna()
    result.measure("mean_confidence", float(confidence.mean()) if len(confidence) else None,
                   "raw score", len(confidence), "numeric successful predictions")
    if labelled:
        comparable = successful.dropna(subset=["original_domain", "yama_domain_label"]).copy()
        comparable["match"] = (comparable.original_domain.astype(str).str.strip().str.lower()
                               == comparable.yama_domain_label.astype(str).str.strip().str.lower())
        comparable.to_csv(folder / "comparison.csv", index=False)
        result.measure("agreement", float(comparable.match.mean() * 100) if len(comparable) else None,
                       "percent", len(comparable), "comparable label pairs")
        result.coverage["comparable"] = len(comparable)
        primary = labels
    else:
        primary = successful.yama_domain_label.dropna().astype(str)
    available = sorted(primary.unique().tolist())
    target = next((x for x in available if opt.target and x.lower() == opt.target.strip().lower()), None)
    if target is None:
        result.status = "pending_target"
        result.warnings.append("Choose --target from details.domains to compute target measures.")
    table, measures = distribution(primary.to_frame("primary_domain"), target)
    table.to_csv(folder / "distribution.csv", index=False)
    result.details.update(model="LatentAILabs/yama-indic", snapshot=path.name, domains=available,
                          primary_source="original labels" if labelled else "Yama predictions",
                          target=target, dominant=table.iloc[0].domain,
                          distribution=table.to_dict(orient="records"))
    result.coverage["primary_rows"] = len(primary)
    units = {"hhi": "index", "target_gap": "percentage points", "target_ratio": "ratio",
             "target_count": "records", "additions_for_dominance": "records", "entropy": "nats"}
    for name, value in measures.items():
        result.measure(name, value, units.get(name, "percent"), len(primary), "primary records")
