"""Runtime boundaries for the two model-backed reference methods."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryFile
from uuid import uuid4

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


def indiclid(data, opt, folder, result, notify=None):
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
    with TemporaryFile() as errors, subprocess.Popen(
            [str(python.absolute()), "-B", "-m", "src.indic_worker", str(folder), *paths],
            cwd=PROJECT_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
            encoding="utf8", env={**os.environ, "PYTHONIOENCODING": "utf-8"}) as proc:
        try:
            proc.stdin.write(json.dumps(columns))
            proc.stdin.close()
        except BrokenPipeError:
            pass
        payload = ""
        for line in proc.stdout:
            if line.startswith("processed "):
                if notify:
                    notify("IndicLID records", int(line.split()[1]), len(frame))
            else:
                payload += line
        if proc.wait():
            errors.seek(0)
            message = errors.read().decode(errors="replace").strip().splitlines()[-1:] or ["IndicLID worker exited unexpectedly"]
            if any(t in message[0] for t in ("ImportError", "ModuleNotFoundError", "PackageNotFoundError")):
                raise ImportError(message[0])
            raise RuntimeError(message[0])
    summary = json.loads(payload)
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


def generate_domains(data, opt, folder, result, notify=None):
    """Acquire only model labels, preserving failed attempts in the row report."""
    import pandas as pd
    from .metrics.yama_indic import predict, question

    frame = sample(data, opt, result)
    result.coverage["unsampled_rows"] = len(data.frame) - len(frame)
    path = Path(opt.yama_path or DEFAULT_YAMA)
    prompt, mapping = question([])
    cache = folder.parent.parent / ".yama-batches-v1"
    identity = [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                for p in sorted(path.glob("*")) if p.is_file()]
    batches, fallbacks, hits, agent = [], 0, 0, None
    for start in range(0, len(frame), 64):
        part = frame[opt.text].iloc[start:start+64]
        key = json.dumps([str(path.resolve()), identity, prompt, mapping,
                          [None if pd.isna(v) else str(v) for v in part]], sort_keys=True)
        # Keep file names within Windows path limits and verify the full key on replay.
        fingerprint = hashlib.sha256(key.encode()).hexdigest()
        checkpoint = cache / (fingerprint[:32] + ".json")
        if identity and checkpoint.exists():
            stored = json.loads(checkpoint.read_bytes())
            if stored.get("fingerprint") != fingerprint:
                raise ValueError("Yama checkpoint fingerprint mismatch")
            batch, count = pd.DataFrame(stored["rows"]), stored["fallbacks"]
            hits += len(part)
        else:
            if agent is None:
                agent = load_yama(path)
            batch, count = predict(part, agent, prompt, mapping)
            if identity and batch.prediction_status.isin(["success", "empty_text"]).all():
                cache.mkdir(parents=True, exist_ok=True)
                temp = cache / (uuid4().hex + ".tmp")
                temp.write_text(json.dumps(dict(rows=batch.astype(object)
                                               .where(batch.notna(), None).to_dict(orient="records"),
                                               fallbacks=count, fingerprint=fingerprint), allow_nan=False), encoding="utf8")
                temp.replace(checkpoint)
        batch["record_id"] += start
        batches.append(batch)
        fallbacks += count
        if notify:
            notify("Yama records", start + len(part), len(frame))
    rows = pd.concat(batches, ignore_index=True)
    result.coverage["cached_rows"] = hits
    rows.to_csv(folder / "records.csv", index=False)
    successful = rows[rows.prediction_status.eq("success")]
    result.details.update(model="LatentAILabs/yama-indic", snapshot=path.name)
    result.coverage.update(prediction_counts=rows.prediction_status.value_counts().to_dict(),
                           attempted_rows=int(rows.prediction_status.ne("empty_text").sum()),
                           successful_predictions=len(successful),
                           inference_coverage_pct=100 * len(successful) / len(rows),
                           missing_labels=len(rows) - len(successful),
                           evaluated_rows=len(successful), primary_rows=len(successful))
    if successful.empty:
        raise RuntimeError("No successful Yama predictions. Inspect records.csv")
    if fallbacks:
        result.warnings.append(f"Used single-record fallback for {fallbacks} batches")
    if len(successful) < len(rows):
        result.warnings.append("Some rows lack successful predictions. See prediction_counts.")
    confidence = pd.to_numeric(successful.yama_confidence, errors="coerce").dropna()
    result.measure("mean_confidence", float(confidence.mean()) if len(confidence) else None,
                   "raw score", len(confidence), "numeric successful predictions")
    return successful.yama_domain_label


def domain(data, opt, folder, result, notify=None):
    from .metrics.yama_indic import (available_domains, clean_labels, general_statistics,
                                     resolve_target, score_target)

    mode = opt.domain_mode
    if mode is None:
        mode = "existing" if opt.domain is not None else "yama"
    result.coverage["label_source"] = mode
    if mode == "existing":
        if opt.domain not in data.frame or opt.domain == opt.text:
            raise ValueError("Select an existing --domain column distinct from text")
        original = data.frame[opt.domain]
        data.keys().to_frame().assign(original_domain=original).to_csv(folder / "records.csv", index=False)
        primary = clean_labels(original)
        domains = available_domains(primary)
        result.coverage.update(evaluated_rows=len(primary), primary_rows=len(primary),
                               missing_labels=len(original) - len(primary), inference_coverage_pct=None)
        result.details.update(primary_source="original labels", domain_column=opt.domain)
    elif mode == "yama":
        domains = available_domains()
        result.details["primary_source"] = "Yama predictions"
    else:
        raise ValueError("domain_mode must be existing or yama")

    target = resolve_target(opt.target, domains) if opt.target is not None else None
    result.details.update(label_source=mode, domains=domains, target=target)
    if mode == "yama":
        primary = generate_domains(data, opt, folder, result, notify)
    elif primary.empty:
        result.status = "not_applicable"
        result.warnings.append("No nonblank domain labels. Select --domain-mode yama to classify text.")
        return

    table, measures = general_statistics(primary, taxonomy=domains)
    if target is not None:
        measures.update(score_target(table, target))
    table.to_csv(folder / "distribution.csv", index=False)
    result.details.update(dominant=table.iloc[0].domain, distribution=table.to_dict(orient="records"),
                          interpretation="Equal shares describe uniformity, not universal dataset quality.")
    units = {"hhi": "index", "target_gap": "percentage points", "target_ratio": "ratio",
             "target_count": "records", "additions_for_dominance": "records", "entropy": "nats"}
    for name, value in measures.items():
        result.measure(name, value, units.get(name, "percent"), len(primary), "primary records")
