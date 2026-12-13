"""Private M02 evidence only. The two worker modes run in existing isolated environments."""
import json
from contextlib import ExitStack
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "data/external"
PILOT = EXTERNAL / "xlit-pilot"
VALIDATION = EXTERNAL / "m02-validation"
CACHE = EXTERNAL / "m02-v2" / "pilot1-k3-gap010-lid5"


def read(path):
    return json.loads(path.read_bytes()) if path.exists() else {}


def worker(action, folder):
    from experiments import m02_v2_language_identification as lid

    words = read(folder / "words.json")
    if not 1 <= len(words) <= 32:
        raise ValueError("Expected a bounded batch of 1–32 types")
    path = folder / "predictions.json"
    if action == "xlit":
        lid.fill_cache(words, path)
    elif action == "lid":
        rows = [(w, (), None) for w in words]
        lid.language_cache({"batch": {"words": rows}}, read(path), {}, folder / "language.json")
    else:
        raise ValueError("Unknown worker")


def infer(words, indic_python):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "words.json").write_text(json.dumps(words), encoding="utf8")
        for action, python in (
            ("xlit", PILOT / "env/Scripts/python.exe"),
            ("lid", indic_python or EXTERNAL / "indic-venv/Scripts/python.exe"),
        ):
            process = subprocess.run([str(python), "-B", "-m", "src.m02_evidence", action, tmp],
                                     cwd=ROOT, capture_output=True, timeout=240)
            if process.returncode:
                raise RuntimeError(f"M02 {action} worker failed: {process.stderr.decode(errors='replace')[-500:]}")
        return read(folder / "predictions.json"), read(folder / "language.json")


def evidence(words, budget=0, indic_python=None):
    """Read only model outputs, never reference labels or review decisions."""
    if type(budget) is not int or not 0 <= budget <= 32:
        raise ValueError("M02 new-token limit must be 0–32")
    if any(not re.fullmatch("[a-z]{2,32}", w) for w in words):
        raise ValueError("Expected normalized Roman tokens")
    predictions = {}
    for name in ("panel", "ud", "smoke"):
        batch = read(PILOT / (name + ".json"))
        if batch and (batch["top_k"], batch["margin"]) == (3, .1):
            predictions.update(batch["predictions"])
    predictions.update(read(VALIDATION / "neural.json").get("predictions", {}))
    predictions.update(read(VALIDATION / "6e-xlit.json"))
    language = read(VALIDATION / "6e-lid.json")
    hints = read(VALIDATION / "lid.json").get("labels", {}) | language.get("baseline", {})
    native = set(language.get("native", []))
    for w in words:
        entry = read(CACHE / ("token-" + w + ".json"))
        if entry:
            predictions[w] = entry["prediction"]
            hints[w] = entry["hint"]
            native.update(entry["native"])
    missing = [w for w in words if w not in predictions]
    batch = missing[:min(budget, max(0, len(words)-1))]
    if batch:
        new, lang = infer(batch, indic_python)
        CACHE.mkdir(parents=True, exist_ok=True)
        for w in batch:
            hits = [v for v, _ in new[w]["alternatives"] if v in lang["native"]]
            entry = dict(prediction=new[w], hint=lang["baseline"][w], native=hits)
            temp = CACHE / (uuid4().hex + ".tmp")
            temp.write_text(json.dumps(entry), encoding="utf8")
            temp.replace(CACHE / ("token-" + w + ".json"))
        predictions.update(new)
        hints.update(lang["baseline"])
        native.update(lang["native"])
    return ({w: predictions[w] for w in words if w in predictions}, hints, native, len(batch))


def serve(action):
    """One model load per worker. Each request contains at most 256 types."""
    from experiments import m02_v2_language_identification as lid

    if action == "auto-xl":
        model = lid.IndicXlitCPU(PILOT / "indicxlit-en-indic-v1.0.zip")
    else:
        import fasttext
        from src.metrics.indiclid_v5 import predict_segment

        def load(key):
            binary, = (EXTERNAL / "indiclid-v1" / key).rglob("*.bin")
            return fasttext.load_model(str(binary))

        ftr, ftn = load("ftr"), load("ftn")

        def predict(text, native):
            return predict_segment(ftr, text, "FTR")["predicted_language"]

    for line in sys.stdin:
        request = json.loads(line)
        if not 1 <= len(request) <= 256:
            raise ValueError("Invalid automatic batch")
        if action == "auto-xl":
            pilot = lid.Pilot(model, k=3, margin=.10, cap=256)
            response = {w: pilot.predict(w) for w in request}
        else:
            response = {w: dict(prediction=p, hint=lid.prior.token_class(w, predict),
                                native=[v for v, _ in p["alternatives"] if ftn.get_word_id(v) >= 0])
                        for w, p in request.items()}
        print(json.dumps(response, allow_nan=False), flush=True)


def automatic_evidence(words, batch_size, python, notify):
    predictions, hints, native, _ = evidence(words)
    pending = [w for w in words if w not in predictions or w not in hints]
    done = len(words) - len(pending)
    notify("Cached vocabulary", done, len(words))
    processes = {}
    with ExitStack() as stack:
        def request(action, executable, payload):
            if action not in processes:
                processes[action] = stack.enter_context(subprocess.Popen(
                    [str(executable), "-B", "-m", "src.m02_evidence", action],
                    cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf8"))
            proc = processes[action]
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{action} worker failed. Check local model files and Python environments. "
                                   "Completed vocabulary batches are saved.")
            response = json.loads(line)
            if set(response) != set(payload):
                raise ValueError("Worker returned different vocabulary")
            return response

        for i in range(0, len(pending), batch_size):
            batch = pending[i:i+batch_size]
            missing = [w for w in batch if w not in predictions]
            if missing:
                notify("IndicXlit · types", done, len(words))
                predictions.update(request("auto-xl", PILOT / "env/Scripts/python.exe", missing))
            notify("Token language · types", done, len(words))
            entries = request("auto-lid", python or EXTERNAL / "indic-venv/Scripts/python.exe",
                              {w: predictions[w] for w in batch})
            CACHE.mkdir(parents=True, exist_ok=True)
            for w, entry in entries.items():
                temp = CACHE / (uuid4().hex + ".tmp")
                temp.write_text(json.dumps(entry, allow_nan=False), encoding="utf8")
                temp.replace(CACHE / ("token-" + w + ".json"))
                hints[w] = entry["hint"]
                native.update(entry["native"])
            done += len(batch)
            notify("Checkpointed types", done, len(words))
    return predictions, hints, native, len(pending)


if __name__ == "__main__" and sys.argv[1].startswith("auto-"):
    serve(sys.argv[1])
elif __name__ == "__main__":
    worker(sys.argv[1], Path(sys.argv[2]))
