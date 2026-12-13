import json
from pathlib import Path


def live_review(data, folder):
    """Overlay validated V2 progress in memory, without changing historical files."""
    result = data["results"].get("M02", {})
    if result.get("version") != "V2-6G" or not result.get("details", {}).get("review_id"):
        return data
    history = folder.parent.parent / "m02_reviews" / folder.name
    revisions = sorted(history.glob("revision-*.json"))
    if not revisions:
        return data
    from copy import deepcopy
    from src.m02_v2 import digest, summarize
    from src.engine import rescore_manifest

    packet = json.loads((folder / "M02/families.json").read_bytes())
    if digest(packet) != result["details"]["review_id"]:
        raise ValueError("Proposal fingerprint mismatch")
    review = json.loads(revisions[-1].read_bytes())
    summary = summarize(packet, review)
    view = deepcopy(data)
    r = view["results"]["M02"]
    r["details"].update(summary=summary, review_sha256=digest(review))
    r["coverage"].update({k: v for k, v in summary.items() if k not in ("agreement", "dataset_score")})
    r["measurements"]["conditional_agreement"].update(value=summary["agreement"],
                                                       denominator=summary["eligible_occurrences"])
    r["status"] = "pending_review" if summary["pending"] or summary["deferred"] else "evaluated"
    statuses = {m["status"] for m in view["results"].values()}
    view["status"] = "complete" if statuses == {"evaluated"} else "partial" if len(statuses)>1 else statuses.pop()
    view["live_revision"] = len(revisions)
    saved = view.get("master_score")
    if saved and saved.get("profile") and saved.get("mode") == "exploratory":
        view["master_score"] = rescore_manifest(view, saved["profile"])
    return view


def discover_runs(root: Path):
    runs, errors = {}, []
    for path in sorted(root.glob('*/manifest.json')):
        try:
            data = json.loads(path.read_text(encoding='utf-8-sig'))
            if not isinstance(data, dict) or data.get('schema_version') != 1:
                raise ValueError('Unsupported manifest schema')
            if not isinstance(data.get('dataset'), dict) or not isinstance(data.get('results'), dict):
                raise ValueError('Missing dataset or results object')
            if any(not isinstance(r, dict) for r in data['results'].values()):
                raise ValueError('Invalid metric result')
            runs[path.parent.name] = data
        except (OSError, ValueError) as exc:
            errors.append(f'{path.parent.name}: {exc}')
    return dict(sorted(runs.items(), key=lambda item: str(item[1].get('started', '')), reverse=True)), errors
