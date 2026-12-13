"""Read-only MQS v0.1 aggregation of TelCo-QA engine manifests.

See docs/MASTER_SCORE_SPECIFICATION.md for scope and comparison restrictions.
For interactive use call score_manifest(manifest, settings) on each change.
For research archive freeze_profile(settings).canonical before seeing results.
Example settings (illustrative only)::

    {"purpose": "Sports corpus", "sampling_plan": "All rows",
     "review_policy": "All candidate pairs",
     "domain": {"source": "yama", "target": "sports", "minimum": 0.8},
     "evidence": {"M01": {"require_full": True}, "M02": {"min_denominator": 50}}}

Alternatively supply domain.source, domain.reference (label to proportion),
domain.provenance and an optional domain.mapping (source to reference label).
Declare every category, even those assigned zero reference mass. The caller
must verify reference independence, exclusion evidence and registration timing.
Use exclusions[code] = {"reason": ..., "evidence": ...} for genuine exclusions.
Minimum denominators use identified letters, eligible occurrences, nonblank
records, annotation columns and primary labels respectively. Save extra study
metadata under metadata. Settings and results are detached from input data.

Compare only compatible profiles, versions, label sources and sampling plans.
The profile hash alone cannot establish comparability. Partial bounds hold
available contributions fixed. No confidence intervals or accuracy claims.
"""
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from . import m02_protocol

DEFAULT_WEIGHTS = json.loads(
    (Path(__file__).resolve().parents[1] / "config/metric_weights.json").read_text(encoding="utf8")
)
VERSIONS = {"M01": "V5", "M02": "7c40028", "M03": "V1", "M04": "02aface", "M05": "3.1B"}
IDENTITY = {
    "M02": ("consistency", "eligible_occurrences", "eligible reviewed occurrences"),
    "M03": ("naturalness", "evaluated_rows", "nonblank records"),
    "M04": ("availability", "columns", "annotation columns"),
}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _text(x):
    return isinstance(x, str) and bool(x.strip())


def _count(obj, key, minimum=0):
    n = obj.get(key)
    _require(type(n) is int and n >= minimum, f"Missing or invalid {key}")
    return n


def _percent(result, name, denominator, population):
    m = result["measurements"][name]
    _require(m["unit"] == "percent" and m["population"] == population
             and _count(m, "denominator", 1) == denominator, f"Inconsistent {name} population")
    value = m["value"]
    _require(_number(value) and 0 <= value <= 100, f"Invalid {name}")
    return value


@dataclass(frozen=True)
class FrozenProfile:
    """Canonical JSON snapshot. Its digest identifies settings, not time of registration."""
    canonical: str


def _profile(settings):
    p = {"rubric_version": "0.1", "weights": dict(DEFAULT_WEIGHTS),
         "exclusions": {}, "evidence": {}, "domain": {}, **deepcopy(settings)}
    _require(p.keys() <= {"rubric_version", "weights", "exclusions", "evidence", "domain",
                          "purpose", "sampling_plan", "review_policy", "metadata"},
             "Unknown profile setting")
    _require(p["rubric_version"] == "0.1", "Unsupported rubric version")
    weights = p["weights"]
    _require(weights.keys() == VERSIONS.keys() and
             all(_number(w) and w >= 0 for w in weights.values())
             and 0 < sum(weights.values()) < math.inf, "Provide five finite nonnegative weights with positive sum")
    for code, record in p["exclusions"].items():
        _require(code in weights and _text(record.get("reason")) and _text(record.get("evidence")),
                 f"{code} exclusion requires a reason and supporting evidence")
    for code, rule in p["evidence"].items():
        _require(code in weights and rule.keys() <= {"min_denominator", "require_full"},
                 f"Unknown evidence rule for {code}")
        if "min_denominator" in rule:
            _count(rule, "min_denominator", 1)
        _require(type(rule.get("require_full", False)) is bool, "require_full must be boolean")
    return p


def _canonical(p):
    return json.dumps(p, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def freeze_profile(settings):
    """Freeze before evaluation. Archive the canonical string with the research plan."""
    p = _profile(settings)
    for key in ("purpose", "sampling_plan", "review_policy"):
        _require(_text(p.get(key)), f"Missing {key} for frozen profile")
    if p["weights"]["M05"] and "M05" not in p["exclusions"]:
        _objective(p["domain"])
    return FrozenProfile(_canonical(p))


def _objective(d):
    _require(d.keys() <= {"source", "reference", "provenance", "mapping", "target", "minimum",
                          "taxonomy_version"}, "Unknown domain setting")
    _require(d.get("source") in ("existing", "yama"), "Declare M05 source")
    if "reference" in d:
        q = d["reference"]
        _require("target" not in d and "minimum" not in d and _text(d.get("provenance")),
                 "Specify one objective and independent reference provenance")
        _require(q and all(_text(k) and _number(v) and 0 <= v <= 1 for k, v in q.items())
                 and math.isclose(math.fsum(q.values()), 1, rel_tol=0, abs_tol=1e-12),
                 "Invalid reference proportions")
        _require(all(_text(k) and v in q for k, v in d.get("mapping", {}).items()),
                 "Invalid taxonomy mapping")
    else:
        tau = d.get("minimum")
        _require(_text(d.get("target")) and _number(tau) and 0 < tau <= 1 and not d.get("mapping"),
                 "Supply a target and explicit minimum in (0, 1]")


def _language(r, out):
    cov = r["coverage"]
    dist = r["details"]["language_segment_character_distribution"]
    counts = {label: _count(entry, "alphabetic_character_count") for label, entry in dist.items()}
    total = _count(cov, "segment_letters", 1)
    _require(sum(counts.values()) == total, "Inconsistent segment letter total")
    unknown = counts.get("Unknown", 0)
    known = total - unknown
    te = counts.get("Telugu", 0) + counts.get("English", 0)
    low, high = 100 * te / total, 100 * (te + unknown) / total
    out.update(language_counts=counts, unknown_letters=unknown, identified_letters=known,
               identified_fraction=known / total, raw_share=low, language_bounds=[low, high])
    if unknown:
        out["flags"].append("Unidentified segment letters")
    confidence = r["measurements"].get("mean_confidence_of_accepted_model_segments", {}).get("value")
    if r["details"].get("outside_unit_interval") or (_number(confidence) and not 0 <= confidence <= 1):
        out["flags"].append("Raw model confidence outside [0,1]")
    alphabetic = _count(cov, "alphabetic", 1)
    characters = _count(cov, "characters", 1)
    _require(total <= alphabetic <= characters, "Inconsistent character counts")
    script = _percent(r, "latin_plus_telugu_character_share_pct", alphabetic, "alphabetic characters")
    valid = _percent(r, "unicode_text_validity_pct", characters, "characters")

    def composite(language):
        return math.cbrt(language * script * valid)

    out["score_bounds"] = [composite(low), composite(high)]
    _require(known > 0, "No identified letters")
    out["conditional_language_fit"] = 100 * te / known
    return composite(out["conditional_language_fit"]), known


def _domain(r, d, out):
    _objective(d)
    details, cov = r["details"], r["coverage"]
    _require(details["label_source"] == cov["label_source"] == d["source"], "Label source mismatch")
    n = _count(cov, "primary_rows", 1)
    missing = _count(cov, "missing_labels")
    population = cov["input_rows"]
    if d["source"] == "yama":
        population = _count(cov, "sample_rows", 1)
        _require(_count(cov, "successful_predictions") == n, "Inconsistent Yama successes")
        _require(_count(cov, "unsampled_rows") == cov["input_rows"] - population and
                 n <= _count(cov, "attempted_rows") <= population, "Inconsistent Yama sample")
    _require(n + missing == population and cov["evaluated_rows"] == n, "Inconsistent label coverage")
    if missing:
        out["flags"].append("Missing domain labels or unsuccessful predictions")
    counts = {}
    for row in details["distribution"]:
        name = row["domain"]
        _require(_text(name) and name not in counts, "Invalid or duplicate category")
        counts[name] = _count(row, "record_count")
    _require(sum(counts.values()) == n and set(counts) == set(details["domains"]),
             "Inconsistent distribution or taxonomy")
    out["domain_counts"] = counts
    if "reference" not in d:
        t = d["target"]
        _require(t in counts, "Target outside available taxonomy")
        out["target_share"] = 100 * counts[t] / n
        return 100 * min(1, (counts[t] / n) / d["minimum"]), n

    q = d["reference"]
    aligned = dict.fromkeys(q, 0)
    for name, count in counts.items():
        key = d.get("mapping", {}).get(name, name)
        _require(key in q, f"Unmapped category {name!r}")
        aligned[key] += count
    out["aligned_counts"] = aligned
    return 100 * math.fsum(min(aligned[k] / n, q[k]) for k in q), n


def _component(code, r, p, out, rows):
    cov = r["coverage"]
    if code == "M02" and r.get("version") == "V2-6G":
        raise ValueError("Experimental family agreement is conditional. M02 remains unresolved.")
    if code == "M02" and (r["status"] == "pending_review" or cov.get("pending_pairs")):
        raise ValueError("Pending candidate reviews")
    _require(r["status"] == "evaluated", r["status"])
    auto = code == "M02" and r["version"] == m02_protocol.AUTO
    _require(auto or r["version"] == VERSIONS[code], "Unsupported metric version")
    _require(_count(cov, "input_rows", 1) == rows, "Input row count mismatch")
    if auto or code == "M01" or (code == "M05" and cov.get("label_source") == "yama"):
        sample = _count(cov, "sample_rows", 1)
        _require(sample <= rows, "Invalid sample size")
        if sample < rows:
            out["flags"].append("Sampled")
    if auto:
        _require(cov["evaluated_rows"] == sample, "Inconsistent M02 sample")
        n, expected = m02_protocol.validate(r, strict=False)
        score = _percent(r, "conditional_agreement", n, m02_protocol.POPULATION)
        _require(math.isclose(score, expected), "Inconsistent conditional agreement")
        out["flags"].append("Automatic M02 · exploratory conditional estimate only")
        out["flags"].extend(m02_protocol.limitations(cov))
    elif code == "M01":
        _require(cov["evaluated_rows"] == sample, "Inconsistent M01 sample")
        score, n = _language(r, out)
    elif code == "M05":
        score, n = _domain(r, p["domain"], out)
    else:
        if code == "M02":
            _require(_count(cov, "pending_pairs") == 0 and
                     _count(cov, "reviewed_pairs", 1) == _count(cov, "candidate_pairs", 1),
                     "Incomplete review evidence")
        if code == "M03":
            _require(_count(cov, "evaluated_rows") + _count(cov, "empty_rows") == rows,
                     "Inconsistent nonblank population")
        if code == "M04":
            _require(cov["evaluated_rows"] == rows, "Inconsistent annotation population")
        name, key, population = IDENTITY[code]
        n = _count(cov, key, 1)
        score = _percent(r, name, n, population)
    out["denominator"] = n
    rule = p["evidence"].get(code, {})
    _require(n >= rule.get("min_denominator", 1), "Below minimum denominator")
    _require(not (rule.get("require_full") and out["flags"]), "Full evidence required")
    _require(_number(score) and 0 <= score <= 100, "Invalid component score")
    return score


_EVIDENCE_ERRORS = (ValueError, KeyError, TypeError, AttributeError, OverflowError)


def score_manifest(manifest, profile=None):
    """Return a detached JSON-compatible assessment without running metrics or writing files.

    Pass ordinary settings for exploratory rescoring or freeze_profile(settings)
    for a research evaluation. Weight coverage and unresolved weight are fractions.
    """
    frozen = isinstance(profile, FrozenProfile)
    report = dict(state="unavailable", mqs=None, known_points=None, weight_coverage=None,
                  unresolved_weight=None, completion_range=None, components={},
                  mode="frozen" if frozen else "exploratory", run_id=manifest.get("run_id"),
                  scoring_policy="research-frozen-v1" if frozen else "exploratory-conditional-v1",
                  dataset=deepcopy(manifest.get("dataset")), config=deepcopy(manifest.get("config")),
                  runtime=deepcopy(manifest.get("runtime")),
                  specification="docs/MASTER_SCORE_SPECIFICATION.md")
    try:
        if frozen:
            p = json.loads(profile.canonical)
            _require(freeze_profile(p) == profile, "Invalid frozen profile")
        else:
            p = _profile({} if profile is None else profile)
        canonical = _canonical(p)
        report.update(profile=p, profile_id=sha256(canonical.encode()).hexdigest())
        rows = _count(manifest["dataset"], "rows", 1)
        results = manifest["results"]
        # A declared exclusion cannot convert observed execution trouble into N/A.
        excluded = set(p["exclusions"])
        for code in p["exclusions"]:
            result = results.get(code) or {}
            if (result.get("status") in {"pending_review", "blocked", "failed"}
                    or (code == "M02" and (result.get("version") in ("V2-6G", m02_protocol.AUTO)
                                           or result.get("coverage", {}).get("pending_pairs")))):
                excluded.remove(code)
        report["conflicting_exclusions"] = sorted(set(p["exclusions"]) - excluded)
        active = [c for c, w in p["weights"].items() if w and c not in excluded]
        report["applicable"] = active
        total = math.fsum(p["weights"][c] for c in active)
        _require(total > 0, "No applicable positive weight")
    except _EVIDENCE_ERRORS as exc:
        report["reason"] = str(exc)
        return report

    usable = []
    components = report["components"]
    for code, weight in p["weights"].items():
        r = results.get(code) or {}
        details = r.get("details", {})
        out = components[code] = dict(
            status=r.get("status", "omitted"), version=r.get("version"), score=None,
            effective_weight=weight / total if code in active else 0, contribution=None,
            flags=[], coverage=deepcopy(r.get("coverage", {})), warnings=list(r.get("warnings", [])),
            measurements=deepcopy(r.get("measurements", {})),
            provenance={k: deepcopy(details[k]) for k in (
                "model", "snapshot", "weights_sha256", "runtime", "review_id", "review_sha256",
                "annotation_columns", "label_source", "domain_column", "domains", "limitations",
                "outside_unit_interval", "evidence_protocol", "family_counts") if k in details})
        if code == "M02":
            out["provenance"]["method"] = r.get("method", r.get("version"))
            if r.get("version") == VERSIONS["M02"]:
                out["provenance"].setdefault("evidence_protocol", "V1 reviewed pair entropy")
        if code not in active:
            out["reason"] = "Disabled" if not weight else p["exclusions"][code]["reason"]
            continue
        try:
            _require(bool(r), "Omitted from evaluation")
            _require(not (frozen and code == "M02" and r.get("version") == m02_protocol.AUTO),
                     "Automatic M02 is exploratory only. Frozen research requires reviewed evidence.")
            value = _component(code, r, p, out, rows)
        except _EVIDENCE_ERRORS as exc:
            out["reason"] = str(exc)
            continue
        usable.append(code)
        out.update(score=value, contribution=value * out["effective_weight"])

    unresolved = [c for c in active if c not in usable]
    missing = math.fsum(p["weights"][c] for c in unresolved) / total
    known = math.fsum(components[c]["contribution"] for c in usable)
    report.update(known_points=known, weight_coverage=math.fsum(p["weights"][c] for c in usable) / total,
                  unresolved_weight=missing, unresolved=unresolved)
    if not usable:
        report["reason"] = "No usable positive-weight evidence"
    elif unresolved:
        report.update(state="partial", completion_range=[known, known + 100 * missing])
    else:
        provisional = not frozen or any(components[c]["flags"] for c in usable)
        report.update(state="provisional" if provisional else "complete", mqs=known)
    return report
