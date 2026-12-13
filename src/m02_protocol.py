"""Exploratory evidence requirements shared by automatic evaluation and MQS replay."""
from math import isclose

AUTO = "auto-7"
POPULATION = "supported automatic family occurrences"
POLICY = dict(id="exploratory-7.1", min_family_occurrences=5, min_families=2,
              min_roman_coverage=0.10, require_complete_predictions=True, allow_overflow=False,
              support="Telugu complete-link cores, matching accepted anchors, no disputed positive edges")


def limitations(c):
    reasons = []
    if c["supported_families"] < POLICY["min_families"]:
        reasons.append("Below the strict benchmark of two supported families with five occurrences each.")
    if not c["roman_occurrences"] or c["eligible_occurrences"] < POLICY["min_roman_coverage"] * c["roman_occurrences"]:
        reasons.append("Supported families cover less than 10% of sampled Roman occurrences.")
    if c["predicted_types"] != c["selected_types"]:
        reasons.append("Incomplete vocabulary predictions.")
    if c["overflow"]:
        reasons.append("Candidate retrieval skipped oversized postings.")
    return reasons


def validate(result, *, strict=True):
    """Separate evidence integrity from strict eligibility for historical replay."""
    c, details = result["coverage"], result["details"]
    if details.get("evidence_protocol") != POLICY:
        raise ValueError("Unknown automatic M02 evidence protocol")
    for key in ("supported_families", "roman_occurrences", "eligible_occurrences",
                "selected_types", "predicted_types", "overflow"):
        if type(c.get(key)) is not int or c[key] < 0:
            raise ValueError("Invalid automatic M02 evidence counts")
    reasons = limitations(c)
    if strict and reasons:
        raise ValueError(" ".join(reasons))
    if not c["eligible_occurrences"]:
        raise ValueError("No numerical M02 agreement from supported families")
    if c["predicted_types"] > c["selected_types"]:
        raise ValueError("Invalid M02 prediction counts")
    counts = details["family_counts"]
    if len(counts) != c["supported_families"] or sum(map(len, counts)) > c["selected_types"]:
        raise ValueError("Inconsistent automatic family count")
    weighted = 0
    total = 0
    for group in counts:
        if len(group) < 2 or any(type(n) is not int or n < 1 for n in group):
            raise ValueError("Invalid automatic spelling evidence")
        n = sum(group)
        if n < POLICY["min_family_occurrences"]:
            raise ValueError("Insufficient family support")
        weighted += sum(k*(k-1) for k in group)/(n-1)
        total += n
    if (total != c["eligible_occurrences"] or not 0 < total <= c["roman_occurrences"]
            or not isclose(c["occurrence_coverage"], total / c["roman_occurrences"])):
        raise ValueError("Inconsistent automatic M02 coverage")
    return total, 100 * weighted / total
