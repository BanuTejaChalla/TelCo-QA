"""Streamlit controls over saved MQS evidence. No metric execution here."""
from copy import deepcopy
import json

import streamlit as st

from src.engine import rescore_manifest
from src.master_score import DEFAULT_WEIGHTS, freeze_profile


def _reset(prefix):
    for code, value in DEFAULT_WEIGHTS.items():
        st.session_state[prefix + code] = float(value)


def _domain_controls(prefix, categories, source, previous, research=False):
    # A saved exploratory profile can contain an unresolved objective. Never
    # pass malformed defaults into Streamlit's bounded numeric widgets.
    reference = previous.get("reference", {}) if isinstance(previous, dict) else None
    if (not isinstance(reference, dict)
            or any(type(v) not in (float, int) or not 0 <= v <= 1 for v in reference.values())
            or ("minimum" in previous and (type(previous["minimum"]) not in (float, int)
                                           or not 0 < previous["minimum"] <= 1))
            or (previous and previous.get("source") != source)
            or ("target" in previous and "reference" in previous)):
        st.warning("Invalid saved M05 objective for this label source. Select a new objective "
                   "and enter percentages between 0 and 100. The original assessment is unchanged.")
        previous = {}
    general, target = "General-purpose dataset", "Target-domain dataset"
    choice = st.selectbox("M05 scoring objective", ["Not configured", general, target],
                          index=1 if "reference" in previous else 2 if "target" in previous else 0,
                          key=prefix + "objective")
    if choice == "Not configured":
        st.caption("M05 statistics remain available. Its scoring weight stays unresolved.")
        return {}
    if not categories or source not in ("existing", "yama"):
        st.warning("A recorded label source and domain taxonomy are required for M05.")
        return {}
    st.caption(f"Source · {source}   |   Available categories · " + ", ".join(categories))
    domain = {"source": source}
    if choice == target:
        prior = previous.get("target")
        name = st.selectbox("Scoring target", categories, key=prefix + "target",
                            index=categories.index(prior) if prior in categories else None)
        minimum = st.number_input("Minimum target share (%)", min_value=0., max_value=100.,
                                  value=previous["minimum"] * 100.0 if "minimum" in previous else None,
                                  key=prefix + "minimum", format="%.4f")
        if not name or not minimum:
            st.info("Select a target and enter a minimum above 0% and at most 100%.")
            return {}
        domain.update(target=name, minimum=minimum / 100)
    else:
        reference = previous.get("reference", {})
        method = st.radio("Reference design", ["Uniform", "Custom"], horizontal=True,
                          index=1 if reference else None, key=prefix + "design")
        if method is None:
            st.info("Choose a design explicitly. Equal coverage is only one possible objective.")
            return {}
        if method == "Uniform":
            domain["reference"] = dict.fromkeys(categories, 1 / len(categories))
            st.caption(f"Equal allocation · {100 / len(categories):.4f}% per category")
            if not research:
                st.caption("Exploratory uniform reference. Equal representation is a design choice, not universal quality.")
        else:
            # Keep a saved reference's unobserved mass and any explicit label mapping.
            if previous.get("mapping"):
                domain["mapping"] = previous["mapping"]
                st.write("Saved label mapping", domain["mapping"])
            labels = list(reference) or categories
            cols = st.columns(min(3, len(labels)))
            values = {}
            for i, name in enumerate(labels):
                values[name] = cols[i % len(cols)].number_input(
                    f"{name} (%)", min_value=0., max_value=100., format="%.6f",
                    value=reference[name] * 100.0 if name in reference else None,
                    key=prefix + "ref:" + name)
            if any(v is None for v in values.values()):
                st.info("Enter a percentage for each category, including explicit zeros.")
            else:
                domain["reference"] = {name: v / 100 for name, v in values.items()}
                st.caption(f"Reference total · {sum(values.values()):.6f}% · must equal 100%")
        provenance = "Exploratory uniform allocation across the selected taxonomy" if method == "Uniform" and not research else ""
        domain["provenance"] = st.text_input(
            "Reference provenance", previous.get("provenance", provenance), key=prefix + "provenance",
            help="Identify an independent source or a study design decided before evaluation.").strip()
    if previous.get("taxonomy_version"):
        domain["taxonomy_version"] = previous["taxonomy_version"]
    return domain


def settings_editor(prefix, categories, source, *, seed=None, research=False, allow_na=True):
    settings = deepcopy(seed or {})
    initial = settings.get("weights", DEFAULT_WEIGHTS)
    st.caption("Relative weights normalize automatically. Zero disables a dimension. "
               "Missing evidence retains its share.")
    cols = st.columns(5)
    weights = {code: col.number_input(code, min_value=0., value=float(initial[code]),
                                      step=1., key=prefix + code)
               for col, code in zip(cols, DEFAULT_WEIGHTS)}
    st.button("Reset weights to defaults", key=prefix + "reset", on_click=_reset, args=(prefix,))
    settings["weights"] = weights
    if not any(weights.values()):
        st.error("At least one metric must have positive weight.")
        return None
    settings["purpose"] = st.text_input("Intended use", settings.get("purpose", ""),
                                        key=prefix + "purpose").strip()
    if research:
        settings["review_policy"] = st.text_input("Review policy", key=prefix + "policy").strip()
    if weights["M05"]:
        settings["domain"] = _domain_controls(prefix, categories, source, settings.get("domain", {}), research)
        if (not research and not settings["purpose"] and "reference" in settings["domain"]
                and st.session_state.get(prefix + "design") == "Uniform"):
            settings["purpose"] = "Exploratory equal domain representation"
        if "reference" in settings["domain"] and not settings["purpose"]:
            st.warning("Describe the intended use before applying a reference distribution.")
            return None
    else:
        settings["domain"] = {}
    exclusions = settings.setdefault("exclusions", {})
    prior = exclusions.get("M04", {})
    if weights["M04"] and (allow_na or prior):
        if st.checkbox("Annotation-free task · M04 is inapplicable", value=bool(prior),
                       key=prefix + "na"):
            reason = st.text_input("Exclusion justification", prior.get("reason", ""),
                                   key=prefix + "reason").strip()
            evidence = st.text_input("Supporting evidence", prior.get("evidence", ""),
                                     key=prefix + "evidence").strip()
            if not reason or not evidence:
                st.error("Both justification and supporting evidence are required for M04.")
                return None
            exclusions["M04"] = dict(reason=reason, evidence=evidence)
        else:
            exclusions.pop("M04", None)
    if all(not w or code in exclusions for code, w in weights.items()):
        st.error("At least one applicable metric must have positive weight.")
        return None
    if research and weights["M05"] and not settings["domain"]:
        st.info("Configure M05 before freezing, or explicitly set its weight to zero.")
        return None
    return settings


def research_profile(prefix, categories, source, sampling, metadata, allow_na):
    """Return (profile, invalid). Freeze the chosen protocol before evaluate is called."""
    if not st.checkbox("Use a frozen research profile", key=prefix + "research"):
        st.caption("Exploratory mode · provisional MQS. Available automatic M02 agreement contributes even at low coverage.")
        settings = settings_editor(prefix, categories, source, allow_na=allow_na)
        if settings is None:
            return None, True
        settings.update(sampling_plan=sampling, metadata=metadata)
        if settings["domain"]:
            from src.master_score import _objective
            try:
                _objective(settings["domain"])
            except ValueError as exc:
                st.error(str(exc))
                return None, True
        return settings, False
    st.caption("Research mode · freeze before running. Automatic M02 stays unresolved. Use reviewed V1 for research.")
    settings = settings_editor(prefix, categories, source, research=True, allow_na=allow_na)
    if settings is None:
        return None, True
    settings.update(sampling_plan=sampling, metadata=metadata)
    try:
        frozen = freeze_profile(settings)
    except ValueError as exc:
        st.warning(str(exc))
        return None, True
    st.download_button("Download canonical profile", frozen.canonical, "research-profile.json",
                       "application/json", key=prefix + "archive")
    return frozen, False


def _format(value, spec=".2f"):
    return "—" if value is None else format(value, spec)


def _display(score, names):
    state = score["state"]
    profile = score.get("profile", {})
    components = score.get("components", {})
    cards = st.columns([2, 1, 1, 1])
    if state == "partial":
        low, high = score["completion_range"]
        cards[0].metric("Completion range / 100", f"{low:.2f} – {high:.2f}")
        st.caption("Bounds hold known contributions fixed. No full MQS is available.")
    else:
        cards[0].metric("Master Quality Score / 100", _format(score.get("mqs")))
    cards[1].metric("Score state", state.title())
    cards[2].metric("Weight coverage", _format(score.get("weight_coverage"), ".1%"))
    cards[3].metric("Unresolved weight", _format(score.get("unresolved_weight"), ".1%"))
    st.caption(f"{score.get('mode', 'Unknown').title()} · Rubric {profile.get('rubric_version', '—')} · "
               f"Known points {_format(score.get('known_points'))} · Fit to the configured task")
    if score.get("reason"):
        st.warning(score["reason"])
    if score.get("unresolved"):
        st.warning("Unresolved components · " + ", ".join(score["unresolved"]))
        if "M05" in score["unresolved"] and not profile.get("domain"):
            st.caption("M05 needs an explicit reference or a target with a minimum share. "
                       "Domain statistics alone do not establish an objective.")
    if score.get("conflicting_exclusions"):
        st.warning("Exclusions rejected for " + ", ".join(score["conflicting_exclusions"]))
    auto = components.get("M02", {})
    if auto.get("version") == "auto-7" and auto.get("status") == "evaluated":
        c = auto.get("coverage", {})
        st.caption(f"Automatic M02 · {_format(c.get('occurrence_coverage'), '.2%')} Roman occurrence coverage "
                   f"({c.get('eligible_occurrences')} / {c.get('roman_occurrences')}) · "
                   f"{c.get('sample_rows')} / {c.get('input_rows')} rows · "
                   f"{c.get('unresolved_relationships', 0):,} unresolved links · "
                   f"{c.get('overflow', 0):,} oversized postings skipped")
        if auto.get("score") is not None:
            st.caption("Agreement describes supported families only. It cannot establish dataset-wide consistency.")
    rows = []
    for code, c in components.items():
        excluded = code in profile.get("exclusions", {}) and code not in score["applicable"]
        rows.append({"Dimension": f"{code} · {names[code]}",
                     "Score": "N/A" if excluded else _format(c["score"]),
                     "Configured": float(profile["weights"][code]), "Effective": _format(c["effective_weight"], ".2%"),
                     "Points": c["contribution"], "Evidence": c.get("reason") or ", ".join(c["flags"])
                     or c["status"]})
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch", column_config={
            "Points": st.column_config.ProgressColumn("Points", min_value=0, max_value=100, format="%.2f")})
    m05 = components.get("M05", {})
    if "target_share" in m05:
        a, b = st.columns(2)
        a.metric("Observed target share", f"{m05['target_share']:.2f}%")
        b.metric("Target attainment / 100", _format(m05["score"]))
    for code, component in components.items():
        if component.get("reason") and component["reason"] != "Disabled":
            st.caption(f"{code} · {component['reason']}")
        if component["flags"]:
            st.warning(f"{code} · " + " · ".join(component["flags"]))
    st.caption("Compare only matching objectives, weights and evidence protocols. "
               "Default weights express design priorities. Sampling can limit representativeness.")


def download_score(score, run_id, key):
    st.download_button("Download MQS assessment (JSON)",
                       json.dumps(score, ensure_ascii=False, indent=2, allow_nan=False),
                       file_name=f"{run_id}-mqs-{score.get('mode', 'assessment')}.json",
                       mime="application/json", key=key)


def score_panel(manifest, names):
    run_id = manifest.get("run_id", "historical")
    prefix = f"mqs:{run_id}:"
    saved = manifest.get("master_score")
    st.subheader("Master Quality Score")
    legacy_auto = (saved and saved.get("mode") == "exploratory" and not saved.get("scoring_policy")
                   and manifest["results"].get("M02", {}).get("version") == "auto-7")
    explore = not saved or st.radio("Assessment", ["Saved assessment", "Explore a copy"],
                                    index=1 if legacy_auto else 0,
                                    horizontal=True, key=prefix + "view") == "Explore a copy"
    if legacy_auto and explore:
        st.caption("Rescored from saved evidence under the current exploratory policy. Original assessment unchanged.")
    summary = st.container(border=True)
    if explore:
        details = manifest["results"].get("M05", {}).get("details", {})
        m04 = manifest["results"].get("M04", {})
        with st.expander("Configure exploratory scoring"):
            st.caption("Changes use this run’s saved evidence only. Original reports remain unchanged.")
            seed = st.session_state.get(prefix + "draft", (saved or {}).get("profile"))
            settings = settings_editor(prefix, details.get("domains", []), details.get("label_source"),
                                       seed=seed, allow_na=m04.get("status") in (None, "not_applicable"))
        if settings is None:
            st.session_state.pop(prefix + "assessment", None)
            return
        score = rescore_manifest(manifest, settings)
        domain_result = score.get("components", {}).get("M05", {})
        if settings.get("domain") and domain_result.get("reason"):
            st.warning("M05 cannot be scored · " + domain_result["reason"])
        if score.get("profile"):
            st.session_state[prefix + "draft"] = settings
    else:
        score = saved
    st.session_state[prefix + "assessment"] = score
    with summary:
        _display(score, names)
    with st.expander("Scoring profile and evidence"):
        st.json(score, expanded=False)
    download_score(score, run_id, prefix + "download")
