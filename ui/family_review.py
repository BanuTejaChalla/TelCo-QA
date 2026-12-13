"""Append-only local review revisions. Never edit an evaluation run."""
from copy import deepcopy
import json

import streamlit as st

from src.m02_v2 import digest, summarize


def family_review(folder, result):
    st.subheader("Experimental family review")
    st.caption("Each action updates this page and Overview. The original run stays unchanged. "
               "Download the current JSON for a portable copy.")
    history = folder.parent.parent / "m02_reviews" / folder.name
    revisions = sorted(history.glob("revision-*.json"))
    source = revisions[-1] if revisions else folder / "M02/family_review.json"
    try:
        packet = json.loads((folder / "M02/families.json").read_bytes())
        if digest(packet) != result["details"]["review_id"]:
            raise ValueError("Proposal fingerprint mismatch")
        review = json.loads(source.read_bytes())
        summary = summarize(packet, review)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        st.error(f"Cannot resume family review. {exc}")
        return

    prefix = f"families:{folder.name}:{len(revisions)}:"
    cols = st.columns(3)
    value = summary["agreement"]
    coverage = summary["occurrence_coverage"]
    cols[0].metric("Conditional agreement", "N/A" if value is None else f"{value:.2f}%")
    cols[1].metric("Roman occurrence coverage", "N/A" if coverage is None else f"{coverage:.1%}")
    cols[2].metric("Reviewed families", f'{summary["reviewed"]} / {summary["proposed_families"]}')
    st.caption(f'{summary["confirmed"]} confirmed · {summary["rejected"]} rejected · '
               f'{summary["deferred"]} deferred · {summary["pending"]} pending · '
               f'{summary["eligible_occurrences"]} of {summary["roman_occurrences"]} occurrences scored. '
               'This is not a dataset score. M02 remains unresolved in MQS.')
    st.download_button("Download current family review", json.dumps(review, indent=2),
                       "family_review.json", "application/json", key=prefix + "download")
    unresolved = [r for r in packet["relationships"] if r["state"] != "proposed"]
    with st.expander(f"Unresolved relationships ({len(unresolved)})"):
        st.caption("Tentative, withheld and abstained links never expand a confirmed family.")
        if unresolved:
            st.dataframe(unresolved, hide_index=True)
    families = {f["id"]: f for f in packet["families"]}
    if not families:
        st.info("No reviewable families. Check prediction coverage in the evaluation snapshot.")
        return
    decisions = review["decisions"]
    order = sorted(families, key=lambda fid: decisions[fid]["action"] != "pending")

    def title(fid):
        family = families[fid]
        return f'{decisions[fid]["action"]} · {" / ".join(family["members"])} · {family["occurrences"]} occurrences'

    selected = st.selectbox("Review family", order, format_func=title, key=prefix + "family")
    family = families[selected]
    st.write("Predicted Telugu form", family["canonical"])
    st.caption(f'{family["confidence"]} · {family["unresolved"]} adjacent unresolved links · '
               f'priority {family["priority"]:.1f}. Higher volume, uncertainty and disagreement come first. '
               'Model scores are uncalibrated.')
    for word in family["members"]:
        evidence = packet["members"][word]
        st.write(f'**{word}** × {evidence["count"]} · {evidence["language"]} · '
                 f'English Zipf {evidence["english_zipf"]:.2f} · phonetic key {evidence["phonetic"]}')
        for example in evidence["examples"]:
            st.text(f'#{example["record_id"]}  {example["text"]}')
        with st.expander("Model evidence · " + word):
            st.json({k: evidence[k] for k in ("language_counts", "native_matches", "prediction")})
    with st.expander("Supporting and adjacent links"):
        st.dataframe([r for r in packet["relationships"]
                      if r["a"] in family["members"] or r["b"] in family["members"]], hide_index=True)
    key = prefix + selected
    kept = st.multiselect("Keep spellings for confirmation", family["members"],
                          default=decisions[selected]["members"], key=key + "members")
    buttons = st.columns(3)
    for column, (action, label) in zip(buttons, [("confirm", "Confirm family"), ("reject", "Reject family"),
                                                ("defer", "Defer family")]):
        if column.button(label, key=key + action):
            updated = deepcopy(review)
            updated["decisions"][selected] = dict(action=action, members=kept)
            try:
                summarize(packet, updated)
                history.mkdir(parents=True, exist_ok=True)
                with (history / f"revision-{len(revisions)+1:08d}.json").open("x", encoding="utf8") as stream:
                    json.dump(updated, stream, allow_nan=False)
            except (ValueError, OSError) as exc:
                st.error(f"Review was not saved. {exc}")
                return
            st.rerun()
