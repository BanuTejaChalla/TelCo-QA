"""Yama-Indic prompts and distribution methodology from Metric5 cell 2 at 95bd4b4."""
import json
import re

import numpy as np
import pandas as pd

YAMA_DOMAINS = {
    "telecommunications": (
        "Mobile networks, telecom operators, SIM cards, recharge, "
        "mobile data, internet connectivity, or telecom customer service."
    ),
    "technology": (
        "Technology, software, computers, apps, gadgets, or digital tools "
        "not primarily about telecom service."
    ),
    "entertainment": (
        "Movies, music, television, celebrities, or entertainment."
    ),
    "education": (
        "Schools, colleges, exams, learning, or academic matters."
    ),
    "healthcare": (
        "Health, illness, hospitals, doctors, or medical care."
    ),
    "finance_business": (
        "Money, banking, business, jobs, or commerce."
    ),
    "sports": (
        "Sports, games, teams, or athletes."
    ),
    "food": (
        "Food, cooking, restaurants, or eating."
    ),
    "travel": (
        "Travel, transport, tourism, or places to visit."
    ),
    "social_issues": (
        "Social, family, community, or public issues."
    ),
    "general": (
        "General everyday conversations, greetings, casual discussions, "
        "personal expressions, common statements, and miscellaneous "
        "topics that do not clearly belong to another specific domain."
    ),
    "other": (
        "Text that is unclear, unrelated, or does not fit any of the "
        "available domain categories."
    ),
}

def make_domain_key(label, used_keys):

    key = re.sub(
        r"[^a-zA-Z0-9]+",
        "_",
        str(label).strip().lower()
    ).strip("_")

    if not key:
        key = "domain"

    original_key = key
    counter = 2

    while key in used_keys:
        key = f"{original_key}_{counter}"
        counter += 1

    used_keys.add(key)
    return key



def question(existing_domains):
    labelled_mode = bool(existing_domains)
    if labelled_mode:

        # Yama uses the actual existing domain categories.
        # This enables a direct prediction-to-label comparison.

        yama_key_to_label = {}
        criteria = {}
        used_keys = set()

        for label in existing_domains:

            key = make_domain_key(label, used_keys)

            yama_key_to_label[key] = label

            criteria[key] = (
                f"The main subject or topic is {label}. "
                f"Choose this category when the Telugu-English text "
                f"primarily discusses or relates to {label}."
            )

        # Add an outside-category option if the original taxonomy
        # does not already contain an Other category.

        has_other = any(
            str(label).strip().lower() == "other"
            for label in existing_domains
        )

        if not has_other:
            other_key = make_domain_key("other", used_keys)
            yama_key_to_label[other_key] = None
            criteria[other_key] = (
                "The text does not belong to any of the supplied "
                "existing domain categories."
            )

        domain_question = {
            "domain": {
                "type": "choice",
                "instructions": (
                    "What is this Telugu-English code-mixed text mainly about? "
                    "Choose the best matching category from the provided "
                    "domain labels. Use the outside-category option only "
                    "when none of the provided categories fits."
                ),
                "criteria": criteria,
            }
        }

    else:

        # Unlabelled datasets use the fixed, tested Yama taxonomy.

        yama_key_to_label = {
            key: key for key in YAMA_DOMAINS
        }

        domain_question = {
            "domain": {
                "type": "choice",
                "instructions": (
                    "What is this Telugu-English code-mixed text mainly about?"
                ),
                "criteria": YAMA_DOMAINS,
            }
        }
    return domain_question, yama_key_to_label


def predict(frame, agent, prompt, mapping):
    """Match the notebook's 64-row batches, single-call fallback and status rules."""
    rows = [{"record_id": i + 1, "prediction_status": "empty_text",
             "yama_domain": None, "yama_confidence": None, "yama_probabilities": None,
             "yama_domain_label": None} for i in range(len(frame))]
    fallback_batches = 0
    for start in range(0, len(frame), 64):
        ids = [i for i in range(start, min(start + 64, len(frame)))
               if pd.notna(frame.iloc[i]) and str(frame.iloc[i]).strip()]
        if not ids:
            continue
        texts = [str(frame.iloc[i]) for i in ids]
        try:
            batch = agent.predict_batch(texts, prompt, batch_size=64)
            if len(batch) != len(ids):
                raise ValueError("Batch response count mismatch")
        except Exception:
            batch = None
            fallback_batches += 1
        for pos, i in enumerate(ids):
            try:
                reply = batch[pos] if batch is not None else agent.system_one(texts[pos], prompt)
                answer = reply["answers"]["domain"]
                key = answer.get("choice")
                rows[i].update(yama_domain=key, yama_confidence=answer.get("confidence"),
                               yama_domain_label=mapping.get(key),
                               yama_probabilities=json.dumps(answer.get("probabilities", {}), ensure_ascii=False),
                               prediction_status="success" if key in mapping else "parse_error")
            except Exception as exc:
                rows[i].update(prediction_status="error", error=type(exc).__name__)
    return pd.DataFrame(rows), fallback_batches


def clean_labels(labels):
    """Trim for counting only. Never modify the original column."""
    values = pd.Series(labels).dropna().astype(str).str.strip()
    return values[values.ne("")]


def available_domains(labels=None):
    """Pass a selected column for existing labels, or omit for the Yama prompt."""
    return list(YAMA_DOMAINS) if labels is None else sorted(clean_labels(labels).unique().tolist())


def resolve_target(target, domains):
    name = target.strip()
    if name in domains:
        return name
    matches = [d for d in domains if d.casefold() == name.casefold()]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"Unknown or ambiguous M05 target {target!r}. Choose from {domains}")


def general_statistics(labels, *, taxonomy=None):
    """Compute uniformity over observed categories before displaying unused choices."""
    labels = clean_labels(labels)
    if labels.empty:
        raise ValueError("No valid domain labels")
    domain_counts = labels.value_counts()

    total_primary = len(labels)
    observed_domains = list(domain_counts.index)
    k = len(observed_domains)

    distribution_df = pd.DataFrame({
        "domain": observed_domains,
        "record_count": [int(domain_counts[d]) for d in observed_domains],
    })

    distribution_df["percentage"] = (
        distribution_df["record_count"] / total_primary * 100
    )

    distribution_df = distribution_df.sort_values(
        "record_count",
        ascending=False
    ).reset_index(drop=True)


    # =====================================================================
    # 13. METRIC 05 — GLOBAL DOMAIN DISTRIBUTION SCORES
    # =====================================================================

    proportions = (
        distribution_df["record_count"].to_numpy(dtype=float)
        / total_primary
    )

    nonzero = proportions[proportions > 0]

    # Shannon entropy
    shannon_entropy = -np.sum(
        nonzero * np.log(nonzero)
    )

    # Normalized Domain Diversity Score
    if k > 1:
        ndds = (shannon_entropy / np.log(k)) * 100
    else:
        ndds = 0.0

    # Herfindahl-Hirschman Index
    hhi = np.sum(proportions ** 2)

    # Domain Concentration Index
    dci = hhi * 100

    # Equal-share benchmark across observed domains
    equal_share_benchmark = 100 / k if k > 0 else 0

    # Domain Distribution Alignment:
    # 100 = perfectly equal distribution
    # 0 = maximum concentration in one domain
    uniform_proportions = np.full(k, 1 / k) if k > 0 else np.array([])

    distribution_distance = (
        0.5 * np.sum(np.abs(proportions - uniform_proportions))
        if k > 0 else 1.0
    )

    dda = max(0.0, (1 - distribution_distance) * 100)

    measures = dict(ndds=float(ndds), hhi=float(hhi), dci=float(dci), dda=float(dda),
                    equal_share=equal_share_benchmark, entropy=float(shannon_entropy))
    if taxonomy is not None:
        if not set(observed_domains).issubset(taxonomy):
            raise ValueError("Domain labels outside the supplied taxonomy")
        unused = [name for name in taxonomy if name not in domain_counts]
        if unused:
            zeros = pd.DataFrame(dict(domain=unused, record_count=0, percentage=0.0))
            distribution_df = pd.concat([distribution_df, zeros], ignore_index=True)
    return distribution_df, measures


def score_target(distribution, target):
    """Rescore a table or manifest distribution without reading data or running Yama."""
    distribution_df = pd.DataFrame(distribution)
    domain_counts = distribution_df.set_index("domain")["record_count"]
    primary_target = resolve_target(target, domain_counts.index.tolist())
    total_primary = int(domain_counts.sum())
    k = int((domain_counts > 0).sum())
    if not k:
        raise ValueError("No observed domains to score")
    equal_share_benchmark = 100 / k
    measures = {}
    target_count = int(
        domain_counts.get(primary_target, 0)
    )

    target_share = (
        target_count / total_primary
    ) * 100

    # Compare the target domain against the equal-share benchmark.
    target_expected_share = equal_share_benchmark

    target_representation_gap = (
        target_share - target_expected_share
    )

    # Relative representation:
    # 1.0 = exactly equal to the benchmark
    # Below 1.0 = underrepresented relative to the benchmark
    # Above 1.0 = overrepresented relative to the benchmark

    if target_expected_share > 0:
        target_representation_ratio = (
            target_share / target_expected_share
        )
    else:
        target_representation_ratio = 0.0

    # Target Domain Balance Score:
    # 100 = target domain matches equal-share benchmark
    # 0 = target domain is maximally far from the benchmark
    if target_expected_share > 0:

        target_domain_balance_score = max(
            0.0,
            100 * (
                1 - abs(target_share - target_expected_share)
                / target_expected_share
            )
        )

    else:
        target_domain_balance_score = 0.0

    other_counts = distribution_df[
        distribution_df["domain"] != primary_target
    ]["record_count"]

    largest_other_count = (
        int(other_counts.max()) if len(other_counts) else 0
    )

    records_to_become_uniquely_dominant = max(
        0,
        largest_other_count - target_count + 1
    )

    measures.update(target_count=target_count, target_share=target_share,
                    target_gap=target_representation_gap, target_ratio=target_representation_ratio,
                    target_balance=target_domain_balance_score,
                    additions_for_dominance=records_to_become_uniquely_dominant)
    return measures


def distribution(primary_df, primary_target=None, *, taxonomy=None):
    """Compatibility entry point for callers with a primary_domain column."""
    table, measures = general_statistics(primary_df["primary_domain"], taxonomy=taxonomy)
    if primary_target is not None:
        measures.update(score_target(table, primary_target))
    return table, measures
