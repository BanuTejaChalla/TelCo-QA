"""Bind M02 decisions to an exact dataset, worksheet, configuration and pair set."""
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path

import pandas as pd

from .data_loader import PROJECT_ROOT

BOOK_HASH = "648793e885a3fa858274cde76c07343779e57e259b81224783dcb2e527903316"
REVIEW_HASH = "685bc4b2d8fbecb7bd45f2559d009fee16b2b79a32e7227188383a4efeed0e59"
SNAPSHOT = PROJECT_ROOT / "data/reviews/metric_02/transliteration_candidates_reviewed.csv"
FIELDS = ["decision", "canonical_form", "review_notes"]


def pair_keys(table):
    return [tuple(sorted((a.strip().lower(), b.strip().lower())))
            for a, b in zip(table.token_a, table.token_b)]


def import_review(path, candidates, fingerprint, baseline):
    raw = Path(path).read_bytes()
    digest = sha256(raw).hexdigest()
    table = pd.read_csv(BytesIO(raw), dtype=str, keep_default_na=False)
    required = {"token_a", "token_b", *FIELDS}
    if not required.issubset(table.columns):
        raise ValueError("Incomplete review schema")
    if digest == REVIEW_HASH:
        if not baseline:
            raise ValueError("Baseline review cannot be transferred to this input")
    elif ("review_id" not in table or not table.review_id.eq(fingerprint).all()
          or Path(path).resolve() == SNAPSHOT.resolve()):
        raise ValueError("Review fingerprint mismatch")
    keys = pair_keys(table)
    expected = pair_keys(candidates)
    if len(set(keys)) != len(keys) or set(keys) != set(expected):
        raise ValueError("Review must contain each current pair exactly once")
    choices = {"", "yes", "no", "unsure", "y", "approve", "approved", "true", "1"}
    if not table.decision.str.lower().str.strip().isin(choices).all():
        raise ValueError("Invalid review decision. Use yes, no, unsure or blank")
    by_key = dict(zip(keys, table[FIELDS].values.tolist()))
    if expected:
        candidates[FIELDS] = [by_key[key] for key in expected]
    return digest


def transliteration(data, opt, folder, result):
    from .metrics import metric_02_transliteration_score as hybrid

    if not hybrid.WORDFREQ_AVAILABLE:
        raise ImportError("M02 reference filtering requires wordfreq")
    config = hybrid.Config(text_column=opt.text)
    binding = dict(dataset=data.digest, sheet=data.sheet, config=asdict(config),
                   wordfreq=version("wordfreq"), method=result.version)
    fingerprint = sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    baseline = (data.digest == BOOK_HASH and data.sheet == "Sheet1" and opt.text == "text"
                and binding["wordfreq"] == "3.1.1" and config == hybrid.Config())
    vocab, sentences = hybrid.build_vocabulary(
        data.frame, opt.text, config.min_frequency, config.min_token_length
    )
    candidates, excluded = hybrid.generate_candidates(vocab, sentences, config)
    candidates["review_id"] = fingerprint
    review = opt.review or (SNAPSHOT if baseline else None)
    result.details.update(binding=binding, review_id=fingerprint,
                          english_filter=hybrid.english_filter_method())
    if review:
        result.details["review_sha256"] = import_review(review, candidates, fingerprint, baseline)
    candidates.to_csv(folder / "review.csv", index=False, encoding="utf-8-sig")
    vocab.to_csv(folder / "vocabulary.csv", index=False)
    excluded.to_csv(folder / "excluded.csv", index=False)
    decisions = candidates.decision.astype("string").str.lower().str.strip()
    pending = int(decisions.eq("").sum())
    result.coverage.update(candidate_pairs=len(candidates), excluded_pairs=len(excluded),
                           pending_pairs=pending, reviewed_pairs=len(candidates) - pending,
                           token_occurrences=sum(map(len, sentences)))
    result.details["decisions"] = decisions.value_counts().to_dict()
    clusters = hybrid.build_approved_clusters(candidates, vocab)
    scores, scoring = hybrid.calculate_cluster_scores(clusters, vocab, config.min_cluster_occurrences)
    result.details["scoring"] = scoring
    clusters.to_csv(folder / "clusters.csv", index=False)
    if not scores.empty:
        scores.to_csv(folder / "scores.csv", index=False)
    total = scoring.get("eligible_occurrences", 0)
    result.coverage.update(eligible_occurrences=total, eligible_clusters=scoring.get("eligible_clusters", 0))
    if pending:
        result.status = "pending_review"
        result.warnings.append("Complete review.csv and supply it with --review in a new run.")
    elif not total:
        result.status = "not_applicable"
        result.warnings.append(scoring["status"])
    if total:
        result.measure("consistency", scoring["dataset_consistency_pct"], "percent", total,
                       "eligible reviewed occurrences")
        result.warnings.append(scoring["coverage_note"])
