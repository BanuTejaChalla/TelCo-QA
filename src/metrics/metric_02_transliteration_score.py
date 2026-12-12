"""
TelCo-QA Metric 02 — Telugu-English Transliteration Consistency
Greenfield implementation.

Design principles
-----------------
1. Discover candidate token pairs using multiple independent signals.
2. Treat all automatic scores as candidate-ranking evidence, NOT proof of equivalence.
3. Require human approval before pairs enter final variation clusters.
4. Calculate consistency only from approved clusters.
5. Keep the source dataset unchanged.
6. Apply a conservative English-lexical filter before creating review candidates.
   The filter is auditable and does not claim perfect language identification.

English filtering:
    Recommended: python -m pip install wordfreq
    If wordfreq is unavailable, a small built-in fallback lexicon is used.
    The fallback is intentionally limited; install wordfreq for broader coverage.

Expected input columns:
    text (required)
    script (optional; used only for descriptive profiling)

Supported inputs: .csv, .xlsx, .xls

Example:
    python src/metrics/metric_02_transliteration_score.py \
        --input data/raw/TelCo-QA-Dataset.xlsx \
        --output-dir outputs/metric_02 \
        --min-frequency 2

Optional FastText experiment:
    pip install gensim
    python ... --use-fasttext
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from wordfreq import zipf_frequency
    WORDFREQ_AVAILABLE = True
except ImportError:
    zipf_frequency = None
    WORDFREQ_AVAILABLE = False


TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")
TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[\u0C00-\u0C7F]+")
DEFAULT_TEXT_COLUMN = "text"


@dataclass
class Config:
    text_column: str = DEFAULT_TEXT_COLUMN
    min_frequency: int = 2
    min_token_length: int = 3
    char_ngram_min: int = 2
    char_ngram_max: int = 4
    top_k_neighbors: int = 12
    candidate_score_floor: float = 0.30
    use_fasttext: bool = False
    fasttext_vector_size: int = 50
    fasttext_window: int = 5
    fasttext_epochs: int = 30
    random_seed: int = 42
    min_cluster_occurrences: int = 5
    english_zipf_threshold: float = 3.5
    english_pair_edit_threshold: float = 0.72


# Fallback only. This is not a comprehensive English dictionary.
COMMON_ENGLISH_FALLBACK = {
    "about", "after", "again", "against", "also", "always", "another",
    "because", "before", "being", "between", "both", "business", "change",
    "comment", "comments", "concept", "concepts", "could", "decision",
    "decisions", "different", "doing", "during", "each", "education",
    "enough", "especially", "every", "example", "features", "feature",
    "first", "following", "friends", "getting", "going", "good", "great",
    "having", "however", "important", "information", "interest", "into",
    "itself", "knowledge", "learning", "little", "making", "management",
    "maybe", "might", "movie", "movies", "never", "nothing", "number",
    "people", "please", "problem", "really", "realy", "right", "same",
    "should", "something", "sometimes", "still", "super", "supper",
    "system", "technology", "their", "there", "these", "thing", "things",
    "think", "those", "through", "today", "under", "using", "very",
    "want", "watch", "well", "were", "which", "while", "without", "would"
}


def english_zipf_score(token: str) -> float:
    """Return an English lexical-frequency signal, not a language label."""
    word = str(token).lower()
    if WORDFREQ_AVAILABLE:
        return float(zipf_frequency(word, "en"))
    return 5.0 if word in COMMON_ENGLISH_FALLBACK else 0.0


def english_filter_method() -> str:
    return "wordfreq_zipf_en" if WORDFREQ_AVAILABLE else "built_in_fallback_lexicon"


def english_pair_filter_reason(
    score_a: float,
    score_b: float,
    edit_score: float,
    char_score: float,
    phonetic_match: int,
    context_score: float,
    threshold: float,
    edit_threshold: float,
) -> str:
    """Conservatively reject English lexical pairs and likely English typos.

    Filtering is pair-level: tokens are not globally deleted from the vocabulary.
    Ambiguous tokens are retained for human review.
    """
    a_english = score_a >= threshold
    b_english = score_b >= threshold

    if a_english and b_english:
        return "both_tokens_have_strong_english_lexical_frequency"

    supporting_similarity = (
        edit_score >= edit_threshold
        and (char_score >= 0.45 or bool(phonetic_match) or context_score >= 0.08)
    )
    if (a_english or b_english) and supporting_similarity:
        return "english_word_paired_with_close_spelling_variant"

    return ""


def read_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Pass the correct path with --input. The script does not modify the input."
        )
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file type: {suffix}. Use CSV or Excel.")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(str(text)) if len(t) > 0]


def is_roman_token(token: str) -> bool:
    return bool(token) and token.isascii() and any(c.isalpha() for c in token)


def is_telugu_script_token(token: str) -> bool:
    return bool(TELUGU_RE.search(token))


def build_vocabulary(df: pd.DataFrame, text_column: str, min_frequency: int,
                     min_token_length: int) -> tuple[pd.DataFrame, list[list[str]]]:
    if text_column not in df.columns:
        raise KeyError(
            f"Text column '{text_column}' not found. Available columns: {list(df.columns)}"
        )
    tokenized = [tokenize(x) for x in df[text_column].fillna("").astype(str)]
    counts = Counter(t for row in tokenized for t in row)
    rows = []
    for token, freq in counts.items():
        if len(token) < min_token_length:
            continue
        rows.append({
            "token": token,
            "frequency": int(freq),
            "script_type": "telugu_script" if is_telugu_script_token(token)
                           else ("roman" if is_roman_token(token) else "other"),
        })
    vocab = pd.DataFrame(rows)
    if vocab.empty:
        raise ValueError("No tokens found. Check the text column and tokenization.")
    vocab = vocab[vocab["frequency"] >= min_frequency].sort_values(
        ["frequency", "token"], ascending=[False, True]
    ).reset_index(drop=True)
    return vocab, tokenized


# This is deliberately conservative: transformations are candidate keys, not
# linguistic claims that every pair is equivalent.
def phonetic_key(word: str) -> str:
    w = word.lower()
    # Normalize repeated vowels, common long-vowel spellings and common
    # romanization alternations. Do not collapse all consonant distinctions.
    w = re.sub(r"([aeiou])\1+", r"\1", w)
    w = w.replace("dh", "d").replace("th", "t")
    w = w.replace("sh", "s")  # candidate-generation heuristic only
    w = re.sub(r"(.)\1+", r"\1", w)
    return w


def levenshtein_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ca != cb),
            ))
        previous = current
    return previous[-1]


def edit_similarity(a: str, b: str) -> float:
    denom = max(len(a), len(b), 1)
    return 1.0 - levenshtein_distance(a, b) / denom


def build_contexts(tokenized_sentences: list[list[str]]) -> dict[str, Counter]:
    contexts: dict[str, Counter] = defaultdict(Counter)
    for row in tokenized_sentences:
        for i, token in enumerate(row):
            left = row[i - 2:i]
            right = row[i + 1:i + 3]
            for ctx in left + right:
                if ctx != token:
                    contexts[token][ctx] += 1
    return contexts


def build_context_examples(tokenized_sentences: list[list[str]], limit: int = 3) -> dict[str, list[str]]:
    examples: dict[str, list[str]] = defaultdict(list)
    for row in tokenized_sentences:
        for i, token in enumerate(row):
            if len(examples[token]) >= limit:
                continue
            start, end = max(0, i - 4), min(len(row), i + 5)
            window = row[start:end].copy()
            target_index = i - start
            window[target_index] = f"[{token}]"
            example = " ".join(window)
            if example not in examples[token]:
                examples[token].append(example)
    return examples


def context_similarity(a: str, b: str, contexts: dict[str, Counter]) -> float:
    ca, cb = contexts.get(a, Counter()), contexts.get(b, Counter())
    if not ca or not cb:
        return 0.0
    sa, sb = set(ca), set(cb)
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


def try_fasttext(tokenized_sentences: list[list[str]], vocab: set[str],
                 vector_size: int, window: int, epochs: int, seed: int):
    try:
        from gensim.models import FastText
    except Exception as exc:
        raise ImportError(
            "FastText requested but gensim could not be imported. "
            "Install a compatible gensim/scipy combination, or run without --use-fasttext."
        ) from exc

    corpus = [[t for t in row if t in vocab] for row in tokenized_sentences]
    corpus = [row for row in corpus if row]
    model = FastText(
        sentences=corpus,
        vector_size=vector_size,
        window=window,
        min_count=1,
        workers=1,
        sg=1,
        seed=seed,
        epochs=epochs,
    )
    return model


def candidate_cosines(matrix, words, config, block_size=128):
    """Phase 2 pair union, retaining full-row neighbor ordering with bounded workspace."""
    from rapidfuzz.distance import Levenshtein
    from rapidfuzz.process import cdist

    groups = defaultdict(list)
    for index, word in enumerate(words):
        groups[phonetic_key(word)].append(index)

    lengths = np.array([len(word) for word in words])
    pairs = {}
    for start in range(0, len(words), block_size):
        end = min(start + block_size, len(words))
        similarities = cosine_similarity(matrix[start:end], matrix, dense_output=True)
        # Exact unit-cost Levenshtein, including the original max-length denominator.
        distances = cdist(words[start:end], words, scorer=Levenshtein.distance, dtype=np.int32)
        for i in range(start, end):
            row = similarities[i - start]
            edit = 1.0 - distances[i - start] / np.maximum(lengths[i], lengths)
            neighbors = set(np.flatnonzero(
                (np.abs(lengths - lengths[i]) <= 2) & (edit >= 0.68)
            ).tolist())
            neighbors.update(groups[phonetic_key(words[i])])
            added = 0
            for j in np.argsort(row)[::-1]:
                if i == j:
                    continue
                if row[j] < config.candidate_score_floor:
                    break
                neighbors.add(int(j))
                added += 1
                if added >= config.top_k_neighbors:
                    break
            neighbors.discard(i)
            for j in neighbors:
                pairs.setdefault((min(i, j), max(i, j)), float(row[j]))
    return pairs


def generate_candidates(vocab_df: pd.DataFrame,
                        tokenized_sentences: list[list[str]],
                        config: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Only Roman-script tokens are considered. English-like pairs are filtered
    # conservatively at pair level and saved separately for audit.
    roman_df = vocab_df[vocab_df["script_type"] == "roman"].copy().reset_index(drop=True)
    words = roman_df["token"].tolist()

    candidate_columns = [
        "token_a", "token_b", "frequency_a", "frequency_b",
        "char_cosine", "edit_similarity", "phonetic_match",
        "context_jaccard", "english_zipf_a", "english_zipf_b",
        "fasttext_cosine", "candidate_score", "evidence",
        "decision", "canonical_form", "review_notes"
    ]
    excluded_columns = candidate_columns + ["english_filter_reason"]

    if len(words) < 2:
        return pd.DataFrame(columns=candidate_columns), pd.DataFrame(columns=excluded_columns)

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(config.char_ngram_min, config.char_ngram_max),
        lowercase=True,
        norm="l2",
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(words)
    freq = dict(zip(roman_df["token"], roman_df["frequency"]))
    contexts = build_contexts(tokenized_sentences)
    context_examples = build_context_examples(tokenized_sentences)
    english_scores = {word: english_zipf_score(word) for word in words}

    ft_model = None
    if config.use_fasttext:
        ft_model = try_fasttext(
            tokenized_sentences, set(words), config.fasttext_vector_size,
            config.fasttext_window, config.fasttext_epochs, config.random_seed
        )

    pair_scores = candidate_cosines(matrix, words, config)

    candidate_rows = []
    excluded_rows = []

    for (i, j), char_score in sorted(pair_scores.items()):
        a, b = words[i], words[j]
        edit_score = edit_similarity(a, b)
        phone_match = int(phonetic_key(a) == phonetic_key(b))
        ctx_score = context_similarity(a, b, contexts)
        english_a = english_scores[a]
        english_b = english_scores[b]

        filter_reason = english_pair_filter_reason(
            english_a, english_b, edit_score, char_score,
            phone_match, ctx_score, config.english_zipf_threshold,
            config.english_pair_edit_threshold
        )

        ft_score = np.nan
        if ft_model is not None and a in ft_model.wv and b in ft_model.wv:
            va, vb = ft_model.wv[a], ft_model.wv[b]
            denom = np.linalg.norm(va) * np.linalg.norm(vb)
            ft_score = float(np.dot(va, vb) / denom) if denom else 0.0

        base_score = (
            0.35 * char_score + 0.25 * edit_score
            + 0.25 * phone_match + 0.15 * ctx_score
        )
        candidate_score = (
            0.85 * base_score + 0.15 * max(0.0, ft_score)
            if not np.isnan(ft_score) else base_score
        )

        evidence = []
        if char_score >= 0.55:
            evidence.append("character_ngram")
        if edit_score >= 0.75:
            evidence.append("edit_similarity")
        if phone_match:
            evidence.append("phonetic_key")
        if ctx_score >= 0.10:
            evidence.append("context_overlap")
        if not np.isnan(ft_score) and ft_score >= 0.70:
            evidence.append("fasttext")

        row = {
            "token_a": a,
            "token_b": b,
            "frequency_a": int(freq[a]),
            "frequency_b": int(freq[b]),
            "char_cosine": round(char_score, 4),
            "edit_similarity": round(edit_score, 4),
            "phonetic_match": phone_match,
            "context_jaccard": round(ctx_score, 4),
            "english_zipf_a": round(english_a, 3),
            "english_zipf_b": round(english_b, 3),
            "fasttext_cosine": None if np.isnan(ft_score) else round(ft_score, 4),
            "candidate_score": round(float(candidate_score), 4),
            "evidence": ";".join(evidence),
            "decision": "",
            "canonical_form": "",
            "review_notes": "",
        }

        if filter_reason:
            excluded_rows.append({**row, "english_filter_reason": filter_reason})
        else:
            candidate_rows.append(row)

    candidates = pd.DataFrame(candidate_rows, columns=candidate_columns)
    excluded = pd.DataFrame(excluded_rows, columns=excluded_columns)

    if not candidates.empty:
        candidates = candidates.sort_values(
            ["candidate_score", "frequency_a", "frequency_b"],
            ascending=[False, False, False]
        ).reset_index(drop=True)

    if not excluded.empty:
        excluded = excluded.sort_values(
            ["candidate_score", "frequency_a", "frequency_b"],
            ascending=[False, False, False]
        ).reset_index(drop=True)

    return candidates, excluded


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_approved_clusters(
    candidates: pd.DataFrame,
    vocab_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build connected components from human-approved pairs only.

    If canonical_form is blank, choose the most frequent observed spelling
    in that component. Ties are resolved alphabetically for deterministic output.
    """
    columns = ["cluster_id", "canonical_form", "variant", "frequency"]
    if candidates.empty or "decision" not in candidates:
        return pd.DataFrame(columns=columns)

    approved = candidates[
        candidates["decision"].astype(str).str.strip().str.lower().isin(
            {"yes", "y", "approve", "approved", "true", "1"}
        )
    ].copy()
    if approved.empty:
        return pd.DataFrame(columns=columns)

    frequency_map = {}
    if vocab_df is not None and {"token", "frequency"}.issubset(vocab_df.columns):
        frequency_map = {
            str(row.token).strip().lower(): int(row.frequency)
            for row in vocab_df.itertuples(index=False)
        }
    else:
        for row in approved.itertuples(index=False):
            for token_col, frequency_col in (("token_a", "frequency_a"), ("token_b", "frequency_b")):
                token = str(getattr(row, token_col)).strip().lower()
                raw_frequency = getattr(row, frequency_col, 0)
                try:
                    frequency = int(raw_frequency)
                except (TypeError, ValueError):
                    frequency = 0
                frequency_map[token] = frequency

    uf = UnionFind()
    canonical_by_token = {}
    for row in approved.itertuples(index=False):
        token_a = str(row.token_a).strip().lower()
        token_b = str(row.token_b).strip().lower()
        uf.union(token_a, token_b)

        raw_canonical = getattr(row, "canonical_form", "")
        canonical = "" if pd.isna(raw_canonical) else str(raw_canonical).strip().lower()
        if canonical:
            canonical_by_token[token_a] = canonical
            canonical_by_token[token_b] = canonical

    groups = defaultdict(set)
    for token in list(uf.parent):
        groups[uf.find(token)].add(token)

    rows = []
    ordered_groups = sorted(groups.values(), key=lambda members: sorted(members))
    for cluster_num, members in enumerate(ordered_groups, start=1):
        canonical_votes = Counter(
            canonical_by_token[token]
            for token in members
            if token in canonical_by_token
        )
        if canonical_votes:
            canonical = canonical_votes.most_common(1)[0][0]
        else:
            canonical = sorted(
                members,
                key=lambda token: (-frequency_map.get(token, 0), token)
            )[0]

        for member in sorted(members):
            rows.append({
                "cluster_id": f"TR{cluster_num:04d}",
                "canonical_form": canonical,
                "variant": member,
                "frequency": frequency_map.get(member, 0),
            })
    return pd.DataFrame(rows)


def entropy_consistency(counts: Iterable[int]) -> tuple[float, float]:
    values = np.asarray(list(counts), dtype=float)
    values = values[values > 0]
    if len(values) <= 1:
        return 0.0, 100.0
    probabilities = values / values.sum()
    entropy = float(-(probabilities * np.log2(probabilities)).sum())
    max_entropy = math.log2(len(values))
    normalized = entropy / max_entropy if max_entropy else 0.0
    return entropy, (1.0 - normalized) * 100.0


def calculate_cluster_scores(clusters: pd.DataFrame, vocab_df: pd.DataFrame,
                             min_cluster_occurrences: int) -> tuple[pd.DataFrame, dict]:
    if clusters.empty:
        return pd.DataFrame(), {
            "status": "no_approved_clusters",
            "message": "Approve candidate pairs in the review CSV before calculating variation-family consistency."
        }
    freq = dict(zip(vocab_df["token"], vocab_df["frequency"]))
    rows = []
    for cluster_id, group in clusters.groupby("cluster_id"):
        variants = group["variant"].tolist()
        counts = [freq.get(v, 0) for v in variants]
        total = int(sum(counts))
        entropy, consistency = entropy_consistency(counts)
        dominant_idx = int(np.argmax(counts)) if counts else 0
        rows.append({
            "cluster_id": cluster_id,
            "canonical_form": group["canonical_form"].iloc[0],
            "variant_count": len(variants),
            "total_occurrences": total,
            "dominant_variant": variants[dominant_idx] if variants else "",
            "dominant_frequency": max(counts) if counts else 0,
            "dominant_variant_ratio_pct": round(100 * max(counts) / total, 2) if total else 0,
            "shannon_entropy_bits": round(entropy, 4),
            "entropy_consistency_pct": round(consistency, 2),
            "eligible_for_aggregate": total >= min_cluster_occurrences,
            "variants": ";".join(variants),
        })
    scores = pd.DataFrame(rows)

    eligible = scores[scores["eligible_for_aggregate"]].copy()
    if eligible.empty:
        summary = {
            "status": "insufficient_frequency",
            "approved_clusters": int(len(scores)),
            "eligible_clusters": 0,
            "dataset_consistency_pct": None,
        }
    else:
        # Weight by occurrence count among approved, sufficiently observed
        # variation families. Singleton tokens are not assigned 100% by default.
        total_n = int(eligible["total_occurrences"].sum())
        overall = float(
            (eligible["entropy_consistency_pct"] * eligible["total_occurrences"]).sum()
            / total_n
        )
        summary = {
            "status": "calculated_on_approved_clusters",
            "approved_clusters": int(len(scores)),
            "eligible_clusters": int(len(eligible)),
            "eligible_occurrences": total_n,
            "dataset_consistency_pct": round(overall, 2),
            "aggregation_note": (
                "Frequency-weighted mean of normalized-entropy consistency "
                "across human-approved clusters meeting the minimum occurrence threshold."
            ),
            "coverage_note": (
                "This score covers approved variation clusters only; it is not a "
                "claim about every Romanized Telugu token in the dataset."
            ),
        }
    return scores, summary


def profile_dataset(df: pd.DataFrame, vocab: pd.DataFrame, text_column: str) -> dict:
    tokenized = [tokenize(x) for x in df[text_column].fillna("").astype(str)]
    total_tokens = sum(map(len, tokenized))
    return {
        "records": int(len(df)),
        "columns": list(df.columns),
        "text_column": text_column,
        "total_token_occurrences": int(total_tokens),
        "unique_tokens_after_frequency_filter": int(len(vocab)),
        "roman_tokens": int((vocab["script_type"] == "roman").sum()),
        "telugu_script_tokens": int((vocab["script_type"] == "telugu_script").sum()),
        "other_tokens": int((vocab["script_type"] == "other").sum()),
    }


def run(input_path: str | Path, output_dir: str | Path, config: Config) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = read_dataset(input_path)
    vocab, tokenized = build_vocabulary(
        df, config.text_column, config.min_frequency, config.min_token_length
    )
    candidates, english_excluded = generate_candidates(vocab, tokenized, config)

    vocab_path = output_dir / "vocabulary_profile.csv"
    candidates_path = output_dir / "transliteration_candidates_for_review.csv"
    english_excluded_path = output_dir / "english_like_pairs_excluded.csv"
    clusters_path = output_dir / "approved_variation_clusters.csv"
    cluster_scores_path = output_dir / "cluster_consistency_scores.csv"
    summary_path = output_dir / "metric_02_summary.json"

    vocab.to_csv(vocab_path, index=False, encoding="utf-8-sig")
    candidates.to_csv(candidates_path, index=False, encoding="utf-8-sig")
    english_excluded.to_csv(english_excluded_path, index=False, encoding="utf-8-sig")

    # Preserve previous decisions only for pairs that survive the current filter.
    # This prevents an older, unfiltered review CSV from reintroducing excluded pairs.
    review_path = output_dir / "transliteration_candidates_reviewed.csv"
    reviewed = candidates.copy()

    if review_path.exists() and not candidates.empty:
        prior_review = pd.read_csv(review_path)
        if {"token_a", "token_b"}.issubset(prior_review.columns):
            prior_review["_pair_key"] = prior_review.apply(
                lambda row: "||".join(sorted([
                    str(row["token_a"]).strip().lower(),
                    str(row["token_b"]).strip().lower()
                ])),
                axis=1
            )
            reviewed["_pair_key"] = reviewed.apply(
                lambda row: "||".join(sorted([
                    str(row["token_a"]).strip().lower(),
                    str(row["token_b"]).strip().lower()
                ])),
                axis=1
            )
            preserve_columns = [
                col for col in ["decision", "canonical_form", "review_notes"]
                if col in prior_review.columns
            ]
            if preserve_columns:
                prior_decisions = prior_review[
                    ["_pair_key"] + preserve_columns
                ].drop_duplicates("_pair_key", keep="last")
                reviewed = reviewed.drop(
                    columns=[col for col in preserve_columns if col in reviewed.columns]
                ).merge(prior_decisions, on="_pair_key", how="left")
                for col in preserve_columns:
                    # Empty review fields can be inferred as float64 by read_csv.
                    reviewed[col] = reviewed[col].astype(object).fillna("")
            reviewed = reviewed.drop(columns=["_pair_key"], errors="ignore")
        else:
            print(
                "WARNING: Existing reviewed CSV lacks token_a/token_b; "
                "ignoring it and using the newly filtered candidates."
            )

    clusters = build_approved_clusters(reviewed, vocab)
    clusters.to_csv(clusters_path, index=False, encoding="utf-8-sig")
    cluster_scores, score_summary = calculate_cluster_scores(
        clusters, vocab, config.min_cluster_occurrences
    )
    cluster_scores.to_csv(cluster_scores_path, index=False, encoding="utf-8-sig")

    decision_series = (
        reviewed["decision"].astype(str).str.strip().str.lower()
        if "decision" in reviewed else pd.Series(dtype=str)
    )
    decision_counts = decision_series.value_counts().to_dict()

    summary = {
        "metric": "Metric 02 — Transliteration Consistency",
        "implementation": "greenfield_hybrid_candidate_discovery_with_human_validated_clusters",
        "dataset_profile": profile_dataset(df, vocab, config.text_column),
        "candidate_pairs": int(len(candidates)),
        "english_like_pairs_filtered": int(len(english_excluded)),
        "english_filter": {
            "method": english_filter_method(),
            "zipf_threshold": config.english_zipf_threshold,
            "pair_edit_threshold": config.english_pair_edit_threshold,
            "note": (
                "English lexical frequency is a conservative signal, not perfect "
                "language identification. Ambiguous pairs are retained for review."
            ),
        },
        "reviewed_decision_counts": {
            "yes": int(decision_counts.get("yes", 0)),
            "no": int(decision_counts.get("no", 0)),
            "unsure": int(decision_counts.get("unsure", 0)),
            "unreviewed": int(
                reviewed["decision"].isna().sum()
                + decision_series.isin({"", "nan", "none"}).sum()
            ) if "decision" in reviewed else int(len(reviewed)),
        },
        "approved_pairs": int(
            decision_series.isin({"yes", "y", "approve", "approved", "true", "1"}).sum()
        ) if "decision" in reviewed else 0,
        "scoring": score_summary,
        "configuration": asdict(config),
        "outputs": {
            "vocabulary_profile": str(vocab_path),
            "candidate_review_file": str(candidates_path),
            "english_like_pairs_excluded": str(english_excluded_path),
            "reviewed_file_to_create": str(review_path),
            "approved_clusters": str(clusters_path),
            "cluster_scores": str(cluster_scores_path),
        },
        "important_interpretation": (
            "Candidate scores rank possible pairs; they are not probabilities and "
            "do not automatically establish transliteration equivalence. Final "
            "consistency is computed only from human-approved clusters."
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 68)
    print("TELCO-QA — METRIC 02: TRANSLITERATION CONSISTENCY")
    print("=" * 68)
    print(f"Records: {len(df):,}")
    print(f"Vocabulary items: {len(vocab):,}")
    print(f"Candidate pairs for review: {len(candidates):,}")
    print(f"English-like pairs filtered: {len(english_excluded):,}")
    print(f"English filter: {english_filter_method()}")
    if not WORDFREQ_AVAILABLE:
        print("WARNING: wordfreq is not installed; using limited fallback English lexicon.")
        print("For broader English filtering, install it with: python -m pip install wordfreq")
    print(f"Approved pairs: {summary['approved_pairs']:,}")
    print(f"Scoring status: {score_summary.get('status')}")
    if score_summary.get("dataset_consistency_pct") is not None:
        print(f"Consistency (approved clusters only): {score_summary['dataset_consistency_pct']:.2f}%")
    print(f"\nOutputs: {output_dir.resolve()}")
    print("Reviewed decisions are loaded from transliteration_candidates_reviewed.csv when present.")
    print("Blank canonical forms default to the most frequent spelling in each approved cluster.")
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to CSV or Excel dataset.")
    parser.add_argument("--output-dir", default="outputs/metric_02")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--min-token-length", type=int, default=3)
    parser.add_argument("--top-k-neighbors", type=int, default=12)
    parser.add_argument("--candidate-score-floor", type=float, default=0.30)
    parser.add_argument("--min-cluster-occurrences", type=int, default=5)
    parser.add_argument("--english-zipf-threshold", type=float, default=3.5,
                        help="Minimum English Zipf frequency for strong English evidence.")
    parser.add_argument("--english-pair-edit-threshold", type=float, default=0.72,
                        help="Edit-similarity threshold for filtering likely English typo pairs.")
    parser.add_argument("--use-fasttext", action="store_true",
                        help="Run optional exploratory FastText evidence. Requires gensim.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = Config(
        text_column=args.text_column,
        min_frequency=args.min_frequency,
        min_token_length=args.min_token_length,
        top_k_neighbors=args.top_k_neighbors,
        candidate_score_floor=args.candidate_score_floor,
        min_cluster_occurrences=args.min_cluster_occurrences,
        english_zipf_threshold=args.english_zipf_threshold,
        english_pair_edit_threshold=args.english_pair_edit_threshold,
        use_fasttext=args.use_fasttext,
    )
    run(args.input, args.output_dir, config)


if __name__ == "__main__":
    main()
