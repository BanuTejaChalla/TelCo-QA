"""IndicLID V5, extracted from Metric1 cell 7 at 95bd4b4. No downloads or Colab."""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from typing import Optional

import numpy as np
import pandas as pd
import regex
# ------------------------------ CONFIGURATION ------------------------------
TEXT_COLUMN = "text"
RECORD_ID_COLUMN = "id"
DECLARED_SCRIPT_COLUMN = "script"  # Set to None if there is no such column.
MIN_MODEL_CONFIDENCE = 0.60
# Official IndicLID language codes documented by AI4Bharat.
LANGUAGE_NAMES = {
    "asm": "Assamese", "ben": "Bengali", "brx": "Bodo", "doi": "Dogri",
    "eng": "English", "guj": "Gujarati", "hin": "Hindi", "kan": "Kannada",
    "kas": "Kashmiri", "kok": "Konkani", "mai": "Maithili", "mal": "Malayalam",
    "mar": "Marathi", "mni": "Manipuri", "nep": "Nepali", "ori": "Odia",
    "pan": "Punjabi", "san": "Sanskrit", "sat": "Santali", "snd": "Sindhi",
    "tam": "Tamil", "tel": "Telugu", "urd": "Urdu",
}
SUPPORTED_CODES = {
    "asm_Beng", "asm_Latn", "ben_Beng", "ben_Latn", "brx_Deva", "brx_Latn",
    "doi_Deva", "doi_Latn", "eng_Latn", "guj_Gujr", "guj_Latn", "hin_Deva",
    "hin_Latn", "kan_Knda", "kan_Latn", "kas_Arab", "kas_Deva", "kas_Latn",
    "kok_Deva", "kok_Latn", "mai_Deva", "mai_Latn", "mal_Mlym", "mal_Latn",
    "mar_Deva", "mar_Latn", "mni_Beng", "mni_Meti", "mni_Latn", "nep_Deva",
    "nep_Latn", "ori_Orya", "ori_Latn", "pan_Guru", "pan_Latn", "san_Deva",
    "san_Latn", "sat_Olch", "snd_Arab", "snd_Latn", "tam_Tamil", "tam_Latn",
    "tel_Telu", "tel_Latn", "urd_Arab", "urd_Latn", "other",
}

TOKEN_RE = regex.compile(r"[\p{L}\p{M}]+(?:['’][\p{L}\p{M}]+)?", regex.UNICODE)
SENTENCE_BREAK_RE = re.compile(r"[.!?;\n\r]+")


def is_missing(value) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return value is None


def safe_text(value) -> str:
    return "" if is_missing(value) else str(value)


def pct(n: float, d: float) -> float:
    return float(n) / float(d) * 100.0 if d else 0.0


def char_script(ch: str) -> str:
    if not ch or not ch.isalpha():
        return "NonAlphabetic"
    name = unicodedata.name(ch, "")
    if not name:
        return "Unknown"
    if "LATIN" in name:
        return "Latin"
    if "TELUGU" in name:
        return "Telugu"
    return name.split()[0].title()


def token_script(token: str) -> str:
    scripts = {char_script(ch) for ch in token if ch.isalpha()}
    scripts.discard("NonAlphabetic")
    if not scripts:
        return "Unknown"
    if len(scripts) > 1:
        return "MixedScript"
    return next(iter(scripts))


def record_script_profile(text: str) -> str:
    scripts = {char_script(ch) for ch in text if ch.isalpha()}
    scripts.discard("NonAlphabetic")
    if not scripts:
        return "NotEvaluated"
    if len(scripts) > 1:
        return "MixedScript"
    return next(iter(scripts))


def normalize_declared_script(value) -> Optional[str]:
    if is_missing(value):
        return None
    raw = str(value).strip().lower().replace("_", " ").replace("-", " ")
    aliases = {
        "romanized": "Latin", "romanised": "Latin", "latin": "Latin",
        "telugu": "Telugu", "telugu script": "Telugu",
        "code mixed": "MixedScript", "codemixed": "MixedScript",
        "code mix": "MixedScript", "mixed": "MixedScript", "mixed script": "MixedScript",
    }
    return aliases.get(raw)


def decode_indiclid_label(raw_label: str) -> tuple[str, str, bool]:
    """Return (language name, normalized code, supported-class flag)."""
    code = str(raw_label).replace("__label__", "").strip()
    if code == "other":
        return "Other", code, True
    if code not in SUPPORTED_CODES:
        return "Unsupported", code, False
    language_code = code.split("_", 1)[0]
    return LANGUAGE_NAMES.get(language_code, "Unsupported"), code, True


def predict_segment(model, text: str, model_type: str) -> dict:
    cleaned = " ".join(text.split())
    if not cleaned:
        return {
            "predicted_language": "Unknown", "language_code": "", "raw_model_label": "",
            "model_confidence": None, "prediction_accepted": False,
            "prediction_method": "NoInput", "model_type": model_type,
        }
    labels, probabilities = model.predict(cleaned, k=1)
    if not labels:
        return {
            "predicted_language": "Unknown", "language_code": "", "raw_model_label": "",
            "model_confidence": None, "prediction_accepted": False,
            "prediction_method": "NoPrediction", "model_type": model_type,
        }
    raw = str(labels[0]).replace("__label__", "").strip()
    confidence = float(probabilities[0])
    language, code, supported = decode_indiclid_label(raw)
    accepted = supported and confidence >= MIN_MODEL_CONFIDENCE
    if raw == "other" and accepted:
        final_language = "Other"
    elif accepted:
        final_language = language
    else:
        final_language = "Unknown"
    return {
        "predicted_language": final_language,
        "language_code": code,
        "raw_model_label": raw,
        "model_confidence": confidence,
        "prediction_accepted": bool(accepted),
        "prediction_method": "IndicLID-" + model_type,
        "model_type": model_type,
    }


def make_language_segments(text: str, record_id, ftn_model, ftr_model):
    """Create script-consistent spans; run LID at span level, not token level."""
    matches = list(TOKEN_RE.finditer(text))
    if not matches:
        return [], []
    token_info = []
    for m in matches:
        token_info.append({
            "record_id": record_id, "token": m.group(), "token_index": len(token_info),
            "start_char": m.start(), "end_char": m.end(),
            "token_length_chars": len(m.group()), "token_script": token_script(m.group()),
        })

    groups = []
    current = [0]
    for i in range(1, len(matches)):
        prev, cur = matches[i - 1], matches[i]
        separator = text[prev.end():cur.start()]
        prev_script = token_info[i - 1]["token_script"]
        cur_script = token_info[i]["token_script"]
        sentence_break = bool(SENTENCE_BREAK_RE.search(separator))
        if cur_script != prev_script or sentence_break:
            groups.append(current)
            current = [i]
        else:
            current.append(i)
    groups.append(current)

    segments = []
    for segment_index, indices in enumerate(groups):
        first, last = matches[indices[0]], matches[indices[-1]]
        segment_text = text[first.start():last.end()]
        scripts = {token_info[i]["token_script"] for i in indices}
        segment_script = next(iter(scripts)) if len(scripts) == 1 else "MixedScript"
        if segment_script == "Telugu":
            pred = {
                "predicted_language": "Telugu", "language_code": "tel_Telu",
                "raw_model_label": "", "model_confidence": None,
                "prediction_accepted": True,
                "prediction_method": "Unicode-Telugu-script-derived (not model prediction)",
                "model_type": "ScriptRule",
            }
        elif segment_script == "Latin":
            pred = predict_segment(ftr_model, segment_text, "FTR")
        elif segment_script not in {"MixedScript", "Unknown"}:
            pred = predict_segment(ftn_model, segment_text, "FTN")
        else:
            pred = {
                "predicted_language": "Unknown", "language_code": "",
                "raw_model_label": "", "model_confidence": None,
                "prediction_accepted": False,
                "prediction_method": "Mixed-script token segment; not model-classified",
                "model_type": "NotRun",
            }
        segment_id = f"{record_id}::S{segment_index + 1}"
        segments.append({
            "record_id": record_id, "segment_id": segment_id,
            "segment_index": segment_index, "start_char": first.start(),
            "end_char": last.end(), "segment_text": segment_text,
            "segment_token_count": len(indices),
            "segment_alphabetic_char_count": sum(ch.isalpha() for ch in segment_text),
            "segment_script": segment_script, **pred,
        })
        for i in indices:
            token_info[i]["segment_id"] = segment_id
    return segments, token_info


def unicode_stats(text: str) -> dict:
    # Newline, carriage return, tab and ZWJ/ZWNJ are accepted formatting/Indic controls.
    allowed_controls = {"\n", "\r", "\t", "\u200c", "\u200d"}
    invalid = []
    counts = Counter()
    for ch in text:
        cat = unicodedata.category(ch)
        if ch in allowed_controls:
            continue
        if cat in {"Cc", "Cs", "Co", "Cn"}:
            invalid.append(ch)
            counts[cat] += 1
        if ch == "\ufffd":
            counts["REPLACEMENT"] += 1
    return {
        "unicode_validity_pct": pct(len(text) - len(invalid), len(text)),
        "invalid_unicode_char_count": len(invalid),
        "control_char_count": counts["Cc"],
        "surrogate_char_count": counts["Cs"],
        "private_use_char_count": counts["Co"],
        "unassigned_char_count": counts["Cn"],
        "replacement_char_count": counts["REPLACEMENT"],
    }


def length_bucket(n: int) -> str:
    if n == 1: return "1"
    if n <= 3: return "2-3"
    if n <= 5: return "4-5"
    if n <= 8: return "6-8"
    return "9+"



def profile(df, ftn_model, ftr_model):
    """Evaluate a mapped frame using supplied FastText models."""
    has_declared = DECLARED_SCRIPT_COLUMN is not None and DECLARED_SCRIPT_COLUMN in df.columns
    records, tokens, segments = [], [], []
    global_script_chars = Counter()
    global_script_tokens = Counter()
    global_lengths = Counter()
    global_lang_segments = Counter()
    model_segments = []
    total_chars = total_alpha = total_invalid = 0
    evaluated_script_labels = []
    total_switches = 0

    for row_index, row in df.iterrows():
        text = safe_text(row[TEXT_COLUMN])
        rid = row[RECORD_ID_COLUMN] if RECORD_ID_COLUMN in df.columns else row_index + 1
        segs, toks = make_language_segments(text, rid, ftn_model, ftr_model)
        segments.extend(segs)
        tokens.extend(toks)

        profile = record_script_profile(text)
        declared = normalize_declared_script(row[DECLARED_SCRIPT_COLUMN]) if has_declared else None
        agreement = None
        if declared is not None and profile != "NotEvaluated":
            agreement = 100.0 if declared == profile else 0.0
            evaluated_script_labels.append(agreement)

        lang_count = Counter(s["predicted_language"] for s in segs)
        script_count = Counter(t["token_script"] for t in toks)
        length_count = Counter(length_bucket(t["token_length_chars"]) for t in toks)
        known_segs = [s for s in segs if s["predicted_language"] != "Unknown"]
        accepted_model = [s for s in segs if s["model_type"] in {"FTN", "FTR"} and s["prediction_accepted"]]
        model_evaluable = [s for s in segs if s["model_type"] in {"FTN", "FTR"}]
        ordered_known = [s["predicted_language"] for s in segs if s["predicted_language"] != "Unknown"]
        switches = sum(a != b for a, b in zip(ordered_known, ordered_known[1:]))
        total_switches += switches

        alpha_counts = Counter(char_script(ch) for ch in text if ch.isalpha())
        global_script_chars.update(alpha_counts)
        global_script_tokens.update(script_count)
        global_lengths.update(length_count)
        global_lang_segments.update(lang_count)
        model_segments.extend(model_evaluable)
        total_chars += len(text)
        total_alpha += sum(alpha_counts.values())
        u = unicode_stats(text)
        total_invalid += u["invalid_unicode_char_count"]

        records.append({
            "record_id": rid, "text_characters": len(text), "token_count": len(toks),
            "language_segment_count": len(segs), "record_script_profile": profile,
            "declared_script": declared, "declared_script_agreement_pct": agreement,
            "language_segments_identified": len(known_segs),
            "model_segments_evaluated": len(model_evaluable),
            "model_segments_accepted": len(accepted_model),
            "model_segment_coverage_pct": pct(len(accepted_model), len(model_evaluable)),
            "language_switches_between_identified_segments": switches,
            "alphabetic_character_count": sum(alpha_counts.values()),
            "latin_character_count": alpha_counts["Latin"],
            "telugu_character_count": alpha_counts["Telugu"],
            "other_script_character_count": sum(v for k, v in alpha_counts.items() if k not in {"Latin", "Telugu"}),
            **u,
            "language_segment_distribution_json": json.dumps(dict(lang_count), ensure_ascii=False),
        })

    records_df = pd.DataFrame(records)
    tokens_df = pd.DataFrame(tokens)
    segments_df = pd.DataFrame(segments)

    all_model_n = len(model_segments)
    accepted_model_n = sum(bool(s["prediction_accepted"]) for s in model_segments)
    model_coverage = pct(accepted_model_n, all_model_n)
    accepted_conf = [s["model_confidence"] for s in model_segments if s["prediction_accepted"] and s["model_confidence"] is not None]
    mean_accepted_conf = float(np.mean(accepted_conf)) if accepted_conf else None
    total_segments = len(segments)
    identified_segments = sum(v for k, v in global_lang_segments.items() if k != "Unknown")
    span_coverage = pct(identified_segments, total_segments)
    latin_telugu_chars = global_script_chars["Latin"] + global_script_chars["Telugu"]
    latin_telugu_coverage = pct(latin_telugu_chars, total_alpha)
    detected_alpha = total_alpha - global_script_chars["Unknown"]
    script_detection_coverage = pct(detected_alpha, total_alpha)
    unicode_validity = pct(total_chars - total_invalid, total_chars)
    declared_agreement = float(np.mean(evaluated_script_labels)) if evaluated_script_labels else None

    lang_dist = {
        k: {"count": int(v), "percentage": pct(v, total_segments)}
        for k, v in sorted(global_lang_segments.items())
    }
    lang_char_counts = Counter()
    for segment in segments:
        lang_char_counts[segment["predicted_language"]] += segment["segment_alphabetic_char_count"]
    lang_char_total = sum(lang_char_counts.values())
    lang_char_dist = {
        k: {"alphabetic_character_count": int(v), "percentage": pct(v, lang_char_total)}
        for k, v in sorted(lang_char_counts.items())
    }
    telugu_english_segment_count = global_lang_segments["Telugu"] + global_lang_segments["English"]
    telugu_english_char_count = lang_char_counts["Telugu"] + lang_char_counts["English"]
    char_dist = {
        k: {"count": int(v), "percentage": pct(v, total_alpha)}
        for k, v in sorted(global_script_chars.items())
    }
    token_dist = {
        k: {"count": int(v), "percentage": pct(v, len(tokens_df))}
        for k, v in sorted(global_script_tokens.items())
    }
    length_dist = {
        k: {"count": int(v), "percentage": pct(v, len(tokens_df))}
        for k, v in sorted(global_lengths.items())
    }
    length_coverage = {}
    for bucket in ("1", "2-3", "4-5", "6-8", "9+"):
        sub = tokens_df[tokens_df["token_length_chars"].map(length_bucket) == bucket] if not tokens_df.empty else pd.DataFrame()
        length_coverage[bucket] = {"token_count": int(len(sub)), "percentage": pct(len(sub), len(tokens_df))}

    summary = {
        "metric": "Metric 1 — Language and Script Profiling",
        "version": "V5 FINAL",
        "record_count": int(len(df)),
        "token_count": int(len(tokens_df)),
        "language_segment_count": int(total_segments),
        "methodology": {
            "language_identifier": "AI4Bharat IndicLID FTN for non-Latin native-script spans and FTR for Latin-script spans",
            "prediction_unit": "script-consistent text segment; not individual token",
            "telugu_script_rule": "Telugu-Unicode segments are labelled Telugu by script evidence and flagged as script-derived, not model predictions",
            "confidence_threshold": MIN_MODEL_CONFIDENCE,
            "unsupported_labels": "retained as Unsupported/Unknown; never accepted as known language",
            "script_detection": "Unicode character names",
            "tokenization": "Unicode letters and combining marks",
            "composite_score": None,
            "accuracy_claim": "No accuracy, precision, recall or F1 is claimed without gold-standard annotations",
        },
        "descriptive_measures": {
            "model_segment_prediction_coverage_pct": model_coverage,
            "identified_language_segment_coverage_pct": span_coverage,
            "telugu_english_segment_share_pct": pct(telugu_english_segment_count, total_segments),
            "telugu_english_alphabetic_character_share_pct": pct(telugu_english_char_count, lang_char_total),
            "mean_confidence_of_accepted_model_segments": mean_accepted_conf,
            "script_character_detection_coverage_pct": script_detection_coverage,
            "latin_plus_telugu_character_share_pct": latin_telugu_coverage,
            "declared_script_agreement_pct": declared_agreement,
            "declared_script_evaluable_record_count": len(evaluated_script_labels),
            "unicode_text_validity_pct": unicode_validity,
            "language_switches_between_identified_segments": int(total_switches),
        },
        "language_segment_distribution": lang_dist,
        "language_segment_character_distribution": lang_char_dist,
        "script_character_distribution": char_dist,
        "script_token_distribution": token_dist,
        "token_length_distribution": length_dist,
        "token_length_counts": length_coverage,
        "limitations": [
            "IndicLID FTN/FTR predictions are made for text segments, not individual tokens; token-level language labels are intentionally not fabricated.",
            "FTR is less reliable than native-script FTN in the published benchmark; romanized code-mixed segments can receive a dominant-language prediction rather than word-by-word labels.",
            "Telugu labels assigned from Telugu Unicode script are script-derived and are not independent language-model predictions.",
            "Confidence is a model score, not necessarily a calibrated probability.",
            "Coverage and script agreement are descriptive measures, not gold-standard accuracy.",
            "Gold-standard precision, recall, F1 and accuracy require manual annotation of a representative sample.",
        ],
    }
    summary["counts"] = {
        "model_segments": all_model_n, "accepted": accepted_model_n,
        "characters": total_chars, "alphabetic": total_alpha, "segment_letters": lang_char_total,
    }
    return records_df, tokens_df, segments_df, summary
