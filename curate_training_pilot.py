"""Tarjama AI: conservative, reproducible TRAINING-only corpus curation.

This script does NOT claim to verify translation correctness. It produces a
candidate 64-token training subset, a decision log, and a reproducible human
review CSV. It never opens, filters, or edits validation/test data.

Run from the tarjama-ai project directory:
    python curate_training_pilot.py

Requires only Python stdlib + sentencepiece (already installed).
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import re
import unicodedata

import sentencepiece as spm


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text or "").split())


def numbers(text):
    """Conservative numeric-token diagnostic; not a reliable equality test."""
    ascii_digits = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
    text = text.translate(ascii_digits).replace("٫", ".").replace("٬", ",")
    return re.findall(r"\d+(?:[.,]\d+)*", text)


def script_fraction(text):
    latin = len(re.findall(r"[A-Za-z]", text))
    arabic = len(re.findall(r"[\u0621-\u064a]", text))
    return latin / max(latin + arabic, 1)


def inspect_pair(pair, tokenizer, seen, max_length):
    en = normalize(pair.get("en", ""))
    ar = normalize(pair.get("ar", ""))
    reject = []
    flags = []

    if not en or not ar:
        reject.append("empty")
    if not re.search(r"[A-Za-z]", en):
        reject.append("english_script_missing")
    if not re.search(r"[\u0621-\u064a]", ar):
        reject.append("arabic_script_missing")
    if max(len(en), len(ar)) > 250:
        reject.append("over_250_characters")
    if en and ar:
        char_ratio = len(en) / len(ar)
        if not 1 / 3 <= char_ratio <= 3:
            reject.append("extreme_character_length_ratio")
        elif not 1 / 2 <= char_ratio <= 2:
            flags.append("moderate_length_ratio")
        if script_fraction(ar) >= 0.10:
            flags.append("latin_characters_in_arabic")
        if numbers(en) != numbers(ar) and (numbers(en) or numbers(ar)):
            flags.append("numeric_difference_check_manually")
        if len(en.split()) <= 2 or len(ar.split()) <= 2:
            flags.append("short_sentence_review")

        src_len = len(tokenizer.encode(en, out_type=int)) + 1
        tgt_len = len(tokenizer.encode(ar, out_type=int)) + 2
        if max(src_len, tgt_len) > max_length:
            reject.append("exceeds_token_limit")

    key = (en, ar)
    if key in seen:
        reject.append("duplicate_pair")
    seen.add(key)
    return {"en": en, "ar": ar}, sorted(set(reject)), sorted(set(flags))


def sample_for_review(rows, count, seed):
    if len(rows) <= count:
        return rows
    return random.Random(seed).sample(rows, count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="data/processed/train_pilot.jsonl")
    p.add_argument("--tokenizer", default="artifacts/tarjama_spm_pilot.model")
    p.add_argument("--max-length", type=int, default=64)
    p.add_argument("--review-per-group", type=int, default=12)
    p.add_argument("--output-dir", default="data/curation_pilot")
    args = p.parse_args()
    if args.max_length < 4 or args.review_per_group < 1:
        p.error("--max-length must be >=4 and --review-per-group must be >=1")

    inp = Path(args.input)
    tok = Path(args.tokenizer)
    if not inp.exists() or not tok.exists():
        p.error(f"Missing {inp} or {tok}; run from your Tarjama AI project folder")

    sp = spm.SentencePieceProcessor(model_file=str(tok))
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    good = []
    flagged = []
    rejected = []
    seen = set()
    reject_reasons = Counter()
    flag_reasons = Counter()
    examined = 0

    with inp.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise ValueError("Expected JSON object")
            except (ValueError, json.JSONDecodeError) as e:
                raise ValueError(f"Invalid JSONL on line {line_number}: {e}") from e
            examined += 1
            pair, reject, flags = inspect_pair(raw, sp, seen, args.max_length)
            annotated = {**pair, "reject_reasons": reject, "review_flags": flags}
            reject_reasons.update(reject)
            flag_reasons.update(flags)
            if reject:
                rejected.append(annotated)
            else:
                good.append(pair)
                if flags:
                    flagged.append(annotated)

    (outdir / "train_candidate_64.jsonl").write_text(
        "".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in good),
        encoding="utf-8",
    )
    (outdir / "excluded_pairs.jsonl").write_text(
        "".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in rejected),
        encoding="utf-8",
    )

    # Include examples both inside and outside the automatic filter's reach.
    review_rows = []
    for category, pool, seed in (
        ("random_retained", good, 11),
        ("flagged_retained", flagged, 22),
        ("automatically_excluded", rejected, 33),
    ):
        for pair in sample_for_review(pool, args.review_per_group, seed):
            review_rows.append({
                "category": category,
                "english": pair["en"],
                "arabic": pair["ar"],
                "flags": ", ".join(pair.get("review_flags", [])),
                "rejection_reasons": ", ".join(pair.get("reject_reasons", [])),
                "human_alignment_rating_0_to_2": "",
                "notes": "",
            })
    with (outdir / "manual_review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "category", "english", "arabic", "flags", "rejection_reasons",
            "human_alignment_rating_0_to_2", "notes",
        ])
        w.writeheader()
        w.writerows(review_rows)

    summary = {
        "input": str(inp),
        "tokenizer": str(tok),
        "max_sequence_length": args.max_length,
        "examined": examined,
        "retained_candidate": len(good),
        "rejected": len(rejected),
        "flagged_but_retained": len(flagged),
        "rejection_reason_counts_overlapping": dict(reject_reasons),
        "review_flag_counts_overlapping": dict(flag_reasons),
        "human_review_rows": len(review_rows),
        "note": "Rules are imperfect. Retained does NOT mean correctly aligned. Review the CSV before training. This is training-only data.",
    }
    (outdir / "curation_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("\nTARJAMA AI — TRAIN-ONLY CURATION PILOT")
    print("=" * 53)
    for key in ("examined", "retained_candidate", "rejected", "flagged_but_retained", "human_review_rows"):
        print(f"{key}: {summary[key]}")
    print("\nOverlapping rejection reasons:")
    for reason, count in reject_reasons.most_common():
        print(f"  {reason}: {count}")
    print("\nReview flags (not automatically excluded):")
    for reason, count in flag_reasons.most_common():
        print(f"  {reason}: {count}")
    print(f"\nCandidate: {outdir / 'train_candidate_64.jsonl'}")
    print(f"Manual review: {outdir / 'manual_review.csv'}")
    print(f"Report: {outdir / 'curation_report.json'}")
    print("No validation or test files were opened or changed.")
    print("Caution: heuristics cannot detect all mistranslations.")


if __name__ == "__main__":
    main()
