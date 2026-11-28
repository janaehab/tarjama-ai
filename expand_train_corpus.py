"""Create a reproducible larger OPUS-100 English→Arabic training snapshot.

Only reads the official OPUS-100 training split. It does not train a tokenizer,
filter for model sequence length, or modify the validation/test data.

Run:
    python expand_train_corpus.py --sample-size 50000

All outputs are written as temporary files and renamed only after success.
If a network error interrupts the stream, re-run the command to start afresh.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

DATASET = "Helsinki-NLP/opus-100"
CONFIG = "ar-en"
# This is the dataset revision previously seen in our OPUS-100 download logs.
REVISION = "805090dc28bf78897da9641cdf08b61287580df9"
SEED = 42
BUFFER_SIZE = 10_000

ENGLISH = re.compile(r"[A-Za-z]")
ARABIC = re.compile(r"[\u0621-\u064A]")


def normalize(value):
    return " ".join(unicodedata.normalize("NFC", value or "").split())


def numeric_tokens(text):
    # Treat Arabic-Indic and Western decimal digits alike for coarse warnings.
    digits = []
    for char in text:
        if char.isdecimal():
            digits.append(str(unicodedata.decimal(char)))
        else:
            digits.append(char)
    return re.findall(r"\d+(?:[.,]\d+)*", "".join(digits))


def classify(pair, seen):
    en, ar = normalize(pair.get("en")), normalize(pair.get("ar"))
    failures = []
    if not en or not ar:
        failures.append("empty")
    if not ENGLISH.search(en):
        failures.append("missing_english_script")
    if not ARABIC.search(ar):
        failures.append("missing_arabic_script")
    key = (en, ar)
    if key in seen:
        failures.append("exact_duplicate")
    else:
        seen.add(key)

    flags = []
    if en and ar:
        ratio = len(en) / len(ar)
        if ratio > 3 or ratio < 1 / 3:
            flags.append("extreme_character_length_ratio")
        elif ratio > 2 or ratio < 0.5:
            flags.append("moderate_character_length_ratio")
        if numeric_tokens(en) != numeric_tokens(ar) and (numeric_tokens(en) or numeric_tokens(ar)):
            flags.append("numbers_differ_check_manually")
        if re.search(r"[A-Za-z]{2,}", ar):
            flags.append("latin_letters_in_arabic")

    return en, ar, failures, flags


def write_jsonl(handle, obj):
    handle.write(json.dumps(obj, ensure_ascii=False) + "\n")


def process_rows(rows, sample_size, directory, *, log_every=5_000):
    directory.mkdir(parents=True, exist_ok=True)
    files = {
        "base": directory / "train_base.jsonl",
        "flagged": directory / "quality_flags.jsonl",
        "excluded": directory / "basic_exclusions.jsonl",
    }
    temp = {key: path.with_suffix(path.suffix + ".partial") for key, path in files.items()}
    stats = Counter()
    seen = set()
    try:
        with (temp["base"].open("w", encoding="utf-8") as base,
              temp["flagged"].open("w", encoding="utf-8") as flagged,
              temp["excluded"].open("w", encoding="utf-8") as excluded):
            for idx, record in enumerate(rows):
                if idx >= sample_size:
                    break
                translation = record["translation"]
                en, ar, failures, flags = classify(translation, seen)
                stats["examined"] += 1
                if failures:
                    stats["excluded"] += 1
                    for reason in failures:
                        stats["excluded_" + reason] += 1
                    write_jsonl(excluded, {"index": idx, "en": en, "ar": ar, "reasons": failures})
                else:
                    stats["retained"] += 1
                    write_jsonl(base, {"en": en, "ar": ar, "index": idx})
                    if flags:
                        stats["flagged_but_retained"] += 1
                        for reason in flags:
                            stats["flag_" + reason] += 1
                        write_jsonl(flagged, {"index": idx, "en": en, "ar": ar, "flags": flags})
                if log_every and stats["examined"] % log_every == 0:
                    print(f"Examined {stats['examined']:,} | retained {stats['retained']:,}", flush=True)
        if stats["examined"] != sample_size:
            raise RuntimeError(f"Only received {stats['examined']} of requested {sample_size} rows.")
        for key, path in files.items():
            temp[key].replace(path)
    except Exception:
        for path in temp.values():
            path.unlink(missing_ok=True)
        raise

    h = sha256()
    with files["base"].open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    report = {
        "source": DATASET,
        "configuration": CONFIG,
        "source_split": "train",
        "source_revision": REVISION,
        "streaming_shuffle_seed": SEED,
        "shuffle_buffer_size": BUFFER_SIZE,
        "selection": "first N examples after buffer shuffle; not a uniform sample of full corpus",
        "sample_size_requested": sample_size,
        "counts": dict(sorted(stats.items())),
        "base_sha256": h.hexdigest(),
        "policy": "Only empty, missing-script, and exact-duplicate examples excluded. All length/numeric warnings retained.",
        "validation_and_test_used": False,
    }
    report_path = directory / "expansion_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=50_000)
    parser.add_argument("--output-dir", default="data/expanded_50k")
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("--sample-size must be positive")

    from datasets import load_dataset

    data = load_dataset(DATASET, CONFIG, split="train", streaming=True, revision=REVISION)
    data = data.shuffle(seed=SEED, buffer_size=BUFFER_SIZE)
    report = process_rows(data, args.sample_size, Path(args.output_dir))
    print("\nTRAIN-ONLY EXPANSION COMPLETE")
    for key, value in report["counts"].items():
        print(f"{key}: {value}")
    print("\nSaved:", args.output_dir)
    print("SHA-256:", report["base_sha256"])
    print("No validation/test data were accessed.")


if __name__ == "__main__":
    main()
