
from collections import Counter
from pathlib import Path
import json
import re

from datasets import load_dataset

SAMPLE_SIZE = 10_000

dataset = load_dataset(
    "Helsinki-NLP/opus-100",
    "ar-en",
    split="train",
    streaming=True,
)

# Approximately shuffle the streaming data using
# a reproducible random seed.
dataset = dataset.shuffle(seed=42, buffer_size=2000)

stats = Counter()
seen_pairs = set()
flagged_examples = []

english_word_total = 0
arabic_word_total = 0

for example in dataset.take(SAMPLE_SIZE):
    pair = example["translation"]

    en = " ".join((pair["en"] or "").split())
    ar = " ".join((pair["ar"] or "").split())

    stats["total_pairs"] += 1

    english_word_total += len(en.split())
    arabic_word_total += len(ar.split())

    reasons = []

    if not en or not ar:
        stats["empty_pairs"] += 1
        reasons.append("Empty sentence")

    key = (en, ar)

    if key in seen_pairs:
        stats["exact_duplicates"] += 1
        reasons.append("Duplicate")
    else:
        seen_pairs.add(key)

    if not re.search(r"[A-Za-z]", en):
        stats["english_script_warning"] += 1
        reasons.append("No English letters")

    if not re.search(r"[\u0621-\u064A]", ar):
        stats["arabic_script_warning"] += 1
        reasons.append("No Arabic letters")

    if len(en.split()) <= 2 or len(ar.split()) <= 2:
        stats["short_pairs"] += 1

    if max(len(en), len(ar)) > 250:
        stats["long_pairs"] += 1
        reasons.append("Very long sentence")

    if en and ar:
        ratio = len(en) / len(ar)

        if ratio > 3 or ratio < 1 / 3:
            stats["length_ratio_warnings"] += 1
            reasons.append("Unusual length ratio")

    if reasons and len(flagged_examples) < 8:
        flagged_examples.append({
            "english": en[:180],
            "arabic": ar[:180],
            "reasons": reasons,
        })

n = stats["total_pairs"]

report = {
    "sample_size": n,
    "sampling": "Streaming buffer shuffle, seed 42",
    "statistics": dict(stats),
    "average_english_words": round(english_word_total / n, 2),
    "average_arabic_words": round(arabic_word_total / n, 2),
    "flagged_examples": flagged_examples,
}

Path("results").mkdir(exist_ok=True)

with open("results/dataset_audit.json", "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

print("\nDATASET QUALITY AUDIT")
print("=" * 45)

for key, value in stats.items():
    print(f"{key}: {value}")

print("\nAverage English words:", report["average_english_words"])
print("Average Arabic words:", report["average_arabic_words"])

print("\nPOTENTIALLY PROBLEMATIC EXAMPLES")
print("=" * 45)

for item in flagged_examples:
    print("\nEnglish:", item["english"])
    print("Arabic: ", item["arabic"])
    print("Flags:  ", ", ".join(item["reasons"]))

print("\nSaved report to results/dataset_audit.json")
