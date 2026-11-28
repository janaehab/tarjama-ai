
from collections import Counter
from pathlib import Path
import json
import re
import unicodedata

from datasets import load_dataset

SAMPLE_SIZE = 10_000
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def normalize(text):
    # Standardize Unicode and remove extra whitespace.
    text = unicodedata.normalize("NFC", text or "")
    return " ".join(text.split())

dataset = load_dataset(
    "Helsinki-NLP/opus-100",
    "ar-en",
    split="train",
    streaming=True,
)

dataset = dataset.shuffle(seed=42, buffer_size=2000)

stats = Counter()
seen = set()

clean_path = OUTPUT_DIR / "train_pilot.jsonl"
flagged_path = OUTPUT_DIR / "flagged_pilot.jsonl"

with (
    open(clean_path, "w", encoding="utf-8") as clean_file,
    open(flagged_path, "w", encoding="utf-8") as flagged_file,
):
    for example in dataset.take(SAMPLE_SIZE):
        pair = example["translation"]

        en = normalize(pair["en"])
        ar = normalize(pair["ar"])

        stats["examined"] += 1

        reasons = []

        if not en or not ar:
            reasons.append("empty")

        if not re.search(r"[A-Za-z]", en):
            reasons.append("missing_english_script")

        if not re.search(r"[\u0621-\u064A]", ar):
            reasons.append("missing_arabic_script")

        if max(len(en), len(ar)) > 250:
            reasons.append("too_long")

        key = (en, ar)

        if key in seen:
            reasons.append("duplicate")
        else:
            seen.add(key)

        # Suspicious length ratios are flagged, but not
        # automatically removed.
        if en and ar:
            ratio = len(en) / len(ar)

            if ratio > 3 or ratio < 1 / 3:
                stats["length_ratio_flagged"] += 1

                flagged_file.write(
                    json.dumps(
                        {
                            "en": en,
                            "ar": ar,
                            "reason": "length_ratio"
                        },
                        ensure_ascii=False
                    ) + "\n"
                )

        if reasons:
            stats["excluded"] += 1

            for reason in reasons:
                stats[f"excluded_{reason}"] += 1

            continue

        clean_file.write(
            json.dumps(
                {"en": en, "ar": ar},
                ensure_ascii=False
            ) + "\n"
        )

        stats["retained"] += 1

print("\nPREPROCESSING REPORT")
print("=" * 45)

for name, count in stats.items():
    print(f"{name}: {count}")

retention = 100 * stats["retained"] / stats["examined"]
print(f"\nRetention rate: {retention:.2f}%")

print(f"\nClean pairs saved to: {clean_path}")
print(f"Flagged pairs saved to: {flagged_path}")
