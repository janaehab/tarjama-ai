
import json
import unicodedata
from pathlib import Path

import sentencepiece as spm
from datasets import load_dataset

MAX_LENGTH = 64

OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

Path("results").mkdir(exist_ok=True)

sp = spm.SentencePieceProcessor(
    model_file="artifacts/tarjama_spm_pilot.model"
)


def normalize(text):
    text = unicodedata.normalize("NFC", text or "")
    return " ".join(text.split())


# Load training pairs only for overlap checking.
train_pairs = set()

with open(
    OUT_DIR / "train_pilot.jsonl",
    encoding="utf-8"
) as f:
    for line in f:
        pair = json.loads(line)
        train_pairs.add((pair["en"], pair["ar"]))


# Use the official validation split.
validation = load_dataset(
    "Helsinki-NLP/opus-100",
    "ar-en",
    split="validation",
    streaming=True
)

total = 0
retained = 0
too_long = 0
empty = 0
train_overlap = 0

raw_path = OUT_DIR / "validation_original.jsonl"
filtered_path = OUT_DIR / "validation_64.jsonl"

with (
    raw_path.open("w", encoding="utf-8") as raw_file,
    filtered_path.open("w", encoding="utf-8") as filtered_file,
):
    for example in validation:
        pair = example["translation"]

        raw_en = pair["en"] or ""
        raw_ar = pair["ar"] or ""

        total += 1

        # Preserve the original reference text.
        raw_file.write(
            json.dumps(
                {"en": raw_en, "ar": raw_ar},
                ensure_ascii=False
            ) + "\n"
        )

        en = normalize(raw_en)
        ar = normalize(raw_ar)

        if not en or not ar:
            empty += 1
            continue

        if (en, ar) in train_pairs:
            train_overlap += 1

        src_length = len(sp.encode(en)) + 1
        tgt_length = len(sp.encode(ar)) + 2

        if src_length > MAX_LENGTH or tgt_length > MAX_LENGTH:
            too_long += 1
            continue

        filtered_file.write(
            json.dumps(
                {"en": en, "ar": ar},
                ensure_ascii=False
            ) + "\n"
        )

        retained += 1


report = {
    "total_validation_pairs": total,
    "compatible_pairs": retained,
    "empty_pairs": empty,
    "over_length_limit": too_long,
    "exact_overlap_with_training_pilot": train_overlap,
    "maximum_sequence_length": MAX_LENGTH,
    "coverage_percent": round(100 * retained / total, 2)
        if total else 0,
}

with open(
    "results/validation_prep_report.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(report, f, indent=2)

print("\nVALIDATION DATASET REPORT")
print("=" * 45)

for name, value in report.items():
    print(f"{name}: {value}")

print("\nOriginal validation:", raw_path)
print("64-token validation:", filtered_path)

if train_overlap:
    print("\nWARNING: Investigate training/validation overlap!")

print("\nValidation preparation complete!")
