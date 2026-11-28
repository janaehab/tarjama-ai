
import json
import math
from pathlib import Path
import statistics

import sentencepiece as spm

DATA_PATH = Path("data/processed/train_pilot.jsonl")
TOKENIZER_PATH = "artifacts/tarjama_spm_pilot.model"

sp = spm.SentencePieceProcessor(
    model_file=TOKENIZER_PATH
)

source_lengths = []
target_lengths = []

unknown_tokens = 0
total_tokens = 0

# Analyze our prepared English-Arabic pairs.
with DATA_PATH.open("r", encoding="utf-8") as f:
    for line in f:
        pair = json.loads(line)

        # Encoder receives English + EOS.
        source_ids = (
            sp.encode(pair["en"], out_type=int)
            + [sp.eos_id()]
        )

        # Decoder receives BOS + Arabic + EOS.
        target_ids = (
            [sp.bos_id()]
            + sp.encode(pair["ar"], out_type=int)
            + [sp.eos_id()]
        )

        source_lengths.append(len(source_ids))
        target_lengths.append(len(target_ids))

        all_ids = source_ids + target_ids
        unknown_tokens += all_ids.count(sp.unk_id())
        total_tokens += len(all_ids)


def percentile(values, percent):
    ordered = sorted(values)

    # Nearest-rank percentile.
    index = math.ceil(len(ordered) * percent / 100) - 1

    return ordered[max(0, index)]


def summarize(name, values):
    print(f"\n{name}")
    print("-" * 40)
    print("Count:", len(values))
    print("Mean:", round(statistics.mean(values), 2))
    print("Median:", statistics.median(values))
    print("P90:", percentile(values, 90))
    print("P95:", percentile(values, 95))
    print("P99:", percentile(values, 99))
    print("Maximum:", max(values))


summarize("ENGLISH SOURCE LENGTHS", source_lengths)
summarize("ARABIC TARGET LENGTHS", target_lengths)

print("\nCANDIDATE MAXIMUM SEQUENCE LENGTHS")
print("-" * 40)

for max_len in [32, 48, 64, 96, 128]:
    source_too_long = sum(
        length > max_len for length in source_lengths
    )

    target_too_long = sum(
        length > max_len for length in target_lengths
    )

    total = len(source_lengths)

    print(
        f"Max {max_len:3d}: "
        f"Source exceeds = {source_too_long / total:.2%}, "
        f"Target exceeds = {target_too_long / total:.2%}"
    )

print("\nUNKNOWN TOKEN STATISTICS")
print("-" * 40)
print("Unknown token occurrences:", unknown_tokens)
print("Total token occurrences:", total_tokens)
print(
    "Unknown token percentage:",
    round(100 * unknown_tokens / total_tokens, 4),
    "%"
)
