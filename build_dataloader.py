
import json
from pathlib import Path

import sentencepiece as spm
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence


DATA_PATH = Path("data/processed/train_pilot.jsonl")
TOKENIZER_PATH = "artifacts/tarjama_spm_pilot.model"

MAX_LENGTH = 64
BATCH_SIZE = 16

sp = spm.SentencePieceProcessor(model_file=TOKENIZER_PATH)

PAD_ID = sp.pad_id()
BOS_ID = sp.bos_id()
EOS_ID = sp.eos_id()


class TranslationDataset(Dataset):
    def __init__(self, path, max_length=64):
        self.examples = []

        total = 0
        source_too_long = 0
        target_too_long = 0
        excluded = 0

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                pair = json.loads(line)
                total += 1

                # English encoder sequence.
                src = (
                    sp.encode(pair["en"], out_type=int)
                    + [EOS_ID]
                )

                # Arabic decoder sequence.
                tgt = (
                    [BOS_ID]
                    + sp.encode(pair["ar"], out_type=int)
                    + [EOS_ID]
                )

                if len(src) > max_length:
                    source_too_long += 1

                if len(tgt) > max_length:
                    target_too_long += 1

                # Do not truncate either sentence.
                if len(src) > max_length or len(tgt) > max_length:
                    excluded += 1
                    continue

                self.examples.append((
                    torch.tensor(src, dtype=torch.long),
                    torch.tensor(tgt, dtype=torch.long)
                ))

        print("\nDATASET REPORT")
        print("-" * 40)
        print("Examined:", total)
        print("Source over limit:", source_too_long)
        print("Target over limit:", target_too_long)
        print("Excluded pairs:", excluded)
        print("Retained pairs:", len(self.examples))

        if not self.examples:
            raise ValueError("No usable translation pairs found.")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def collate_translation(batch):
    sources, targets = zip(*batch)

    # Record true lengths before padding.
    src_lengths = torch.tensor(
        [len(src) for src in sources],
        dtype=torch.long
    )

    # Pad only to the longest sequence in this batch.
    src = pad_sequence(
        sources,
        batch_first=True,
        padding_value=PAD_ID
    )

    tgt = pad_sequence(
        targets,
        batch_first=True,
        padding_value=PAD_ID
    )

    # Teacher forcing:
    # Decoder input:  BOS, Arabic tokens
    # Expected output: Arabic tokens, EOS
    tgt_input = tgt[:, :-1]
    tgt_labels = tgt[:, 1:]

    # True indicates a padding position.
    src_padding_mask = (src == PAD_ID)
    tgt_padding_mask = (tgt_input == PAD_ID)

    # True indicates a future position to block.
    target_length = tgt_input.size(1)

    tgt_causal_mask = torch.triu(
        torch.ones(
            target_length,
            target_length,
            dtype=torch.bool
        ),
        diagonal=1
    )

    return {
        "src_ids": src,
        "src_lengths": src_lengths,
        "src_padding_mask": src_padding_mask,
        "tgt_input_ids": tgt_input,
        "tgt_labels": tgt_labels,
        "tgt_padding_mask": tgt_padding_mask,
        "tgt_causal_mask": tgt_causal_mask,
    }


def main():
    torch.manual_seed(42)

    dataset = TranslationDataset(
        DATA_PATH,
        max_length=MAX_LENGTH
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_translation,
        num_workers=0,
        generator=torch.Generator().manual_seed(42)
    )

    batch = next(iter(loader))

    print("\nFIRST BATCH")
    print("-" * 40)

    for name, tensor in batch.items():
        print(f"{name}: {tuple(tensor.shape)}")

    print("\nSample English token IDs:")
    print(batch["src_ids"][0].tolist())

    print("\nSample decoder input IDs:")
    print(batch["tgt_input_ids"][0].tolist())

    print("\nSample target label IDs:")
    print(batch["tgt_labels"][0].tolist())

    # Basic correctness checks.
    assert batch["src_ids"].size(0) == BATCH_SIZE
    assert batch["tgt_input_ids"].shape == batch["tgt_labels"].shape
    assert torch.all(batch["tgt_input_ids"][:, 0] == BOS_ID)

    print("\nAll batch checks passed!")


if __name__ == "__main__":
    main()
