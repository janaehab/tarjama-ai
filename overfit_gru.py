"""Tiny-batch memorization diagnostic for Tarjama AI's GRU translator.

Run from the tarjama-ai project directory after smoke_test_gru.py passes:
    python overfit_gru.py

This is NOT a translation-quality evaluation. It checks whether the architecture,
teacher-forcing targets, gradients, and greedy decoding can learn four examples.
No model checkpoint is saved; a memorized four-example model is not useful for deployment.
"""

import json
import re
from pathlib import Path

import torch
from torch import nn

from build_dataloader import (
    TranslationDataset,
    collate_translation,
    DATA_PATH,
    PAD_ID,
    BOS_ID,
    EOS_ID,
    sp,
)
from gru_model import GRUTranslator


SEED = 42
NUM_EXAMPLES = 4
MAX_EXAMPLE_LENGTH = 20  # Short examples make a CPU diagnostic quick.
MAX_STEPS = 400
LOG_EVERY = 25
LEARNING_RATE = 0.003
MAX_DECODE_STEPS = 30


def select_examples(dataset):
    """Pick four distinct, short, script-appropriate examples deterministically."""
    chosen = []
    seen_sources = set()
    for src, tgt in dataset:
        if not (5 <= len(src) <= MAX_EXAMPLE_LENGTH):
            continue
        if not (5 <= len(tgt) <= MAX_EXAMPLE_LENGTH):
            continue
        source_text = sp.decode(src[:-1].tolist())
        target_text = sp.decode(tgt[1:-1].tolist())
        if not re.search(r"[A-Za-z]", source_text):
            continue
        if not re.search(r"[\u0621-\u064A]", target_text):
            continue
        key = tuple(src.tolist())
        if key in seen_sources:
            continue
        seen_sources.add(key)
        chosen.append((src, tgt))
        if len(chosen) == NUM_EXAMPLES:
            break
    if len(chosen) < NUM_EXAMPLES:
        raise RuntimeError("Could not find four short, distinct translation examples.")
    return chosen


def token_accuracy(logits, labels):
    valid = labels.ne(PAD_ID)
    return (logits.argmax(dim=-1)[valid] == labels[valid]).float().mean().item()


def expected_ids(tgt):
    """The gold generated sequence is target without BOS, including EOS."""
    ids = tgt.tolist()[1:]
    return ids[: ids.index(EOS_ID) + 1]


@torch.no_grad()
def greedy_decode(model, batch):
    model.eval()
    encoder_outputs, state = model.encoder(batch["src_ids"], batch["src_lengths"])
    batch_size = batch["src_ids"].size(0)
    next_input = torch.full((batch_size,), BOS_ID, dtype=torch.long)
    finished = [False] * batch_size
    sequences = [[] for _ in range(batch_size)]

    for _ in range(MAX_DECODE_STEPS):
        logits, state, _ = model.decoder.forward_step(
            next_input, state, encoder_outputs, batch["src_padding_mask"]
        )
        next_input = logits.argmax(dim=-1)
        for i, token in enumerate(next_input.tolist()):
            if not finished[i]:
                sequences[i].append(token)
                if token == EOS_ID:
                    finished[i] = True
        if all(finished):
            break
    return sequences


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)

    dataset = TranslationDataset(DATA_PATH, max_length=64)
    examples = select_examples(dataset)
    batch = collate_translation(examples)

    print("\nTINY-BATCH OVERFITTING DIAGNOSTIC")
    print("=" * 48)
    print(f"Examples: {len(examples)} | Vocabulary: {sp.vocab_size()}")
    print(f"Batch shapes: source={tuple(batch['src_ids'].shape)}, target={tuple(batch['tgt_labels'].shape)}")
    print("\nTraining examples (not validation examples):")
    for i, (src, tgt) in enumerate(examples, 1):
        print(f" {i}. EN: {sp.decode(src[:-1].tolist())}")
        print(f"    AR: {sp.decode(tgt[1:-1].tolist())}")

    model = GRUTranslator(vocab_size=sp.vocab_size(), pad_id=PAD_ID)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    reached_target = False
    last_stats = {}
    for step in range(1, MAX_STEPS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch)
        labels = batch["tgt_labels"]
        loss = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite training loss at step {step}.")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step == 1 or step % LOG_EVERY == 0 or step == MAX_STEPS:
            # Evaluate with the updated parameters, not the pre-update logits.
            model.eval()
            with torch.no_grad():
                updated_logits = model(batch)
                updated_loss = criterion(
                    updated_logits.reshape(-1, updated_logits.size(-1)),
                    labels.reshape(-1)
                ).item()
                accuracy = token_accuracy(updated_logits, labels)
                generated = greedy_decode(model, batch)
                exact_matches = sum(
                    tokens == expected_ids(tgt) for tokens, (_, tgt) in zip(generated, examples)
                )
            print(
                f"Step {step:>3}/{MAX_STEPS}: "
                f"loss={updated_loss:.4f} | "
                f"teacher-forced token accuracy={accuracy:.1%} | "
                f"greedy exact matches={exact_matches}/{NUM_EXAMPLES}"
            )
            last_stats = {
                "steps": step,
                "loss": round(updated_loss, 6),
                "teacher_forced_token_accuracy": round(accuracy, 6),
                "greedy_exact_matches": exact_matches,
                "example_count": NUM_EXAMPLES,
            }
            if exact_matches == NUM_EXAMPLES and updated_loss < 0.05:
                reached_target = True
                break

    print("\nGREEDY-DECODED TRANSLATIONS")
    print("=" * 48)
    generated = greedy_decode(model, batch)
    for i, (tokens, (_, gold)) in enumerate(zip(generated, examples), 1):
        predicted = sp.decode([token for token in tokens if token != EOS_ID])
        target = sp.decode(gold[1:-1].tolist())
        print(f"{i}. Expected:  {target}")
        print(f"   Generated: {predicted}")
        print(f"   Exact token sequence match: {tokens == expected_ids(gold)}")

    print("\nRESULT")
    if reached_target:
        print("PASS: model memorized four examples using real autoregressive decoding.")
    else:
        print("NOT YET PASSED: review losses and generations before changing the architecture.")
    print("This checks learnability on FOUR training pairs, not translation quality or generalization.")

    result_path = Path("results/gru_tiny_overfit.json")
    result_path.parent.mkdir(exist_ok=True, parents=True)
    result_path.write_text(
        json.dumps({"passed": reached_target, **last_stats}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved diagnostic summary: {result_path}")


if __name__ == "__main__":
    main()
