"""Evaluate autoregressive English->Arabic translations from a GRU checkpoint.

Install: python -m pip install sacrebleu
Run:
  python evaluate_gru.py --checkpoint artifacts/gru_smoke/best_gru.pt \
      --validation data/processed/validation_64.jsonl --limit 128 \
      --output results/gru_smoke_generation.json

This is a small *pilot* on the length-filtered validation split, NOT a test score.
"""
import argparse
import hashlib
import json
from pathlib import Path

import sentencepiece as spm
import torch
from sacrebleu.metrics import BLEU, CHRF

from gru_model import GRUTranslator


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="artifacts/gru_smoke/best_gru.pt")
    p.add_argument("--validation", default="data/processed/validation_64.jsonl")
    p.add_argument("--tokenizer", default="artifacts/tarjama_spm_pilot.model")
    p.add_argument("--limit", type=int, default=128,
                   help="Number of validation pairs; 0 uses all eligible pairs")
    p.add_argument("--seed", type=int, default=43,
                   help="43 matches train_gru.py's seeded validation-subset selection")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-decode-steps", type=int, default=64)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--output", default="results/gru_smoke_generation.json")
    a = p.parse_args()
    if a.limit < 0 or a.batch_size < 1 or a.max_decode_steps < 1 or a.threads < 1:
        p.error("limit must be >= 0 and batch size, decode steps and threads must be >= 1")
    return a


def load_validation(path, tokenizer, max_length):
    kept, skipped = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            pair = json.loads(line)
            en, ar = pair["en"], pair["ar"]
            source = tokenizer.encode(en, out_type=int) + [tokenizer.eos_id()]
            target_len = len(tokenizer.encode(ar, out_type=int)) + 2
            if len(source) > max_length or target_len > max_length:
                skipped += 1
                continue
            kept.append({"en": en, "ar": ar, "source": source})
    if not kept:
        raise ValueError("No eligible validation examples")
    return kept, skipped


def choose_subset(examples, limit, seed):
    # Same torch.randperm selection as train_gru.py's choose_subset().
    if limit == 0 or limit >= len(examples):
        return examples
    order = torch.randperm(len(examples), generator=torch.Generator().manual_seed(seed))[:limit]
    return [examples[i] for i in order.tolist()]


@torch.inference_mode()
def greedy_batch(model, examples, tokenizer, max_steps):
    batch_size = len(examples)
    pad, bos, eos = tokenizer.pad_id(), tokenizer.bos_id(), tokenizer.eos_id()
    lengths = torch.tensor([len(ex["source"]) for ex in examples], dtype=torch.long)
    src = torch.full((batch_size, int(lengths.max().item())), pad, dtype=torch.long)
    for i, example in enumerate(examples):
        src[i, :len(example["source"])] = torch.tensor(example["source"], dtype=torch.long)
    mask = src.eq(pad)
    memory, state = model.encoder(src, lengths)
    next_token = torch.full((batch_size,), bos, dtype=torch.long)
    finished = [False] * batch_size
    predictions = [[] for _ in examples]
    emitted_pad_or_bos = [False] * batch_size
    for _ in range(max_steps):
        logits, state, _ = model.decoder.forward_step(next_token, state, memory, mask)
        next_token = logits.argmax(dim=-1)
        new_tokens = next_token.tolist()
        for i, tok in enumerate(new_tokens):
            if finished[i]:
                continue
            if tok == eos:
                finished[i] = True
            else:
                predictions[i].append(tok)
                if tok == pad or tok == bos:
                    emitted_pad_or_bos[i] = True
        if all(finished):
            break
        # Already finished sequences remain batched, but their outputs are ignored.
        next_token = torch.tensor([eos if done else tok for done, tok in zip(finished, new_tokens)])
    return [
        {
            "prediction": tokenizer.decode(seq),
            "ended_with_eos": finished[i],
            "emitted_pad_or_bos": emitted_pad_or_bos[i],
            "generated_token_count_excluding_eos": len(seq),
        }
        for i, seq in enumerate(predictions)
    ]


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    tokenizer = spm.SentencePieceProcessor(model_file=args.tokenizer)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    expected_hash = config.get("tokenizer_sha256")
    actual_hash = file_sha256(args.tokenizer)
    if expected_hash and expected_hash != actual_hash:
        raise ValueError("Tokenizer differs from the one used to train this checkpoint")
    if tokenizer.vocab_size() != config["vocab_size"]:
        raise ValueError("Checkpoint vocabulary size does not match tokenizer")

    model = GRUTranslator(
        vocab_size=tokenizer.vocab_size(),
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        pad_id=tokenizer.pad_id(),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    all_examples, skipped = load_validation(args.validation, tokenizer, config["max_length"])
    selected = choose_subset(all_examples, args.limit, args.seed)
    decoded = []
    for start in range(0, len(selected), args.batch_size):
        batch = selected[start:start + args.batch_size]
        decoded.extend(greedy_batch(model, batch, tokenizer, args.max_decode_steps))
        print(f"Generated {len(decoded)}/{len(selected)} translations", flush=True)

    rows = [
        {"english": ex["en"], "reference_arabic": ex["ar"], **gen}
        for ex, gen in zip(selected, decoded)
    ]
    hypotheses = [r["prediction"] for r in rows]
    references = [r["reference_arabic"] for r in rows]
    bleu_metric = BLEU(tokenize="13a")
    chrf_metric = CHRF(word_order=0)
    bleu = bleu_metric.corpus_score(hypotheses, [references])
    chrf = chrf_metric.corpus_score(hypotheses, [references])
    result = {
        "scope": "PILOT: autoregressive greedy generation on length-filtered OPUS-100 validation pairs",
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint["epoch"],
        "validation_file": str(args.validation),
        "validation_file_sha256": file_sha256(args.validation),
        "eligible_validation_pairs": len(all_examples),
        "skipped_overlength_from_input_file": skipped,
        "evaluated_pairs": len(selected),
        "selection_seed": args.seed,
        "selection": "torch.randperm like train_gru.py; 0 limit evaluates all eligible pairs",
        "max_generation_steps": args.max_decode_steps,
        "bleu": round(float(bleu.score), 4),
        "bleu_signature": str(bleu_metric.get_signature()),
        "chrf": round(float(chrf.score), 4),
        "chrf_signature": str(chrf_metric.get_signature()),
        "ended_with_eos": sum(int(r["ended_with_eos"]) for r in rows),
        "emitted_pad_or_bos": sum(int(r["emitted_pad_or_bos"]) for r in rows),
        "examples": rows,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nGRU FREE-RUNNING GENERATION EVALUATION (PILOT)")
    print(f"Validation pairs scored: {len(rows)}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"BLEU: {bleu.score:.2f} | chrF: {chrf.score:.2f}")
    print(f"Generated EOS: {result['ended_with_eos']}/{len(rows)}")
    print(f"Emitted PAD/BOS: {result['emitted_pad_or_bos']}/{len(rows)}")
    print("\nFIRST 5 TRANSLATIONS")
    for row in rows[:5]:
        print("EN:", row["english"])
        print("REF:", row["reference_arabic"])
        print("HYP:", row["prediction"] or "[EMPTY]")
        print("-")
    print("\nSaved:", output)
    print("NOT a held-out test result. The checkpoint was selected on validation NLL;")
    print("this small subset is for diagnosis, not a CV performance claim.")


if __name__ == "__main__":
    main()
