
import json
from pathlib import Path

import sentencepiece as spm

DATA_PATH = Path("data/processed/train_pilot.jsonl")
CORPUS_PATH = Path("data/processed/tokenizer_corpus.txt")
MODEL_DIR = Path("artifacts")
MODEL_PREFIX = MODEL_DIR / "tarjama_spm_pilot"

VOCAB_SIZE = 4000

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Step 1: Write a bilingual training corpus.
# We use training data only, never validation or test.
sentences = 0

with (
    DATA_PATH.open("r", encoding="utf-8") as source,
    CORPUS_PATH.open("w", encoding="utf-8") as output,
):
    for line in source:
        pair = json.loads(line)

        for language in ("en", "ar"):
            text = pair[language].strip()

            if text:
                output.write(text + "\n")
                sentences += 1

print(f"Training sentences: {sentences}")

# Step 2: Train the tokenizer.
spm.SentencePieceTrainer.train(
    input=str(CORPUS_PATH),
    model_prefix=str(MODEL_PREFIX),
    vocab_size=VOCAB_SIZE,
    model_type="unigram",
    character_coverage=1.0,
    normalization_rule_name="identity",
    pad_id=0,
    unk_id=1,
    bos_id=2,
    eos_id=3,
    hard_vocab_limit=False,
)

# Step 3: Load the trained tokenizer.
tokenizer = spm.SentencePieceProcessor(
    model_file=str(MODEL_PREFIX) + ".model"
)

print("\nTOKENIZER INFORMATION")
print("=" * 45)

print("Vocabulary size:", tokenizer.vocab_size())
print("PAD ID:", tokenizer.pad_id())
print("UNK ID:", tokenizer.unk_id())
print("BOS ID:", tokenizer.bos_id())
print("EOS ID:", tokenizer.eos_id())

# Step 4: Inspect how it processes actual examples.
with DATA_PATH.open("r", encoding="utf-8") as f:
    example = json.loads(f.readline())

for language in ("en", "ar"):
    text = example[language]

    pieces = tokenizer.encode(text, out_type=str)
    ids = tokenizer.encode(text, out_type=int)
    reconstructed = tokenizer.decode(ids)

    print(f"\n{language.upper()} EXAMPLE")
    print("Original:", text)
    print("Subword pieces:", pieces)
    print("Token IDs:", ids)
    print("Decoded:", reconstructed)
    print("Round-trip match:", reconstructed == text)

print("\nTokenizer saved to:", str(MODEL_PREFIX) + ".model")
