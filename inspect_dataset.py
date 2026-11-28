
from datasets import load_dataset

# Stream examples instead of downloading the entire dataset.
dataset = load_dataset(
    "Helsinki-NLP/opus-100",
    "ar-en",
    split="train",
    streaming=True,
)

print("First 5 English-Arabic translation pairs:\n")

for i, example in enumerate(dataset.take(5), start=1):
    pair = example["translation"]

    english = pair["en"]
    arabic = pair["ar"]

    print(f"Example {i}")
    print("English:", english)
    print("Arabic: ", arabic)
    print("-" * 60)
