"""Model loading and deterministic MarianMT inference.

The model is downloaded on the first /translate call, cached for future calls,
then reused. No local checkpoint or custom pilot tokenizer is required.
"""

from dataclasses import dataclass
from functools import lru_cache

import torch

MODEL_ID = "Helsinki-NLP/opus-mt-en-ar"
TARGET_LANGUAGE_PREFIX = ">>ara<< "  # Required by this multilingual-target Marian model.
MAX_SOURCE_TOKENS = 256
MAX_NEW_TOKENS = 96


class InputTooLongError(ValueError):
    """Raised when input exceeds the model's supported API input cap."""


@dataclass(frozen=True)
class TranslationResult:
    translated_text: str
    source_tokens: int
    device: str


class MarianTranslator:
    def __init__(self, tokenizer, model, device: torch.device):
        self.tokenizer = tokenizer
        self.model = model
        self.device = device

    def translate(self, text: str) -> TranslationResult:
        # Do not silently truncate: reject long requests with a helpful error.
        prefixed_text = TARGET_LANGUAGE_PREFIX + text
        tokens = self.tokenizer(prefixed_text, return_tensors="pt", truncation=False)
        source_tokens = int(tokens["input_ids"].shape[1])
        if source_tokens > MAX_SOURCE_TOKENS:
            raise InputTooLongError(
                f"Input is {source_tokens} model tokens; maximum is "
                f"{MAX_SOURCE_TOKENS}. Split the text into shorter sentences."
            )

        tokens = tokens.to(self.device)
        with torch.inference_mode():
            output_ids = self.model.generate(
                **tokens,
                num_beams=1,       # Match final project evaluation.
                do_sample=False,
                max_new_tokens=MAX_NEW_TOKENS,
            )
        translated_text = self.tokenizer.batch_decode(
            output_ids, skip_special_tokens=True
        )[0].strip()
        return TranslationResult(
            translated_text=translated_text,
            source_tokens=source_tokens,
            device=self.device.type,
        )


@lru_cache(maxsize=1)
def get_translator() -> MarianTranslator:
    """Load the selected *original pretrained* checkpoint once per process."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    model = model.to(device).eval()
    return MarianTranslator(tokenizer=tokenizer, model=model, device=device)
