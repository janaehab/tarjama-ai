"""Offline checks for decoding configuration and source-token limit."""

import torch
import pytest

from app.service import InputTooLongError, MarianTranslator


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    def __init__(self, length=8):
        self.length = length
        self.received_text = None

    def __call__(self, text, **kwargs):
        self.received_text = text
        return FakeBatch(input_ids=torch.ones((1, self.length), dtype=torch.long))

    def batch_decode(self, output_ids, skip_special_tokens):
        assert skip_special_tokens is True
        return ["لدينا قواعد."]


class FakeModel:
    def __init__(self):
        self.options = None

    def generate(self, **kwargs):
        self.options = kwargs
        return torch.tensor([[2, 5, 3]])


def test_translation_uses_arabic_prefix_and_greedy_decoding():
    tokenizer = FakeTokenizer()
    model = FakeModel()
    translator = MarianTranslator(tokenizer, model, torch.device("cpu"))
    result = translator.translate("We have rules.")
    assert tokenizer.received_text == ">>ara<< We have rules."
    assert model.options["num_beams"] == 1
    assert model.options["do_sample"] is False
    assert model.options["max_new_tokens"] == 96
    assert result.translated_text == "لدينا قواعد."
    assert result.source_tokens == 8


def test_too_many_model_tokens_rejected_before_generation():
    tokenizer = FakeTokenizer(length=257)
    model = FakeModel()
    translator = MarianTranslator(tokenizer, model, torch.device("cpu"))
    with pytest.raises(InputTooLongError):
        translator.translate("a long input")
    assert model.options is None
