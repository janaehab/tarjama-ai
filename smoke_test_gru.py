"""Run a GRU forward/backward correctness check using a real data batch."""

import torch
from torch import nn
from torch.utils.data import DataLoader

from build_dataloader import (
    TranslationDataset, collate_translation, DATA_PATH, MAX_LENGTH, PAD_ID, sp
)
from gru_model import GRUTranslator


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)

    dataset = TranslationDataset(DATA_PATH, max_length=MAX_LENGTH)
    loader = DataLoader(dataset, batch_size=4, shuffle=False,
                        collate_fn=collate_translation, num_workers=0)
    batch = next(iter(loader))

    model = GRUTranslator(vocab_size=sp.vocab_size(), pad_id=PAD_ID)
    logits, attention = model(batch, return_attention=True)

    expected_shape = (*batch["tgt_labels"].shape, sp.vocab_size())
    assert logits.shape == expected_shape, (logits.shape, expected_shape)
    assert attention.shape == (
        batch["src_ids"].size(0), batch["tgt_input_ids"].size(1),
        batch["src_ids"].size(1)
    )
    assert torch.isfinite(logits).all(), "Non-finite model output"

    # Every attention row is a distribution over source positions.
    assert torch.allclose(attention.sum(-1), torch.ones_like(attention.sum(-1)), atol=1e-5)
    masked = batch["src_padding_mask"][:, None, :].expand_as(attention)
    if masked.any():
        assert attention.masked_select(masked).abs().max().item() < 1e-6

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    loss = criterion(logits.reshape(-1, logits.size(-1)), batch["tgt_labels"].reshape(-1))
    assert torch.isfinite(loss), "Non-finite training loss"
    loss.backward()
    gradient_sum = sum(p.grad.abs().sum().item()
                       for p in model.parameters() if p.grad is not None)
    assert gradient_sum > 0, "No gradients reached model parameters"

    print("Vocabulary size:", sp.vocab_size())
    print("Source tensor:", tuple(batch["src_ids"].shape))
    print("Decoder input:", tuple(batch["tgt_input_ids"].shape))
    print("Output logits:", tuple(logits.shape))
    print("Attention weights:", tuple(attention.shape))
    print("Initial loss:", round(loss.item(), 4))
    print("Gradient absolute sum:", round(gradient_sum, 4))
    print("PASS: shapes, finite outputs, attention masking, loss and backward pass")
    print("Note: passing a smoke test does NOT prove translation quality.")


if __name__ == "__main__":
    main()
