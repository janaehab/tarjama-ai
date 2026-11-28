"""Attention-based English->Arabic GRU seq2seq model for Tarjama AI.

This module defines the architecture only. It does not train a model or
claim any translation quality. It expects the batch format from
build_dataloader.py.
"""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class Encoder(nn.Module):
    """Bidirectional GRU with a projected initial decoder state."""

    def __init__(self, vocab_size=4000, embedding_dim=128, hidden_dim=128, pad_id=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.gru = nn.GRU(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.bridge = nn.Linear(2 * hidden_dim, hidden_dim)

    def forward(self, src_ids, src_lengths):
        embedded = self.embedding(src_ids)
        packed = pack_padded_sequence(
            embedded, src_lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_outputs, final_states = self.gru(packed)
        outputs, _ = pad_packed_sequence(
            packed_outputs, batch_first=True, total_length=src_ids.size(1)
        )
        # Last forward and backward encoder states -> decoder initial state.
        combined = torch.cat((final_states[-2], final_states[-1]), dim=-1)
        decoder_initial = torch.tanh(self.bridge(combined))
        return outputs, decoder_initial


class AdditiveAttention(nn.Module):
    """Bahdanau-style additive attention over encoder output positions."""

    def __init__(self, hidden_dim=128):
        super().__init__()
        self.query_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key_projection = nn.Linear(2 * hidden_dim, hidden_dim, bias=False)
        self.score_projection = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, decoder_state, encoder_outputs, src_padding_mask):
        query = self.query_projection(decoder_state).unsqueeze(1)
        keys = self.key_projection(encoder_outputs)
        scores = self.score_projection(torch.tanh(query + keys)).squeeze(-1)
        scores = scores.masked_fill(src_padding_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights


class Decoder(nn.Module):
    def __init__(self, vocab_size=4000, embedding_dim=128, hidden_dim=128, pad_id=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.attention = AdditiveAttention(hidden_dim)
        self.gru = nn.GRU(embedding_dim + 2 * hidden_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim + 2 * hidden_dim + embedding_dim, vocab_size)

    def forward_step(self, token_ids, state, encoder_outputs, src_padding_mask):
        embedding = self.embedding(token_ids)
        context, attention_weights = self.attention(
            state, encoder_outputs, src_padding_mask
        )
        recurrent_input = torch.cat((embedding, context), dim=-1).unsqueeze(1)
        recurrent_output, next_state = self.gru(recurrent_input, state.unsqueeze(0))
        logits = self.output(
            torch.cat((recurrent_output.squeeze(1), context, embedding), dim=-1)
        )
        return logits, next_state.squeeze(0), attention_weights


class GRUTranslator(nn.Module):
    """Teacher-forced forward pass. Autoregressive inference comes later."""

    def __init__(self, vocab_size=4000, embedding_dim=128, hidden_dim=128, pad_id=0):
        super().__init__()
        self.encoder = Encoder(vocab_size, embedding_dim, hidden_dim, pad_id)
        self.decoder = Decoder(vocab_size, embedding_dim, hidden_dim, pad_id)

    def forward(self, batch, return_attention=False):
        encoded, decoder_state = self.encoder(batch["src_ids"], batch["src_lengths"])
        predictions, attentions = [], []
        # tgt_input_ids contains BOS + gold Arabic tokens (teacher forcing).
        for t in range(batch["tgt_input_ids"].size(1)):
            logits, decoder_state, weights = self.decoder.forward_step(
                batch["tgt_input_ids"][:, t], decoder_state,
                encoded, batch["src_padding_mask"]
            )
            predictions.append(logits)
            if return_attention:
                attentions.append(weights)
        all_logits = torch.stack(predictions, dim=1)
        if return_attention:
            return all_logits, torch.stack(attentions, dim=1)
        return all_logits
