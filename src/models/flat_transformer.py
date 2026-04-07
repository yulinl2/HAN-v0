"""Flat Transformer baseline model.

Motivation
----------
This is the *null-hypothesis* baseline: a standard encoder-only
transformer that processes the entire input as a flat token sequence
with no hierarchical structure.  It serves as the lower bound for
positive-case tasks (where hierarchical models should do better) and
the reference for negative-control tasks (where hierarchical models
should do no better).

Architecture
------------
1. **Token embedding** — Learned embedding matrix, scaled by sqrt(d_model)
   following Vaswani et al. (2017).
2. **Sinusoidal positional encoding** — Fixed sinusoidal PE with dropout,
   supporting sequences up to ``max_len`` tokens.
3. **Transformer encoder** — ``num_layers`` standard encoder layers with
   multi-head self-attention and feed-forward blocks.
4. **Pooling** — Three strategies to reduce the sequence to a single
   vector:
   - ``cls``: A learnable [CLS] token is prepended; its final hidden
     state is used as the sequence representation.
   - ``mean``: Masked mean pooling over all non-padding positions.
   - ``max``: Element-wise max over all positions.
5. **Classification head** — LayerNorm -> Linear -> GELU -> Dropout ->
   Linear, producing ``num_classes`` logits.

Expected Behaviour
------------------
* On positive-case tasks, accuracy should degrade as input length grows
  (attention over N tokens becomes the bottleneck).
* On negative-control tasks, accuracy may match or exceed HAN models
  (no information is lost through a hierarchical bottleneck).
* Serves as the parameter-count-matched control against which HAN
  improvements are measured.

Implementation Notes
--------------------
* The attention mask is converted from a binary padding mask (1=attend,
  0=pad) to PyTorch's ``src_key_padding_mask`` convention (True=ignore).
* Returns both ``logits`` and ``hidden_states`` to support downstream
  analysis (attention patterns, probing).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding (Vaswani et al., 2017).

    Pre-computes a (1, max_len, d_model) buffer of sine/cosine position
    embeddings that is added to the token embeddings.  Not learned;
    shared across all models that import this module (Oracle-HTN's
    LocalAgent and GlobalAggregator, LearnedHTN's segmenter).
    """

    def __init__(self, d_model: int, max_len: int = 4096, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class FlatTransformer(nn.Module):
    """Flat encoder-only transformer for sequence classification.

    Processes the full input as a single flat token sequence.  No segment
    boundaries or hierarchical routing are used.  This is the simplest
    baseline and the most direct comparison to HAN architectures.

    Parameters
    ----------
    vocab_size : int
        Size of the token vocabulary (set dynamically by the tokeniser).
    d_model : int
        Embedding and transformer hidden dimension.
    nhead : int
        Number of attention heads.
    num_layers : int
        Number of transformer encoder layers.
    dim_feedforward : int
        Inner dimension of the feed-forward sub-layers.
    num_classes : int
        Number of output classes (2 for binary tasks).
    max_len : int
        Maximum sequence length for positional encoding.
    dropout : float
        Dropout rate for embeddings, attention, and feed-forward layers.
    pooling : str
        Sequence-to-vector reduction: "cls", "mean", or "max".
    """

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        num_classes: int = 2,
        max_len: int = 4096,
        dropout: float = 0.1,
        pooling: str = "cls",  # "cls", "mean", "max"
    ):
        super().__init__()
        self.d_model = d_model
        self.pooling = pooling

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        if pooling == "cls":
            self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, num_classes),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        x = self.embedding(input_ids) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)

        if self.pooling == "cls":
            cls = self.cls_token.expand(x.size(0), -1, -1)
            x = torch.cat([cls, x], dim=1)
            if attention_mask is not None:
                cls_mask = torch.ones(x.size(0), 1, device=attention_mask.device, dtype=attention_mask.dtype)
                attention_mask = torch.cat([cls_mask, attention_mask], dim=1)

        if attention_mask is not None:
            # Convert to additive mask: 0 -> attend, 1 -> ignore
            src_key_padding_mask = (attention_mask == 0)
        else:
            src_key_padding_mask = None

        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)

        if self.pooling == "cls":
            pooled = x[:, 0]
        elif self.pooling == "mean":
            if attention_mask is not None:
                mask = attention_mask.unsqueeze(-1).float()
                pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            else:
                pooled = x.mean(dim=1)
        elif self.pooling == "max":
            pooled = x.max(dim=1).values
        else:
            pooled = x[:, 0]

        logits = self.classifier(pooled)

        return {"logits": logits, "hidden_states": x}
