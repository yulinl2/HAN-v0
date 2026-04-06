"""Learned-HAN model.

The model must learn local routing, local summary formation, and aggregation.
No oracle segment boundaries are provided; the model learns to segment.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .flat_transformer import PositionalEncoding
from .han_oracle import LocalAgent, GlobalAggregator


class LearnedSegmenter(nn.Module):
    """Learns to segment a flat input into meaningful groups."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 64,
        nhead: int = 2,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        max_segments: int = 16,
        max_len: int = 4096,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.max_segments = max_segments
        self.d_model = d_model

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

        # Predict segment assignment for each token
        self.segment_head = nn.Linear(d_model, max_segments)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        x = self.embedding(input_ids) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)

        if attention_mask is not None:
            src_key_padding_mask = (attention_mask == 0)
        else:
            src_key_padding_mask = None

        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)

        # Soft segment assignments (batch, seq_len, max_segments)
        segment_logits = self.segment_head(x)

        if self.training:
            # Gumbel-softmax for differentiable segment assignment
            segment_probs = F.gumbel_softmax(segment_logits, tau=1.0, hard=False, dim=-1)
        else:
            segment_probs = F.softmax(segment_logits, dim=-1)

        return {
            "segment_logits": segment_logits,
            "segment_probs": segment_probs,
            "hidden_states": x,
        }


class LearnedHAN(nn.Module):
    """Learned Hierarchical Attention Network.

    Learns to:
    1. Segment input into groups (via soft attention routing)
    2. Produce local summaries per group
    3. Aggregate summaries for final prediction
    """

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        summary_dim: int = 32,
        max_segments: int = 16,
        global_d_model: int = 64,
        global_nhead: int = 2,
        global_num_layers: int = 2,
        global_dim_feedforward: int = 256,
        num_classes: int = 2,
        max_len: int = 4096,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.max_segments = max_segments
        self.summary_dim = summary_dim

        # Segmenter
        self.segmenter = LearnedSegmenter(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            max_segments=max_segments,
            max_len=max_len,
            dropout=dropout,
        )

        # Per-segment summary network (processes weighted token representations)
        self.summary_net = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, summary_dim),
        )

        # Local prediction head
        self.local_classifier = nn.Sequential(
            nn.Linear(summary_dim, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, 2),
        )

        # Global aggregator
        self.global_aggregator = GlobalAggregator(
            summary_dim=summary_dim,
            d_model=global_d_model,
            nhead=global_nhead,
            num_layers=global_num_layers,
            dim_feedforward=global_dim_feedforward,
            num_classes=num_classes,
            max_segments=max_segments,
            dropout=dropout,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        batch_size, seq_len = input_ids.shape

        # Step 1: Segment
        seg_out = self.segmenter(input_ids, attention_mask)
        segment_probs = seg_out["segment_probs"]  # (batch, seq_len, max_segments)
        hidden = seg_out["hidden_states"]          # (batch, seq_len, d_model)

        # Step 2: Compute soft segment summaries via weighted pooling
        # segment_probs: (batch, seq_len, max_segments) -> transpose to (batch, max_segments, seq_len)
        weights = segment_probs.transpose(1, 2)  # (batch, max_segments, seq_len)

        if attention_mask is not None:
            weights = weights * attention_mask.unsqueeze(1).float()

        # Normalize weights per segment
        weight_sums = weights.sum(dim=2, keepdim=True).clamp(min=1e-8)
        weights_normed = weights / weight_sums

        # Weighted sum of hidden states per segment
        # (batch, max_segments, seq_len) @ (batch, seq_len, d_model) -> (batch, max_segments, d_model)
        segment_reps = torch.bmm(weights_normed, hidden)

        # Compute summaries
        summaries = self.summary_net(segment_reps)  # (batch, max_segments, summary_dim)
        local_logits = self.local_classifier(summaries)  # (batch, max_segments, 2)

        # Segment activity mask: segments with non-trivial weight
        segment_mask = (weight_sums.squeeze(-1) > 0.1).float()

        # Step 3: Aggregate
        global_out = self.global_aggregator(summaries, segment_mask)

        return {
            "logits": global_out["logits"],
            "local_logits": local_logits,
            "summaries": summaries,
            "segment_probs": segment_probs,
            "segment_mask": segment_mask,
        }
