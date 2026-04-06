"""Oracle-HAN model.

The true decomposition is exposed. Local agents receive correct partitions.
The global aggregator receives correct local summary types.

This model has access to the oracle_structure field and processes each
local segment independently before aggregating.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .flat_transformer import PositionalEncoding


class LocalAgent(nn.Module):
    """Processes a single local segment and produces a summary."""

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 64,
        nhead: int = 2,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        summary_dim: int = 32,
        max_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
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

        self.summary_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, summary_dim),
        )

        # Auxiliary: predict local intermediate target
        self.local_classifier = nn.Sequential(
            nn.Linear(summary_dim, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, 2),  # binary local prediction
        )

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

        # Pool to summary
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            pooled = x.mean(dim=1)

        summary = self.summary_head(pooled)
        local_logits = self.local_classifier(summary)

        return {
            "summary": summary,
            "local_logits": local_logits,
            "hidden_states": x,
        }


class GlobalAggregator(nn.Module):
    """Aggregates local summaries to produce the final prediction."""

    def __init__(
        self,
        summary_dim: int = 32,
        d_model: int = 64,
        nhead: int = 2,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        num_classes: int = 2,
        max_segments: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        self.summary_proj = nn.Linear(summary_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_segments, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, num_classes),
        )

    def forward(
        self,
        summaries: torch.Tensor,  # (batch, num_segments, summary_dim)
        mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        x = self.summary_proj(summaries)
        x = self.pos_encoding(x)

        if mask is not None:
            src_key_padding_mask = (mask == 0)
        else:
            src_key_padding_mask = None

        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)

        # Pool
        if mask is not None:
            m = mask.unsqueeze(-1).float()
            pooled = (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
        else:
            pooled = x.mean(dim=1)

        logits = self.classifier(pooled)
        return {"logits": logits, "hidden_states": x}


class OracleHAN(nn.Module):
    """Oracle Hierarchical Attention Network.

    Uses known segment boundaries to process each segment independently
    with a local agent, then aggregates summaries with a global aggregator.
    """

    def __init__(
        self,
        vocab_size: int = 256,
        local_d_model: int = 64,
        local_nhead: int = 2,
        local_num_layers: int = 2,
        local_dim_feedforward: int = 256,
        summary_dim: int = 32,
        global_d_model: int = 64,
        global_nhead: int = 2,
        global_num_layers: int = 2,
        global_dim_feedforward: int = 256,
        num_classes: int = 2,
        max_local_len: int = 512,
        max_segments: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.local_agent = LocalAgent(
            vocab_size=vocab_size,
            d_model=local_d_model,
            nhead=local_nhead,
            num_layers=local_num_layers,
            dim_feedforward=local_dim_feedforward,
            summary_dim=summary_dim,
            max_len=max_local_len,
            dropout=dropout,
        )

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
        segment_ids: torch.Tensor,       # (batch, num_segments, seg_len)
        segment_masks: torch.Tensor,      # (batch, num_segments, seg_len)
        segment_count_mask: Optional[torch.Tensor] = None,  # (batch, num_segments)
    ) -> dict[str, torch.Tensor]:
        batch_size, num_segments, seg_len = segment_ids.shape

        # Process each segment with the local agent
        flat_ids = segment_ids.reshape(batch_size * num_segments, seg_len)
        flat_masks = segment_masks.reshape(batch_size * num_segments, seg_len)

        local_out = self.local_agent(flat_ids, flat_masks)
        summaries = local_out["summary"].reshape(batch_size, num_segments, -1)
        local_logits = local_out["local_logits"].reshape(batch_size, num_segments, -1)

        # Aggregate
        global_out = self.global_aggregator(summaries, segment_count_mask)

        return {
            "logits": global_out["logits"],
            "local_logits": local_logits,
            "summaries": summaries,
        }
