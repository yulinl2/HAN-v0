"""Oracle Hierarchical Transformer Network (Oracle-HTN).

Motivation
----------
Oracle-HTN is the *upper-bound* hierarchical model.  It receives the
ground-truth segment boundaries from the ``oracle_structure`` field,
removing the need to learn routing.  This isolates the benefit of
*architectural decomposition* — processing segments independently with
a shared local agent, then aggregating fixed-size summaries — from the
additional challenge of *learning to segment*.

If Oracle-HTN significantly outperforms flat baselines on positive-case
tasks, it proves that the hierarchical inductive bias (local processing
+ summary aggregation) is architecturally beneficial when the task is
compositional.

Architecture
------------
The model has two components:

1. **LocalAgent** — A small transformer encoder that processes a single
   segment (block / chunk / document / subtree) and produces:
   - A ``summary`` vector (fixed-size, ``summary_dim``-dimensional)
     obtained by mean-pooling the hidden states, then projecting through
     a LayerNorm + Linear head.
   - ``local_logits`` — An auxiliary binary prediction from the summary,
     supervised by the intermediate target for that segment (block
     parity, carry bit, certificate validity, etc.).

   All segments share the same LocalAgent weights (weight sharing), so
   the model learns a *universal* local summarisation function.

2. **GlobalAggregator** — A transformer encoder that takes the sequence
   of summary vectors (one per segment, in order), applies positional
   encoding, and produces the final classification logits via mean
   pooling + classification head.

   The aggregator only sees compact summary vectors, not raw tokens.
   This enforces the information bottleneck: if the summary is truly
   sufficient, the aggregator has everything it needs; if not (as in
   negative-control tasks), the bottleneck causes information loss.

Data Flow
---------
    Input: (batch, num_segments, seg_len)  [from OracleHTNDataset]
        |
        v
    LocalAgent (shared weights, applied to each segment)
        |
        v
    Summaries: (batch, num_segments, summary_dim)
        |
        v
    GlobalAggregator
        |
        v
    Logits: (batch, num_classes)

Scientific Implications
-----------------------
* Oracle-HTN vs. FlatTransformer measures the value of hierarchical
  architecture on compositional tasks.
* Oracle-HTN vs. Learned-HTN measures the cost of learning to route.
* Oracle-HTN on negative controls should show degraded performance
  (the summary bottleneck discards globally entangled information).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .flat_transformer import PositionalEncoding


class LocalAgent(nn.Module):
    """Shared local transformer that processes one segment independently.

    Takes a single segment's token IDs and produces:
    - ``summary``: A fixed-size vector (``summary_dim``-dimensional)
      representing the segment's content.  Computed by mean-pooling
      hidden states and projecting through LayerNorm + Linear.
    - ``local_logits``: Binary classification logits from the summary,
      used for auxiliary intermediate-target supervision.
    - ``hidden_states``: Full hidden state sequence for analysis.

    All segments in a batch share these weights, enforcing that the model
    learns a universal summarisation function rather than memorising
    per-position patterns.
    """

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
    """Transformer that aggregates local summaries into a global prediction.

    Takes an ordered sequence of summary vectors (one per segment),
    projects them to the aggregator's hidden dimension, applies
    positional encoding and transformer layers, then mean-pools and
    classifies.

    The aggregator operates on compact summaries, not raw tokens.  This
    is the information bottleneck that makes Oracle-HTN compositional:
    it can only succeed if the summaries carry sufficient information.
    """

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


class OracleHTN(nn.Module):
    """Oracle Hierarchical Attention Network.

    Uses ground-truth segment boundaries (from ``oracle_structure``) to
    process each segment independently with a shared ``LocalAgent``,
    then aggregates the resulting summary vectors with a
    ``GlobalAggregator`` to produce final classification logits.

    This is the upper-bound hierarchical model: it has perfect routing
    but must still learn summarisation and aggregation from data.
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

        # Only process non-empty segments for efficiency
        if segment_count_mask is not None:
            active_mask = segment_count_mask.bool()  # (batch, num_segments)
            flat_active = active_mask.reshape(-1)     # (batch * num_segments,)
            flat_ids_all = segment_ids.reshape(batch_size * num_segments, seg_len)
            flat_masks_all = segment_masks.reshape(batch_size * num_segments, seg_len)

            if flat_active.any():
                active_ids = flat_ids_all[flat_active]
                active_masks = flat_masks_all[flat_active]
                active_out = self.local_agent(active_ids, active_masks)

                # Scatter back into full tensors
                summary_dim = active_out["summary"].shape[-1]
                n_classes = active_out["local_logits"].shape[-1]
                flat_summaries = torch.zeros(batch_size * num_segments, summary_dim,
                                             device=segment_ids.device)
                flat_local = torch.zeros(batch_size * num_segments, n_classes,
                                         device=segment_ids.device)
                flat_summaries[flat_active] = active_out["summary"]
                flat_local[flat_active] = active_out["local_logits"]
            else:
                summary_dim = self.local_agent.summary_head[-1].out_features
                flat_summaries = torch.zeros(batch_size * num_segments, summary_dim,
                                             device=segment_ids.device)
                flat_local = torch.zeros(batch_size * num_segments, 2,
                                         device=segment_ids.device)

            summaries = flat_summaries.reshape(batch_size, num_segments, -1)
            local_logits = flat_local.reshape(batch_size, num_segments, -1)
        else:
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
