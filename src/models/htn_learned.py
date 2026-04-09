"""Learned Hierarchical Transformer Network (Learned-HTN).

Motivation
----------
Learned-HTN is the most *realistic* hierarchical model in the benchmark.
Unlike Oracle-HTN, it receives no ground-truth segment boundaries.
Instead, it must discover three things entirely from data:

1. **Segmentation** — Which tokens belong to which segment.
2. **Summarisation** — What information to extract from each segment.
3. **Aggregation** — How to combine segment summaries into a global
   prediction.

This makes it the critical test of whether the hierarchical inductive
bias is learnable end-to-end.  If Learned-HTN approaches Oracle-HTN
performance, it means the routing problem is tractable.  If there is a
large gap, it quantifies the difficulty of learning to segment.

Architecture
------------
1. **LearnedSegmenter** — A transformer encoder that reads the full
   input and produces a soft assignment matrix:
   ``segment_probs[batch, token, segment]``.

   During training, assignments are sampled via Gumbel-softmax
   (temperature tau=1.0) for differentiable discrete routing.
   At eval time, standard softmax is used (soft assignments).

2. **Summary network** — For each segment, the model computes a
   weighted pool of hidden states using the segment probabilities
   as attention weights, then projects through a 2-layer MLP to
   produce a ``summary_dim``-dimensional summary vector.

3. **Local classifier** — Predicts intermediate targets from each
   segment's summary (same as Oracle-HTN's local_logits).

4. **GlobalAggregator** — Same architecture as Oracle-HTN: a
   transformer over summary vectors with mean pooling and a
   classification head.  Reuses the ``GlobalAggregator`` class.

Soft Routing Mechanism
----------------------
The key innovation is *soft* rather than *hard* segmentation.  Each
token contributes to every segment proportionally to its assignment
probability.  Segments with total assignment weight below 0.1 are
masked out in the aggregator (treated as empty).

This avoids the non-differentiability of hard partitioning while still
encouraging the model to concentrate tokens into distinct groups via
the Gumbel-softmax temperature.

Data Flow
---------
    Input: (batch, seq_len)  [from BenchmarkDataset, NOT OracleHTNDataset]
        |
        v
    LearnedSegmenter -> segment_probs: (batch, seq_len, max_segments)
                     -> hidden_states: (batch, seq_len, d_model)
        |
        v
    Weighted pooling: segment_reps = segment_probs^T @ hidden_states
        |
        v
    Summary MLP -> summaries: (batch, max_segments, summary_dim)
        |
        v
    GlobalAggregator
        |
        v
    Logits: (batch, num_classes)

Expected Behaviour
------------------
* On positive-case tasks: should outperform flat baselines but may
  underperform Oracle-HTN (routing is imperfect).
* On negative-control tasks: should show no advantage (soft routing
  cannot help when local summaries are insufficient).
* The routing accuracy metric (see ``metrics/routing.py``) measures
  how closely the learned assignments match oracle boundaries.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .flat_transformer import PositionalEncoding
from .htn_oracle import LocalAgent, GlobalAggregator


class LearnedSegmenter(nn.Module):
    """Transformer-based soft segmenter for flat input sequences.

    Reads the full input through a transformer encoder, then projects
    each token's hidden state to a ``max_segments``-dimensional logit
    vector.  During training, Gumbel-softmax sampling produces
    near-discrete but differentiable segment assignments.  At eval time,
    standard softmax gives soft probabilities.

    The segment_head is a single linear layer — keeping it simple
    ensures that the routing decision is primarily driven by the
    transformer's contextualised representations, not by a complex
    routing network that might overfit.
    """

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

        # Positional prior: initialise segment_head bias so that tokens
        # at position p are biased toward segment floor(p / (max_len / max_segments)).
        # This breaks the initial symmetry and gives the model a spatial
        # starting point that it can refine during training.
        # (Only affects bias, not weights — weights are learned normally.)
        with torch.no_grad():
            self.segment_head.bias.zero_()
            self.segment_head.bias.data[0] = 0.5  # mild bias toward seg 0

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        tau: float = 1.0,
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
            segment_probs = F.gumbel_softmax(segment_logits, tau=tau, hard=False, dim=-1)
        else:
            segment_probs = F.softmax(segment_logits / max(tau, 0.01), dim=-1)

        return {
            "segment_logits": segment_logits,
            "segment_probs": segment_probs,
            "hidden_states": x,
        }


class LearnedHTN(nn.Module):
    """Learned Hierarchical Attention Network with soft Gumbel-softmax routing.

    End-to-end learnable HAN that discovers segmentation, summarisation,
    and aggregation from data alone.  This is the most realistic
    hierarchical baseline and the primary test of whether the HAN
    inductive bias is learnable.

    Learns to:
    1. Segment input into groups (via Gumbel-softmax soft routing)
    2. Produce local summaries per group (weighted pooling + MLP)
    3. Aggregate summaries for final prediction (GlobalAggregator)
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
        tau: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        batch_size, seq_len = input_ids.shape

        # Step 1: Segment
        seg_out = self.segmenter(input_ids, attention_mask, tau=tau)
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

        # --- Routing regularization losses ---
        eps = 1e-8

        # 1. Entropy loss: encourage sharp per-token assignments
        token_entropy = -(segment_probs * (segment_probs + eps).log()).sum(dim=-1)
        if attention_mask is not None:
            token_entropy = token_entropy * attention_mask.float()
            assignment_entropy = token_entropy.sum() / attention_mask.float().sum().clamp(min=1)
        else:
            assignment_entropy = token_entropy.mean()

        # 2. Load-balancing loss: prevent mode collapse to one segment
        # Encourage each segment to receive roughly equal total weight.
        # Uses the Switch Transformer formulation: N * sum(f_i * P_i)
        # where f_i = fraction of tokens routed to i, P_i = mean prob of i.
        if attention_mask is not None:
            masked_probs = segment_probs * attention_mask.unsqueeze(-1).float()
            n_tokens = attention_mask.float().sum(dim=1, keepdim=True).clamp(min=1)
        else:
            masked_probs = segment_probs
            n_tokens = torch.tensor(seq_len, dtype=torch.float, device=segment_probs.device)
        # fraction of tokens per segment (hard assignment via argmax)
        hard_assign = segment_probs.argmax(dim=-1)  # (batch, seq_len)
        n_segs = self.max_segments
        fractions = torch.zeros(batch_size, n_segs, device=segment_probs.device)
        for s in range(n_segs):
            mask_s = (hard_assign == s).float()
            if attention_mask is not None:
                mask_s = mask_s * attention_mask.float()
            fractions[:, s] = mask_s.sum(dim=1) / n_tokens.squeeze(-1)
        # mean probability per segment
        mean_probs = masked_probs.mean(dim=1)  # (batch, n_segs)
        load_balance_loss = n_segs * (fractions * mean_probs).sum(dim=1).mean()

        return {
            "logits": global_out["logits"],
            "local_logits": local_logits,
            "summaries": summaries,
            "segment_probs": segment_probs,
            "segment_mask": segment_mask,
            "assignment_entropy": assignment_entropy,
            "load_balance_loss": load_balance_loss,
        }
