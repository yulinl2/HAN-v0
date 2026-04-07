"""Flat Transformer with Intermediate Supervision.

Motivation
----------
This model tests whether providing *supervision signal* for intermediate
states (block parities, carry bits, subtree values) is sufficient to
close the performance gap between flat and hierarchical models —
without any architectural decomposition.

The idea is that if a flat model with intermediate supervision matches
Oracle-HTN, then the HAN advantage on positive-case tasks is due to
the *training signal* (knowing the decomposition targets), not the
*architecture* (enforcing local processing).  Conversely, if the flat
model still falls short, the architectural constraint itself is
beneficial.

Architecture
------------
1. **Base transformer** — A standard ``FlatTransformer`` (shared
   implementation) processes the full input sequence.
2. **Intermediate queries** — ``num_intermediate_slots`` learnable query
   vectors, one per expected intermediate state (e.g., one per block).
3. **Cross-attention** — The queries attend over the transformer's hidden
   states to extract information about each intermediate target.
4. **Intermediate head** — A small MLP classifies each query's
   cross-attention output into ``intermediate_classes`` categories.

The training loss is:

    total_loss = main_loss + intermediate_loss_weight * aux_loss

where ``main_loss`` is cross-entropy on the final target and ``aux_loss``
is cross-entropy on the intermediate predictions (with -1 padding
ignored).

Expected Behaviour
------------------
* Should outperform plain FlatTransformer on positive-case tasks because
  the intermediate supervision encourages learning compositional
  representations.
* May still underperform Oracle-HTN because the flat attention can
  "cheat" by spreading intermediate information across all positions
  rather than truly isolating segments.
* On negative-control tasks, intermediate supervision provides no
  benefit (there are no meaningful local summaries to predict).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from .flat_transformer import FlatTransformer, PositionalEncoding


class FlatTransformerIntermediate(nn.Module):
    """Flat transformer with auxiliary cross-attention heads for intermediate supervision.

    This model wraps a ``FlatTransformer`` and adds learned query vectors
    that attend over the encoder's hidden states to predict intermediate
    targets (block parities, carry chains, etc.).  The auxiliary loss
    encourages the flat encoder to form representations that align with
    the compositional structure of the task, even though the architecture
    does not enforce local processing.

    Parameters
    ----------
    num_intermediate_slots : int
        Number of intermediate predictions to make (should match the
        number of local summaries in the task, e.g., num_blocks).
    intermediate_classes : int
        Number of classes per intermediate slot (typically 2 for binary).
    intermediate_loss_weight : float
        Weight of the auxiliary loss relative to the main classification
        loss.  Default 0.5 gives balanced contribution.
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
        pooling: str = "cls",
        num_intermediate_slots: int = 8,
        intermediate_classes: int = 2,
        intermediate_loss_weight: float = 0.5,
    ):
        super().__init__()
        self.intermediate_loss_weight = intermediate_loss_weight
        self.num_intermediate_slots = num_intermediate_slots

        # Base transformer
        self.base = FlatTransformer(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            num_classes=num_classes,
            max_len=max_len,
            dropout=dropout,
            pooling=pooling,
        )

        # Intermediate prediction heads
        # These predict intermediate states at designated positions
        self.intermediate_head = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, intermediate_classes),
        )

        # Learned queries for intermediate slots
        self.intermediate_queries = nn.Parameter(
            torch.randn(1, num_intermediate_slots, d_model)
        )
        self.cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        intermediate_positions: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        base_out = self.base(input_ids, attention_mask)
        logits = base_out["logits"]
        hidden = base_out["hidden_states"]

        # Compute intermediate predictions via cross-attention
        queries = self.intermediate_queries.expand(hidden.size(0), -1, -1)
        intermediate_hidden, _ = self.cross_attn(queries, hidden, hidden)
        intermediate_logits = self.intermediate_head(intermediate_hidden)

        return {
            "logits": logits,
            "intermediate_logits": intermediate_logits,
            "hidden_states": hidden,
        }

    def compute_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        intermediate_logits: torch.Tensor,
        intermediate_targets: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        main_loss = nn.functional.cross_entropy(logits, targets)

        if intermediate_targets is not None:
            # intermediate_targets: (batch, num_slots)
            batch_size, num_slots, num_classes = intermediate_logits.shape
            int_logits_flat = intermediate_logits.reshape(-1, num_classes)
            int_targets_flat = intermediate_targets.reshape(-1)
            # Mask out padding (-1 targets)
            valid = int_targets_flat >= 0
            if valid.any():
                aux_loss = nn.functional.cross_entropy(
                    int_logits_flat[valid], int_targets_flat[valid]
                )
            else:
                aux_loss = torch.tensor(0.0, device=logits.device)
        else:
            aux_loss = torch.tensor(0.0, device=logits.device)

        total_loss = main_loss + self.intermediate_loss_weight * aux_loss

        return {
            "loss": total_loss,
            "main_loss": main_loss,
            "aux_loss": aux_loss,
        }
