"""Unit tests for all 4 model baselines.

Tests cover:
- Forward pass shapes and dtypes
- Gradient flow (no dead gradients)
- Parameter counts are reasonable
- Batch dimension consistency
- Varying input sizes
- Output range (logits, probabilities)
"""

import pytest
import torch
import torch.nn as nn

from src.models.flat_transformer import FlatTransformer, PositionalEncoding
from src.models.flat_intermediate import FlatTransformerIntermediate
from src.models.han_oracle import OracleHAN, LocalAgent, GlobalAggregator
from src.models.han_learned import LearnedHAN, LearnedSegmenter


VOCAB = 64
D_MODEL = 32
NHEAD = 2
LAYERS = 2
FF = 64
BATCH = 4
SEQ = 16
NUM_SEG = 4
SEG_LEN = 8


# ═══════════════════════════════════════════════════════════════════════════
# Test: Positional Encoding
# ═══════════════════════════════════════════════════════════════════════════

class TestPositionalEncoding:
    def test_output_shape(self):
        pe = PositionalEncoding(D_MODEL, max_len=64)
        x = torch.randn(BATCH, SEQ, D_MODEL)
        out = pe(x)
        assert out.shape == x.shape

    def test_different_lengths(self):
        pe = PositionalEncoding(D_MODEL, max_len=128)
        for length in [1, 8, 32, 64]:
            x = torch.randn(2, length, D_MODEL)
            out = pe(x)
            assert out.shape == x.shape


# ═══════════════════════════════════════════════════════════════════════════
# Test: Flat Transformer
# ═══════════════════════════════════════════════════════════════════════════

class TestFlatTransformer:
    def _model(self, **kwargs) -> FlatTransformer:
        defaults = dict(vocab_size=VOCAB, d_model=D_MODEL, nhead=NHEAD,
                        num_layers=LAYERS, dim_feedforward=FF, num_classes=2,
                        max_len=64, dropout=0.0)
        defaults.update(kwargs)
        return FlatTransformer(**defaults)

    def test_output_shape(self):
        m = self._model()
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        mask = torch.ones(BATCH, SEQ)
        out = m(ids, mask)
        assert out["logits"].shape == (BATCH, 2)

    def test_cls_pooling(self):
        m = self._model(pooling="cls")
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        out = m(ids)
        assert out["logits"].shape == (BATCH, 2)

    def test_mean_pooling(self):
        m = self._model(pooling="mean")
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        out = m(ids)
        assert out["logits"].shape == (BATCH, 2)

    def test_max_pooling(self):
        m = self._model(pooling="max")
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        out = m(ids)
        assert out["logits"].shape == (BATCH, 2)

    def test_gradient_flow(self):
        m = self._model()
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        mask = torch.ones(BATCH, SEQ)
        out = m(ids, mask)
        loss = out["logits"].sum()
        loss.backward()
        # Check that embedding has gradients
        assert m.embedding.weight.grad is not None
        assert m.embedding.weight.grad.abs().sum() > 0

    def test_attention_mask_effect(self):
        m = self._model()
        ids = torch.randint(0, VOCAB, (1, SEQ))
        mask_full = torch.ones(1, SEQ)
        mask_half = torch.ones(1, SEQ)
        mask_half[0, SEQ // 2:] = 0
        out1 = m(ids, mask_full)
        out2 = m(ids, mask_half)
        # Outputs should differ when mask changes
        assert not torch.allclose(out1["logits"], out2["logits"])

    def test_no_mask(self):
        m = self._model()
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        out = m(ids, attention_mask=None)
        assert out["logits"].shape == (BATCH, 2)

    def test_batch_1(self):
        m = self._model()
        ids = torch.randint(0, VOCAB, (1, SEQ))
        out = m(ids)
        assert out["logits"].shape == (1, 2)

    def test_num_classes_3(self):
        m = self._model(num_classes=3)
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        out = m(ids)
        assert out["logits"].shape == (BATCH, 3)

    def test_parameter_count_reasonable(self):
        m = self._model()
        n = sum(p.numel() for p in m.parameters())
        assert 1000 < n < 10_000_000, f"Unexpected param count: {n}"


# ═══════════════════════════════════════════════════════════════════════════
# Test: Flat Transformer with Intermediate Supervision
# ═══════════════════════════════════════════════════════════════════════════

class TestFlatIntermediate:
    def _model(self, **kwargs) -> FlatTransformerIntermediate:
        defaults = dict(vocab_size=VOCAB, d_model=D_MODEL, nhead=NHEAD,
                        num_layers=LAYERS, dim_feedforward=FF, num_classes=2,
                        max_len=64, dropout=0.0, num_intermediate_slots=4)
        defaults.update(kwargs)
        return FlatTransformerIntermediate(**defaults)

    def test_output_shapes(self):
        m = self._model()
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        mask = torch.ones(BATCH, SEQ)
        out = m(ids, mask)
        assert out["logits"].shape == (BATCH, 2)
        assert out["intermediate_logits"].shape == (BATCH, 4, 2)

    def test_compute_loss(self):
        m = self._model()
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        out = m(ids)
        targets = torch.randint(0, 2, (BATCH,))
        int_targets = torch.randint(0, 2, (BATCH, 4))
        losses = m.compute_loss(out["logits"], targets,
                                out["intermediate_logits"], int_targets)
        assert "loss" in losses
        assert "main_loss" in losses
        assert "aux_loss" in losses
        assert losses["loss"].requires_grad

    def test_compute_loss_with_padding(self):
        m = self._model()
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        out = m(ids)
        targets = torch.randint(0, 2, (BATCH,))
        # -1 targets should be masked
        int_targets = torch.full((BATCH, 4), -1, dtype=torch.long)
        int_targets[:, 0] = 1
        losses = m.compute_loss(out["logits"], targets,
                                out["intermediate_logits"], int_targets)
        assert not torch.isnan(losses["loss"])

    def test_compute_loss_no_intermediates(self):
        m = self._model()
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        out = m(ids)
        targets = torch.randint(0, 2, (BATCH,))
        losses = m.compute_loss(out["logits"], targets,
                                out["intermediate_logits"], None)
        assert losses["aux_loss"].item() == 0.0

    def test_gradient_flow(self):
        m = self._model()
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        out = m(ids)
        targets = torch.randint(0, 2, (BATCH,))
        int_targets = torch.randint(0, 2, (BATCH, 4))
        losses = m.compute_loss(out["logits"], targets,
                                out["intermediate_logits"], int_targets)
        losses["loss"].backward()
        assert m.intermediate_head[0].weight.grad is not None
        assert m.intermediate_head[0].weight.grad.abs().sum() > 0


# ═══════════════════════════════════════════════════════════════════════════
# Test: Oracle-HAN
# ═══════════════════════════════════════════════════════════════════════════

class TestOracleHAN:
    def _model(self, **kwargs) -> OracleHAN:
        defaults = dict(vocab_size=VOCAB, local_d_model=D_MODEL, local_nhead=NHEAD,
                        local_num_layers=LAYERS, summary_dim=16,
                        global_d_model=D_MODEL, global_nhead=NHEAD,
                        global_num_layers=LAYERS, num_classes=2,
                        max_local_len=SEG_LEN, max_segments=NUM_SEG, dropout=0.0)
        defaults.update(kwargs)
        return OracleHAN(**defaults)

    def test_output_shapes(self):
        m = self._model()
        seg_ids = torch.randint(0, VOCAB, (BATCH, NUM_SEG, SEG_LEN))
        seg_masks = torch.ones(BATCH, NUM_SEG, SEG_LEN, dtype=torch.long)
        seg_count = torch.ones(BATCH, NUM_SEG, dtype=torch.long)
        out = m(seg_ids, seg_masks, seg_count)
        assert out["logits"].shape == (BATCH, 2)
        assert out["local_logits"].shape == (BATCH, NUM_SEG, 2)
        assert out["summaries"].shape == (BATCH, NUM_SEG, 16)

    def test_gradient_flow(self):
        m = self._model()
        seg_ids = torch.randint(0, VOCAB, (BATCH, NUM_SEG, SEG_LEN))
        seg_masks = torch.ones(BATCH, NUM_SEG, SEG_LEN, dtype=torch.long)
        seg_count = torch.ones(BATCH, NUM_SEG, dtype=torch.long)
        out = m(seg_ids, seg_masks, seg_count)
        loss = out["logits"].sum()
        loss.backward()
        assert m.local_agent.embedding.weight.grad is not None

    def test_varying_segment_counts(self):
        m = self._model()
        seg_ids = torch.randint(0, VOCAB, (BATCH, NUM_SEG, SEG_LEN))
        seg_masks = torch.ones(BATCH, NUM_SEG, SEG_LEN, dtype=torch.long)
        # Only 2 of 4 segments active
        seg_count = torch.zeros(BATCH, NUM_SEG, dtype=torch.long)
        seg_count[:, :2] = 1
        out = m(seg_ids, seg_masks, seg_count)
        assert out["logits"].shape == (BATCH, 2)

    def test_local_agent_standalone(self):
        agent = LocalAgent(vocab_size=VOCAB, d_model=D_MODEL, nhead=NHEAD,
                           num_layers=1, summary_dim=16, max_len=SEG_LEN)
        ids = torch.randint(0, VOCAB, (BATCH, SEG_LEN))
        out = agent(ids)
        assert out["summary"].shape == (BATCH, 16)
        assert out["local_logits"].shape == (BATCH, 2)

    def test_global_aggregator_standalone(self):
        agg = GlobalAggregator(summary_dim=16, d_model=D_MODEL, nhead=NHEAD,
                               num_layers=1, num_classes=2, max_segments=NUM_SEG)
        summaries = torch.randn(BATCH, NUM_SEG, 16)
        out = agg(summaries)
        assert out["logits"].shape == (BATCH, 2)


# ═══════════════════════════════════════════════════════════════════════════
# Test: Learned-HAN
# ═══════════════════════════════════════════════════════════════════════════

class TestLearnedHAN:
    def _model(self, **kwargs) -> LearnedHAN:
        defaults = dict(vocab_size=VOCAB, d_model=D_MODEL, nhead=NHEAD,
                        num_layers=LAYERS, dim_feedforward=FF, summary_dim=16,
                        max_segments=NUM_SEG, global_d_model=D_MODEL,
                        global_nhead=NHEAD, global_num_layers=1,
                        num_classes=2, max_len=64, dropout=0.0)
        defaults.update(kwargs)
        return LearnedHAN(**defaults)

    def test_output_shapes(self):
        m = self._model()
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        mask = torch.ones(BATCH, SEQ)
        out = m(ids, mask)
        assert out["logits"].shape == (BATCH, 2)
        assert out["segment_probs"].shape == (BATCH, SEQ, NUM_SEG)
        assert out["summaries"].shape == (BATCH, NUM_SEG, 16)
        assert out["local_logits"].shape == (BATCH, NUM_SEG, 2)

    def test_segment_probs_sum_to_1(self):
        m = self._model()
        m.eval()
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        mask = torch.ones(BATCH, SEQ)
        out = m(ids, mask)
        sums = out["segment_probs"].sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-4)

    def test_gradient_flow(self):
        m = self._model()
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        mask = torch.ones(BATCH, SEQ)
        out = m(ids, mask)
        loss = out["logits"].sum()
        loss.backward()
        # Segmenter should receive gradients
        assert m.segmenter.embedding.weight.grad is not None
        # Summary net should receive gradients
        grad = m.summary_net[0].weight.grad
        assert grad is not None and grad.abs().sum() > 0

    def test_training_vs_eval_mode(self):
        m = self._model()
        ids = torch.randint(0, VOCAB, (1, SEQ))
        mask = torch.ones(1, SEQ)

        m.train()
        out_train = m(ids, mask)

        m.eval()
        with torch.no_grad():
            out_eval = m(ids, mask)

        # Both should produce valid outputs
        assert out_train["logits"].shape == (1, 2)
        assert out_eval["logits"].shape == (1, 2)

    def test_segmenter_standalone(self):
        seg = LearnedSegmenter(vocab_size=VOCAB, d_model=D_MODEL, nhead=NHEAD,
                               num_layers=1, max_segments=NUM_SEG, max_len=64)
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        out = seg(ids)
        assert out["segment_logits"].shape == (BATCH, SEQ, NUM_SEG)
        assert out["segment_probs"].shape == (BATCH, SEQ, NUM_SEG)

    def test_no_mask(self):
        m = self._model()
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        out = m(ids, attention_mask=None)
        assert out["logits"].shape == (BATCH, 2)


# ═══════════════════════════════════════════════════════════════════════════
# Cross-model: loss can be computed and backpropagated
# ═══════════════════════════════════════════════════════════════════════════

class TestEndToEndLoss:
    def test_flat_transformer_loss(self):
        m = FlatTransformer(vocab_size=VOCAB, d_model=D_MODEL, nhead=NHEAD,
                            num_layers=LAYERS, num_classes=2, max_len=64)
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        out = m(ids)
        targets = torch.randint(0, 2, (BATCH,))
        loss = nn.functional.cross_entropy(out["logits"], targets)
        loss.backward()
        assert not torch.isnan(loss)

    def test_oracle_han_loss(self):
        m = OracleHAN(vocab_size=VOCAB, local_d_model=D_MODEL, summary_dim=16,
                      global_d_model=D_MODEL, max_segments=NUM_SEG,
                      max_local_len=SEG_LEN)
        seg_ids = torch.randint(0, VOCAB, (BATCH, NUM_SEG, SEG_LEN))
        seg_masks = torch.ones(BATCH, NUM_SEG, SEG_LEN, dtype=torch.long)
        seg_count = torch.ones(BATCH, NUM_SEG, dtype=torch.long)
        out = m(seg_ids, seg_masks, seg_count)
        targets = torch.randint(0, 2, (BATCH,))
        loss = nn.functional.cross_entropy(out["logits"], targets)
        loss.backward()
        assert not torch.isnan(loss)

    def test_learned_han_loss(self):
        m = LearnedHAN(vocab_size=VOCAB, d_model=D_MODEL, nhead=NHEAD,
                       num_layers=LAYERS, summary_dim=16, max_segments=NUM_SEG,
                       max_len=64, num_classes=2)
        ids = torch.randint(0, VOCAB, (BATCH, SEQ))
        out = m(ids)
        targets = torch.randint(0, 2, (BATCH,))
        loss = nn.functional.cross_entropy(out["logits"], targets)
        loss.backward()
        assert not torch.isnan(loss)
