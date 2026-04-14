#!/usr/bin/env python3
"""Two-stage Learned-HTN experiment.

Tests whether pre-training the LocalAgent on isolated blocks, then
freezing it and training only the router + aggregator, can close the
gap between Learned-HTN (0.52) and Oracle-HTN (1.00).

Stage 1: Pre-train LocalAgent on single-block parity classification.
Stage 2: Freeze LocalAgent, train segmenter + aggregator on full inputs.

This validates the two-stage training thesis: hierarchy is learnable
when base capabilities are pre-trained first, matching how LLMs work
in practice (pre-trained models + test-time orchestration).
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TQDM_DISABLE", "1")

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.generators.tree_parity import TreeParityGenerator, TreeParityConfig
from src.training.dataset import SimpleTokenizer, BenchmarkDataset, OracleHTNDataset
from src.models.htn_oracle import LocalAgent, GlobalAggregator
from src.models.htn_learned import LearnedSegmenter
from src.training.train import build_model, train_epoch, evaluate


# ─── Stage 1: Single-block dataset ──────────────────────────────────

class SingleBlockDataset(Dataset):
    """Dataset of isolated single blocks for pre-training LocalAgent.

    Each example is one block's tokens → block parity (0 or 1).
    """

    def __init__(self, examples, tokenizer, max_len=32):
        self.items = []
        for ex in examples:
            blocks = ex.oracle_structure.get("blocks", [])
            parities = ex.intermediate_targets.get("block_parities", [])
            for block, parity in zip(blocks, parities):
                tokens = block.get("tokens", [])
                text = " ".join(str(t) for t in tokens)
                ids = tokenizer.encode(text)[:max_len]
                pad_len = max_len - len(ids)
                input_ids = ids + [tokenizer.pad_id] * pad_len
                mask = [1] * len(ids) + [0] * pad_len
                self.items.append({
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(mask, dtype=torch.long),
                    "target": torch.tensor(parity, dtype=torch.long),
                })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


# ─── Two-Stage HTN Model ────────────────────────────────────────────

class TwoStageHTN(nn.Module):
    """Learned-HTN with a frozen pre-trained LocalAgent.

    The segmenter (router) and aggregator are trainable.
    The local agent is frozen — it already knows how to summarize.
    """

    def __init__(self, segmenter, local_agent, global_aggregator,
                 summary_net, max_segments=8):
        super().__init__()
        self.segmenter = segmenter          # trainable
        self.local_agent = local_agent      # FROZEN
        self.global_aggregator = global_aggregator  # trainable
        self.summary_net = summary_net      # trainable (maps hidden→summary)
        self.max_segments = max_segments

        # Freeze local agent
        for p in self.local_agent.parameters():
            p.requires_grad = False

    def forward(self, input_ids, attention_mask=None, tau=1.0):
        batch_size, seq_len = input_ids.shape

        # Step 1: Segmenter produces soft assignments
        seg_out = self.segmenter(input_ids, attention_mask, tau=tau)
        segment_probs = seg_out["segment_probs"]
        hidden = seg_out["hidden_states"]

        # Step 2: Weighted pooling per segment
        weights = segment_probs.transpose(1, 2)
        if attention_mask is not None:
            weights = weights * attention_mask.unsqueeze(1).float()
        weight_sums = weights.sum(dim=2, keepdim=True).clamp(min=1e-8)
        weights_normed = weights / weight_sums
        segment_reps = torch.bmm(weights_normed, hidden)

        # Step 3: Pass through summary network
        summaries = self.summary_net(segment_reps)

        # Step 4: Local predictions from frozen agent's classifier
        # (We use the pre-trained local_classifier through the summary)
        local_logits = self.local_agent.local_classifier(summaries)

        # Step 5: Segment mask and aggregation
        segment_mask = (weight_sums.squeeze(-1) > 0.1).float()
        global_out = self.global_aggregator(summaries, segment_mask)

        # Load-balancing loss
        hard_assign = segment_probs.argmax(dim=-1)
        n_segs = self.max_segments
        fractions = torch.zeros(batch_size, n_segs, device=input_ids.device)
        for s in range(n_segs):
            mask_s = (hard_assign == s).float()
            if attention_mask is not None:
                mask_s = mask_s * attention_mask.float()
            n_tok = attention_mask.float().sum(dim=1).clamp(min=1) if attention_mask is not None else seq_len
            fractions[:, s] = mask_s.sum(dim=1) / n_tok
        if attention_mask is not None:
            masked_probs = segment_probs * attention_mask.unsqueeze(-1).float()
        else:
            masked_probs = segment_probs
        mean_probs = masked_probs.mean(dim=1)
        load_balance_loss = n_segs * (fractions * mean_probs).sum(dim=1).mean()

        return {
            "logits": global_out["logits"],
            "local_logits": local_logits,
            "segment_probs": segment_probs,
            "segment_mask": segment_mask,
            "load_balance_loss": load_balance_loss,
        }


def main():
    print("=" * 70)
    print("TWO-STAGE LEARNED-HTN EXPERIMENT")
    print("=" * 70)

    device = torch.device("cpu")
    seed = 42
    torch.manual_seed(seed)

    # Generate data
    cfg = TreeParityConfig(num_blocks=4, block_size=8, num_relevant_per_block=3)
    gen = TreeParityGenerator(cfg, seed=seed)
    train_data = gen.generate_dataset("train", 1000, base_seed=seed)
    test_data = gen.generate_dataset("test", 200, base_seed=seed + 100000)

    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab(train_data + test_data)
    vocab_size = tokenizer.vocab_size

    # Model configs (matching benchmark)
    LOCAL_CFG = dict(
        vocab_size=vocab_size, d_model=64, nhead=4, num_layers=2,
        dim_feedforward=128, summary_dim=32, max_len=256, dropout=0.1,
    )
    GLOBAL_CFG = dict(
        summary_dim=32, d_model=64, nhead=4, num_layers=2,
        dim_feedforward=128, num_classes=2, max_segments=8, dropout=0.1,
    )

    # ────────────────────────────────────────────────────────────────
    # STAGE 1: Pre-train LocalAgent on isolated single blocks
    # ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("STAGE 1: Pre-train LocalAgent on single-block parity")
    print("=" * 70)

    local_agent = LocalAgent(**LOCAL_CFG).to(device)
    block_train_ds = SingleBlockDataset(train_data, tokenizer, max_len=32)
    block_test_ds = SingleBlockDataset(test_data, tokenizer, max_len=32)
    block_train_loader = DataLoader(block_train_ds, batch_size=128, shuffle=True)
    block_test_loader = DataLoader(block_test_ds, batch_size=128)

    print(f"  Train blocks: {len(block_train_ds)} (4 blocks x 1000 examples)")
    print(f"  Test blocks:  {len(block_test_ds)}")

    optimizer = torch.optim.AdamW(local_agent.parameters(), lr=1e-3, weight_decay=0.01)
    best_block_acc = 0.0

    t0 = time.time()
    for epoch in range(30):
        local_agent.train()
        total_loss = 0.0
        total_correct = 0
        total_n = 0

        for batch in block_train_loader:
            optimizer.zero_grad()
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            targets = batch["target"].to(device)

            out = local_agent(ids, mask)
            loss = nn.functional.cross_entropy(out["local_logits"], targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(local_agent.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item() * targets.size(0)
            preds = out["local_logits"].argmax(dim=-1)
            total_correct += (preds == targets).sum().item()
            total_n += targets.size(0)

        train_acc = total_correct / total_n

        # Test
        local_agent.eval()
        test_correct = 0
        test_n = 0
        with torch.no_grad():
            for batch in block_test_loader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                targets = batch["target"].to(device)
                out = local_agent(ids, mask)
                preds = out["local_logits"].argmax(dim=-1)
                test_correct += (preds == targets).sum().item()
                test_n += targets.size(0)

        test_acc = test_correct / test_n
        if test_acc > best_block_acc:
            best_block_acc = test_acc
            torch.save(local_agent.state_dict(), "/tmp/local_agent_pretrained.pt")

        if epoch % 5 == 0 or test_acc > 0.95:
            print(f"  Epoch {epoch:2d} | train_acc={train_acc:.3f} test_acc={test_acc:.3f} best={best_block_acc:.3f}")

        if best_block_acc >= 0.99:
            print(f"  Early stop: block accuracy reached {best_block_acc:.3f}")
            break

    stage1_time = time.time() - t0
    print(f"\n  Stage 1 complete: best block accuracy = {best_block_acc:.3f} ({stage1_time:.1f}s)")

    # Reload best checkpoint
    local_agent.load_state_dict(torch.load("/tmp/local_agent_pretrained.pt", weights_only=True))

    # ────────────────────────────────────────────────────────────────
    # STAGE 2: Freeze LocalAgent, train segmenter + aggregator
    # ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("STAGE 2: Train segmenter + aggregator (LocalAgent frozen)")
    print("=" * 70)

    # Build components
    segmenter = LearnedSegmenter(
        vocab_size=vocab_size, d_model=64, nhead=4, num_layers=2,
        dim_feedforward=256, max_segments=8, max_len=256, dropout=0.1,
    )
    aggregator = GlobalAggregator(**GLOBAL_CFG)
    summary_net = nn.Sequential(
        nn.Linear(64, 128), nn.GELU(), nn.Dropout(0.1),
        nn.Linear(128, 32),
    )

    model = TwoStageHTN(segmenter, local_agent, aggregator, summary_net, max_segments=8)
    model.to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"  Trainable params: {trainable_params:,}")
    print(f"  Frozen params:    {frozen_params:,} (LocalAgent)")

    train_ds = BenchmarkDataset(train_data, tokenizer, max_len=256)
    test_ds = BenchmarkDataset(test_data, tokenizer, max_len=256)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-3, weight_decay=0.01,
    )

    best_test_acc = 0.0
    n_epochs = 50
    t0 = time.time()

    for epoch in range(n_epochs):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_n = 0
        tau = max(0.1, 1.0 * (0.9 ** epoch))

        for batch in train_loader:
            optimizer.zero_grad()
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            targets = batch["target"].to(device)
            int_targets = batch["intermediate_targets"].to(device)

            out = model(ids, mask, tau=tau)
            loss = nn.functional.cross_entropy(out["logits"], targets)

            # Hungarian-matched local loss
            if "local_logits" in out:
                from scipy.optimize import linear_sum_assignment
                local_logits = out["local_logits"]
                bs, n_segs, nc = local_logits.shape
                n_tgt = int_targets.shape[1]

                matched_loss = torch.tensor(0.0, device=device)
                n_matched = 0
                for b in range(bs):
                    valid_tgts = [j for j in range(min(n_tgt, n_segs))
                                  if int_targets[b, j].item() >= 0]
                    if not valid_tgts:
                        continue
                    cost = torch.zeros(n_segs, len(valid_tgts))
                    for si in range(n_segs):
                        for ti_idx, ti in enumerate(valid_tgts):
                            cost[si, ti_idx] = nn.functional.cross_entropy(
                                local_logits[b, si].unsqueeze(0),
                                int_targets[b, ti].unsqueeze(0),
                            )
                    row_ind, col_ind = linear_sum_assignment(cost.detach().cpu().numpy())
                    for r, c in zip(row_ind, col_ind):
                        matched_loss = matched_loss + cost[r, c]
                        n_matched += 1
                if n_matched > 0:
                    loss = loss + 0.5 * (matched_loss / n_matched)

            # Load-balance loss
            if "load_balance_loss" in out:
                loss = loss + 0.1 * out["load_balance_loss"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item() * targets.size(0)
            preds = out["logits"].argmax(dim=-1)
            total_correct += (preds == targets).sum().item()
            total_n += targets.size(0)

        train_acc = total_correct / total_n

        # Evaluate
        model.eval()
        test_correct = 0
        test_n = 0
        with torch.no_grad():
            for batch in test_loader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                targets = batch["target"].to(device)
                out = model(ids, mask, tau=tau)
                preds = out["logits"].argmax(dim=-1)
                test_correct += (preds == targets).sum().item()
                test_n += targets.size(0)

        test_acc = test_correct / test_n
        if test_acc > best_test_acc:
            best_test_acc = test_acc

        if epoch % 5 == 0 or test_acc > 0.58:
            # Check segment distribution
            model.eval()
            with torch.no_grad():
                b = next(iter(test_loader))
                out = model(b["input_ids"], b["attention_mask"], tau=tau)
                sp = out["segment_probs"]
                hard = sp.argmax(dim=-1)[0]
                am = b["attention_mask"][0]
                active = out["segment_mask"][0].sum().item()
                counts = [(hard[am.bool()] == s).sum().item() for s in range(8)]
            tag = " <<<" if test_acc > 0.58 else ""
            print(f"  Epoch {epoch:2d} | tau={tau:.2f} | train={train_acc:.3f} test={test_acc:.3f} "
                  f"best={best_test_acc:.3f} | active={active:.0f} segs={counts}{tag}")
        else:
            tag = " <<<" if test_acc > 0.58 else ""
            print(f"  Epoch {epoch:2d} | tau={tau:.2f} | train={train_acc:.3f} test={test_acc:.3f} "
                  f"best={best_test_acc:.3f}{tag}")

    stage2_time = time.time() - t0

    # ────────────────────────────────────────────────────────────────
    # SUMMARY
    # ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"  Stage 1 (block pre-training): {best_block_acc:.3f} accuracy ({stage1_time:.1f}s)")
    print(f"  Stage 2 (routing + aggregation): {best_test_acc:.3f} accuracy ({stage2_time:.1f}s)")
    print()
    print("  Comparison on tree_parity:")
    print(f"    Oracle-HTN:           1.000  (oracle boundaries)")
    print(f"    Two-Stage Learned:    {best_test_acc:.3f}  (pre-trained agent + learned routing)")
    print(f"    End-to-End Learned:   0.520  (everything trained together)")
    print(f"    Flat Transformer:     0.515  (no hierarchy)")
    print()
    if best_test_acc > 0.60:
        print("  >>> Two-stage training HELPS — pre-trained capabilities + learned routing")
    elif best_test_acc > 0.55:
        print("  >>> Modest improvement — routing is still hard but agent helps")
    else:
        print("  >>> Routing remains the bottleneck even with competent agents")


if __name__ == "__main__":
    main()
