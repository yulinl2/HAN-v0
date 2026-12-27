"""Historical diagnostic reproduction; not current research dispatch."""
from src.research_scope import require_historical_cli
require_historical_cli()
import os
os.environ["TQDM_DISABLE"] = "1"
os.environ["TRAIN_NUM_WORKERS"] = "0"

import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import numpy as np
from pathlib import Path

from src.generators.base import Example
from src.training.dataset import BenchmarkDataset, SimpleTokenizer
from src.models.htn_learned import LearnedHTN

# Load data
def load_examples(path):
    examples = []
    with open(path) as f:
        for line in f:
            examples.append(Example.from_dict(json.loads(line)))
    return examples

train_examples = load_examples("data/tree_parity/iid_train.jsonl")
test_examples = load_examples("data/tree_parity/iid_test.jsonl")

# Show a sample example
ex = train_examples[0]
print("=== Sample Example ===")
print(f"Input text (first 300 chars): {ex.input_text[:300]}")
print(f"Target: {ex.target}")
print(f"Intermediate targets: {ex.intermediate_targets}")
print(f"Oracle structure blocks count: {len(ex.oracle_structure.get('blocks', []))}")
if 'blocks' in ex.oracle_structure:
    for b in ex.oracle_structure['blocks']:
        print(f"  Block {b['block_id']}: {b['tokens']}")
print()

# Build tokenizer and datasets
tokenizer = SimpleTokenizer()
tokenizer.build_vocab(train_examples + test_examples)
print(f"Vocab size: {tokenizer.vocab_size}")

max_len = 256
train_dataset = BenchmarkDataset(train_examples, tokenizer, max_len, "word")
test_dataset = BenchmarkDataset(test_examples, tokenizer, max_len, "word")

# Check sequence lengths
sample = train_dataset[0]
print(f"Input shape: {sample['input_ids'].shape}")
print(f"Attention mask sum (actual length): {sample['attention_mask'].sum().item()}")
print(f"Intermediate targets: {sample['intermediate_targets'][:8]}")
print()

# Count tokens in a typical input
ids = sample['input_ids']
nonpad = (ids != 0).sum().item()
print(f"Non-pad tokens in sample: {nonpad}")

# Build model with config from yaml
model_config = {
    "vocab_size": tokenizer.vocab_size,
    "d_model": 128,
    "nhead": 4,
    "num_layers": 2,
    "dim_feedforward": 256,
    "summary_dim": 32,
    "max_segments": 16,
    "global_d_model": 64,
    "global_nhead": 2,
    "global_num_layers": 2,
    "global_dim_feedforward": 256,
    "num_classes": 2,
    "max_len": max_len,
    "dropout": 0.1,
}

device = torch.device("cpu")
model = LearnedHTN(**model_config).to(device)
param_count = sum(p.numel() for p in model.parameters())
print(f"LearnedHTN parameters: {param_count:,}")

# Count params in sub-modules
seg_params = sum(p.numel() for p in model.segmenter.parameters())
summary_params = sum(p.numel() for p in model.summary_net.parameters())
local_cls_params = sum(p.numel() for p in model.local_classifier.parameters())
global_params = sum(p.numel() for p in model.global_aggregator.parameters())
print(f"  Segmenter: {seg_params:,}")
print(f"  Summary net: {summary_params:,}")
print(f"  Local classifier: {local_cls_params:,}")
print(f"  Global aggregator: {global_params:,}")
print()

# DataLoader
from torch.utils.data import DataLoader
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)

# Training with diagnostics
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

print("=== Training with Diagnostics ===\n")

for epoch in range(20):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    # Diagnostics accumulators
    all_segment_probs = []
    all_segment_masks = []
    grad_norms = {"segmenter": [], "summary_net": [], "local_classifier": [], "global_aggregator": []}

    for batch_idx, batch in enumerate(train_loader):
        optimizer.zero_grad()

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        targets = batch["target"].to(device)

        out = model(input_ids, attention_mask)
        logits = out["logits"]
        loss = nn.functional.cross_entropy(logits, targets)

        # NOTE: Check if intermediate loss is applied for htn_learned in train.py
        # Spoiler: it is NOT. The train_epoch only adds aux loss for htn_oracle and flat_intermediate

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Collect diagnostics
        total_loss += loss.item() * targets.size(0)
        preds = logits.argmax(dim=-1)
        total_correct += (preds == targets).sum().item()
        total_samples += targets.size(0)

        # Save segment_probs for analysis (last batch of epoch)
        if batch_idx == len(train_loader) - 1:
            seg_probs = out["segment_probs"].detach()
            seg_mask = out["segment_mask"].detach()
            all_segment_probs.append(seg_probs)
            all_segment_masks.append(seg_mask)

            # Compute gradient norms
            for name, module in [("segmenter", model.segmenter),
                                  ("summary_net", model.summary_net),
                                  ("local_classifier", model.local_classifier),
                                  ("global_aggregator", model.global_aggregator)]:
                total_norm = 0.0
                for p in module.parameters():
                    if p.grad is not None:
                        total_norm += p.grad.data.norm(2).item() ** 2
                grad_norms[name] = total_norm ** 0.5

    scheduler.step()

    # Eval
    model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["target"].to(device)
            out = model(input_ids, attention_mask)
            preds = out["logits"].argmax(dim=-1)
            test_correct += (preds == targets).sum().item()
            test_total += targets.size(0)

    train_acc = total_correct / total_samples
    test_acc = test_correct / test_total
    avg_loss = total_loss / total_samples

    # Analyze segment probs from last batch
    sp = all_segment_probs[-1]  # (batch, seq_len, max_segments)

    # Entropy of segment assignment per token
    # sp is from Gumbel-softmax, so already sum-to-1 along dim=-1
    eps = 1e-8
    entropy_per_token = -(sp * (sp + eps).log()).sum(dim=-1)  # (batch, seq_len)
    max_entropy = np.log(model.max_segments)
    mean_entropy = entropy_per_token.mean().item()

    # Average assignment to each segment (across all tokens)
    avg_per_segment = sp.mean(dim=(0, 1))  # (max_segments,)

    # How many segments are "active" (get >5% of total weight)
    total_weight_per_seg = sp.sum(dim=1).mean(dim=0)  # avg across batch: (max_segments,)
    active_segments = (total_weight_per_seg > 0.5).sum().item()

    # Sharpness: fraction of tokens where max segment prob > 0.8
    max_probs = sp.max(dim=-1).values
    sharp_frac = (max_probs > 0.8).float().mean().item()

    # Segment mask from model
    sm = all_segment_masks[-1]  # (batch, max_segments)
    avg_active_mask = sm.mean(dim=0)

    if epoch % 2 == 0 or epoch == 19:
        print(f"Epoch {epoch:2d} | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")
        print(f"  Entropy: {mean_entropy:.4f} (max={max_entropy:.4f}, ratio={mean_entropy/max_entropy:.4f})")
        print(f"  Sharp tokens (max prob>0.8): {sharp_frac:.4f}")
        print(f"  Active segments (weight>0.5): {active_segments}")
        print(f"  Avg weight per segment: {avg_per_segment.numpy().round(3)}")
        print(f"  Segment mask (active): {avg_active_mask.numpy().round(3)}")
        print(f"  Grad norms: seg={grad_norms['segmenter']:.4f} summary={grad_norms['summary_net']:.4f} "
              f"local_cls={grad_norms['local_classifier']:.4f} global={grad_norms['global_aggregator']:.4f}")
        print()

# Final detailed analysis
print("\n=== Final Detailed Analysis ===\n")
model.eval()
with torch.no_grad():
    batch = next(iter(test_loader))
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    targets = batch["target"].to(device)
    int_targets = batch["intermediate_targets"]

    out = model(input_ids, attention_mask)
    sp = out["segment_probs"]  # (batch, seq_len, max_segments)

    # For the first example, show segment assignments
    sp0 = sp[0]  # (seq_len, max_segments)
    mask0 = attention_mask[0]
    actual_len = mask0.sum().item()
    sp0_actual = sp0[:int(actual_len)]

    print(f"Example 0: actual length = {actual_len}")
    print(f"  Target: {targets[0].item()}")
    print(f"  Intermediate targets: {int_targets[0][:8].tolist()}")
    print(f"  Predicted: {out['logits'][0].argmax().item()}")
    print()

    # Show assignment distribution for first few tokens vs last few
    print("  Segment probs for first 5 tokens:")
    for i in range(min(5, int(actual_len))):
        probs = sp0_actual[i].numpy()
        top3_idx = np.argsort(probs)[-3:][::-1]
        top3_vals = probs[top3_idx]
        print(f"    Token {i}: top segments = {list(zip(top3_idx, top3_vals.round(3)))}, entropy={-(probs * np.log(probs + 1e-8)).sum():.3f}")

    print(f"\n  Segment probs for last 5 tokens:")
    for i in range(max(0, int(actual_len)-5), int(actual_len)):
        probs = sp0_actual[i].numpy()
        top3_idx = np.argsort(probs)[-3:][::-1]
        top3_vals = probs[top3_idx]
        print(f"    Token {i}: top segments = {list(zip(top3_idx, top3_vals.round(3)))}, entropy={-(probs * np.log(probs + 1e-8)).sum():.3f}")

    # Check: are different tokens going to different segments?
    assignments = sp0_actual.argmax(dim=-1).numpy()
    unique_assignments = np.unique(assignments)
    print(f"\n  Unique segment assignments (argmax): {unique_assignments}")
    print(f"  Assignment counts: {dict(zip(*np.unique(assignments, return_counts=True)))}")

    # Check local_logits
    local_logits = out["local_logits"][0]  # (max_segments, 2)
    local_preds = local_logits.argmax(dim=-1)
    print(f"\n  Local logits (per segment):")
    for s in range(model.max_segments):
        ll = local_logits[s].numpy()
        print(f"    Segment {s}: logits={ll.round(3)}, pred={local_preds[s].item()}")

# Key investigation: does the training loop apply aux loss for htn_learned?
print("\n\n=== CRITICAL: Auxiliary Loss Analysis ===\n")
print("In train.py train_epoch():")
print("  - For model_type in ('htn_oracle',): aux loss IS applied (intermediate targets)")
print("  - For model_type == 'flat_intermediate': aux loss IS applied")
print("  - For model_type == 'htn_learned': aux loss IS NOT APPLIED!")
print("")
print("The Learned-HTN model outputs 'local_logits' (line 274 of htn_learned.py)")
print("but train.py's else branch (lines 146-165) only checks for 'intermediate_logits'")
print("(which is the FlatTransformerIntermediate key), NOT 'local_logits'.")
print("")
print("This means:")
print("  1. The local_classifier in LearnedHTN is NEVER supervised")
print("  2. The segmenter must learn routing from ONLY the final classification loss")
print("  3. The gradient signal from cross_entropy(final_logits, target) must flow")
print("     backward through: aggregator -> summaries -> weighted_pool -> segment_probs")
print("  4. This is an extremely weak and indirect signal for learning segmentation")

# Additional: check the Gumbel-softmax temperature
print("\n=== Gumbel-Softmax Temperature ===")
print(f"Temperature tau=1.0 (hardcoded in LearnedSegmenter.forward, line 160)")
print("At tau=1.0, Gumbel-softmax produces relatively diffuse (not sharp) assignments.")
print("With 16 segments and tau=1.0, assignments will be spread across many segments,")
print("making it hard for any single segment to capture a meaningful subset of tokens.")
print("The 'hard=False' setting means we get SOFT (continuous) assignments, not straight-through.")

# Check: what does the Oracle get? 4 segments with ~8 tokens each
# What does Learned-HTN get? Up to 16 segments competing for ~40 tokens
print("\n=== Oracle vs Learned Comparison ===")
print(f"Tree parity: 4 blocks x 8 tokens = 32 content tokens")
print(f"Plus ~8 preamble tokens (instructions) = ~40 total tokens")
print(f"Oracle-HTN: receives 4 clean segments, each with exactly 8 block tokens")
print(f"Learned-HTN: must discover 4 groups among {actual_len} tokens across 16 possible segments")
print(f"  - The preamble text (instructions) has NO useful segment assignment")
print(f"  - The model has no incentive to route preamble differently from content")
print(f"  - With no auxiliary loss, there's no signal to make segments MEAN anything")
