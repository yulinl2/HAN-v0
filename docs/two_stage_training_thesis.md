# Two-Stage Training Thesis for HAN

> **Archived interpretation after accepted #31 (2026-12-26):** The April document below is an archival optimization hypothesis and result. Its asserted root cause, gradient-routing impossibility and architectural necessity are not identified by the unequal information/supervision, failed variants or test-selected observations. The current question is mechanism under matched observation, supervision and costs. See the [source-pinned actor/channel audit](evidence/2026-12-25-actor-channel/audit.md) and [current interpretation](../reports/BENCHMARK_REPORT.md#current-interpretation-and-next-decision).

**Date:** 2026-04-09
**Context:** Insight from Learned-HTN debugging session

---

## The Problem with End-to-End Hierarchy Learning

Learned-HTN trains router + local agent + aggregator simultaneously via
Gumbel-softmax routing. Despite fixing all mechanical bugs (aux loss,
load balancing, temperature annealing, Hungarian matching), it remains
at chance (0.520) on tree_parity where Oracle-HTN achieves 1.000.

**Root cause:** Chicken-and-egg optimization.
- The router can't learn without a competent local agent (no useful
  summary gradient to route toward)
- The local agent can't learn without correct routing (receives random
  token subsets, contradictory supervision)

---

## The Two-Stage Insight

HAN in practice is NOT end-to-end MoE-style routing. It is two-stage:

**Stage 1 — Atomic capability training:**
Train the local agent to be a competent summarizer on isolated inputs.
No routing needed — just give it clean single-block examples.

**Stage 2 — Coordination training:**
Freeze the local agent. Train only the router + aggregator on full
composite inputs. The local agent is a fixed, competent black box.

This breaks the chicken-and-egg:
- Stage 1 has no routing ambiguity (single blocks, clean supervision)
- Stage 2 has no summarization ambiguity (agent is competent, only
  routing and aggregation need to be learned)

---

## Mapping to Practice

| Stage | Toy Benchmark | LLM Reality |
|---|---|---|
| Stage 1 | Train LocalAgent on single-block parity | Pre-training (LLM learns to summarize, verify, reason) |
| Stage 2 | Freeze agent, train router + aggregator | Learn orchestration policy (planner learns decomposition) |
| Deployment | Fixed weights, hierarchical inference | Capable models + coordination layer (potentially self-adapting) |

The realistic HAN — pre-trained base models with test-time orchestration
— is exactly Stage 2 at inference time, where Stage 1 was pre-training.

---

## Experimental Plan

### Stage 1: Pre-train LocalAgent
- Generate isolated single-block examples (one block → parity)
- Train the Oracle-HTN's LocalAgent architecture on this simple task
- Verify it achieves near-perfect single-block accuracy

### Stage 2: Train Router + Aggregator
- Load pre-trained LocalAgent weights, freeze them
- Give full composite inputs (4 blocks + distractors)
- Train only the segmenter (router) and GlobalAggregator
- The aux loss now gives meaningful signal because the frozen agent
  produces consistent summaries regardless of routing quality

### Expected outcome
- Stage 1 should converge quickly (simple binary classification)
- Stage 2 should show clear learning because:
  - When tokens from one block land in a segment → agent produces
    correct parity → correct aux loss signal → routing improves
  - When tokens from mixed blocks land in a segment → agent produces
    wrong parity → wrong aux loss signal → routing is penalized
  - This creates a clean optimization landscape for the router

### Controls
- Compare: end-to-end Learned-HTN (current, ~0.52)
- Compare: Oracle-HTN (1.00)
- Compare: two-stage Learned-HTN (this experiment)
- Run on negative controls too: two-stage should NOT help on
  crossblock_match or global_hash (no decomposition to exploit)

---

## Theoretical Significance

If two-stage Learned-HTN significantly outperforms end-to-end:
1. **Validates the two-stage thesis** — hierarchy is learnable when
   base capabilities are pre-trained
2. **Explains the LLM analogy** — pre-trained models + orchestration
   works because Stage 1 (pre-training) is already done
3. **Quantifies the routing difficulty** — the gap between two-stage
   and oracle measures pure routing difficulty (without the confound
   of simultaneous capability learning)
4. **Preserves negative controls** — two-stage should still fail on
   tasks without decomposable structure

If two-stage does NOT help:
- The routing problem itself is hard even with competent agents
- This would suggest that orchestration requires more than learning
  from task loss — it needs explicit structural knowledge (human or
  planner-provided), which is itself a finding about test-time HAN

---

## Experimental Results (2026-04-09)

### Stage 1: Pre-train LocalAgent
- **Dataset**: 4000 single-block examples (4 blocks × 1000 tree_parity instances)
- **Result**: **1.000 test accuracy** after 1 epoch (4.3s)
- The LocalAgent trivially learns single-block parity

### Stage 2: Freeze LocalAgent, train router + aggregator
- **Trainable params**: 195,946 (segmenter + aggregator + summary_net)
- **Frozen params**: 78,882 (LocalAgent)
- **Training**: 50 epochs, tau annealing 1.0→0.1, Hungarian-matched aux loss, load-balance loss
- **Result**: **0.515 test accuracy** (chance level)

### Segment routing never converges
The segment distributions remain random throughout training:
```
Epoch  0: segs=[1, 18, 0, 2, 33, 36, 0, 0]   (lumpy, 2 dominant)
Epoch 10: segs=[8, 15, 6, 0, 22, 11, 27, 1]   (scattered)
Epoch 25: segs=[11, 14, 19, 3, 9, 9, 20, 5]   (drifting)
Epoch 40: segs=[4, 22, 1, 2, 20, 41, 0, 0]    (mode collapse attempt)
Epoch 45: segs=[3, 18, 11, 2, 14, 1, 40, 1]   (still chaotic)
```
The router never discovers the 4-block structure (~22 tokens each).

### Final comparison on tree_parity

| Model | Accuracy | Notes |
|---|---|---|
| Oracle-HTN | 1.000 | Ground-truth segment boundaries |
| **Two-Stage Learned** | **0.515** | Pre-trained agent + learned routing |
| End-to-End Learned | 0.520 | Everything trained together |
| Flat Transformer | 0.515 | No hierarchy at all |

### Interpretation

**The two-stage thesis is partially validated but reveals a deeper finding:**

1. **Stage 1 validates the atomic capability thesis** — the LocalAgent
   achieves perfect accuracy on isolated blocks instantly (1 epoch).
   Pre-training works.

2. **Stage 2 reveals that routing is the fundamental bottleneck** — even
   with a perfect frozen agent that provides clean reward signal (correct
   parity for clean segments, garbage for mixed segments), gradient-based
   routing via Gumbel-softmax cannot discover discrete partitions.

3. **End-to-end HTN degenerates to a flat model** — the soft routing
   converges to a smooth average over all tokens. The hierarchical
   architecture is formally present but functionally equivalent to flat
   attention. This is because:
   - The routing function `softmax(W·h)` is smooth
   - Gradient descent prefers smooth solutions
   - Discrete partitioning requires a discontinuous function
   - The Gumbel-softmax trick cannot bridge this gap at scale

4. **Implication for real HAN systems**: Orchestration cannot be learned
   end-to-end from task loss alone. It requires either:
   - Explicit structural knowledge (oracle boundaries, human decomposition)
   - Stronger inductive biases (programs, search-based routing)
   - Non-gradient optimization (RL, evolutionary, combinatorial search)
   - This explains why real test-time HAN works: LLMs provide the
     "oracle" via their pre-trained understanding of task structure

---

*Full experiment log: `reports/results/two_stage_experiment.txt`*
