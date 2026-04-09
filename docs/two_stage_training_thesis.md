# Two-Stage Training Thesis for HAN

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

*This document should be updated with experimental results once the
two-stage experiment is complete.*
