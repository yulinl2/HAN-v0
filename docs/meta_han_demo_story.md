# Meta-HAN: The Report That Proved Its Own Thesis

> **Archived interpretation after accepted #31 (2026-12-26):** This April report-writing anecdote is an archived observation of differently executed attempts, not a matched causal experiment or proof of the HAN thesis. The original title and narrative below are historical claims; do not use them to authorize a new research dispatch. See the [source-pinned actor/channel audit](evidence/2026-12-25-actor-channel/audit.md) and [current interpretation](../reports/BENCHMARK_REPORT.md#current-interpretation-and-next-decision).

**Date:** 2026-04-09
**Context:** While generating the comprehensive benchmark report for the HAN separation benchmark, we accidentally ran a real-world demonstration of the HAN thesis itself.

---

## The Task

Write a ~1000-line scientific benchmark report covering 6 task families, 4 models, 3 seeds, 8 figures, statistical significance tests, budget analysis, and theoretical implications.

This is a **long-context evidence aggregation and synthesis task** — exactly the kind of task the HAN benchmark predicts hierarchy should help with.

---

## What Happened

### Attempt 1: Flat Agent (the "null hypothesis")

A single agent was asked to read all source files, results JSONs, plot descriptions, generator docstrings, model docstrings, theory documents, and write the entire report in one pass.

| Metric | Value |
|---|---|
| Architecture | Single flat agent, full-context window |
| Tool calls | 45 |
| Duration | **2,385 seconds (40 minutes)** |
| Result | **Timed out.** |

The agent drowned in context. It kept reading more files, losing track of earlier findings, and never produced output. Classic **active-state overload** — too much raw detail held jointly active.

### Attempt 2: Flat Aggregator (a "retrieval-augmented flat" approach)

Pre-summarized staging files were written by local agents, then a single agent was asked to concatenate them.

| Metric | Value |
|---|---|
| Architecture | Single agent reads pre-written sections |
| Tool calls | 42 |
| Duration | **1,742 seconds (29 minutes)** |
| Result | **Timed out.** |

Even with pre-digested summaries, the flat aggregator couldn't finish. The aggregation task itself was too large for a single pass.

### Attempt 3: HAN-Style Hierarchical Pipeline

The task was decomposed exactly as HAN prescribes:

1. **14 local agents** (the "LocalAgents"), each responsible for one section:
   - 4 positive task sections (tree_parity, seg_addition, tree_formula, sparse_cert)
   - 2 negative control sections (crossblock_match, global_hash)
   - Statistical significance section
   - Budget analysis section
   - Plots gallery section
   - Oracle analysis section ("Why doesn't oracle always hit 100%?")
   - Implications and outlook section
   - Metadata and methodology section
   - Model descriptions section
   - Executive summary section

2. **1 Python assembler** (the "GlobalAggregator") — a 50-line script that concatenated the local outputs with a table of contents.

| Metric | Value |
|---|---|
| Architecture | 14 parallel local agents + 1 deterministic aggregator |
| Total tool calls | ~150 across all agents |
| Duration | **~180 seconds (3 minutes)** |
| Result | **1,004-line report, complete and correct.** |

---

## The Numbers

| Approach | Type | Time | Tool Calls | Outcome |
|---|---|---|---|---|
| Flat Agent #1 | Flat (read everything, write everything) | 2,385s | 45 | **Timed out** |
| Flat Agent #2 | Flat + pre-summarized inputs | 1,742s | 42 | **Timed out** |
| HAN Pipeline | 14 local agents + assembler | ~180s | ~150 | **Success** (1,004 lines) |

**Elapsed time.** The two timeout durations were about 13.3 and 9.7 times
the duration of the successful run. Both flat completion times are unknown.

> [2026-12-22 follow-up on accuracy and work](accuracy_and_work.md).
> The “Timed out” rows retain the effort already spent. Only one pipeline
> delivered a report. Comparing total work would also require parallel
> resource use and independent verification of the report.

---

## Why This Maps to the HAN Thesis

The HAN benchmark thesis states:

> Hierarchical architectures help **specifically** when hard raw-input dependence can be reorganized into computation over **small, sufficient, verifiable, compositional summaries**.

The report-writing task has exactly this structure:

| HAN Property | Report-Writing Analogue |
|---|---|
| **Sufficiency** | Each section only needs its own task's data, not all 6 tasks' data |
| **Local verifiability** | Each section can be checked independently for correctness |
| **Compositionality** | The full report is the concatenation of independently valid sections |
| **Active-state reduction** | Each local agent holds ~5KB of context, not the full ~110KB results JSON |

The flat agents failed because they tried to hold **all** the evidence jointly active — the generator docstrings, model architectures, raw numbers, plot descriptions, theory documents, and narrative thread — in a single context window. The hierarchical pipeline succeeded because each local agent only needed its own slice.

---

## The Punchline

> The benchmark report about hierarchical decomposition was itself only writable via hierarchical decomposition.

This is not a contrived demo. It was an accidental discovery during real development. The flat agents were tried first (naturally — they're simpler). They failed. The hierarchical pipeline was built as a workaround. It worked immediately.

The failure mode matched the theory: **active-state overload on a task with compositional structure**. The fix matched the prescription: **decompose into local summaries, aggregate compactly**.

---

## Implications

1. **The HAN thesis generalizes beyond toy tasks.** The report-writing task is a real-world language synthesis problem, not a synthetic parity computation. Yet the same structural conditions (sufficiency, verifiability, compositionality) determined whether hierarchy helped.

2. **Test-time hierarchy matters.** This was not about training a model — it was about *inference-time* decomposition of a reasoning task. The same agent (Claude Opus 4.6) succeeded or failed depending on whether the task was presented flat or hierarchically.

3. **The negative-control intuition holds too.** If the report required tight cross-referencing between all sections (e.g., "ensure every number in section 3 is consistent with every number in section 7"), the hierarchical approach would have needed a verification pass — analogous to the negative-control tasks where local summaries are insufficient.

---

*Recorded during HAN benchmark development, April 2026.*
*Branch: `claude/review-and-iterate-u4jmA` | Commit: `45b66de`*
