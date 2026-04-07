"""Neural model architectures for the HAN Separation Benchmark.

This sub-package provides four model baselines that span the spectrum from
fully flat processing to fully hierarchical processing.  They are designed
as a controlled ablation ladder.

Terminology Note
----------------
The hierarchical models here are **HTN** (Hierarchical Transformer Network)
variants — train-time, end-to-end neural architectures.  They are *not* HAN
(Hierarchical Agentic Network), which is a test-time coordination regime
over frozen atomic agents.  HTN serves as a proxy to test one prediction
of the HAN theory: that compositional tasks should favour hierarchical
processing.

Model Hierarchy (increasing structural inductive bias)
------------------------------------------------------
1. ``FlatTransformer``
   Pure encoder-only transformer.  Sees the entire input as a flat token
   sequence with no structural hint.  This is the *null hypothesis*
   baseline: if it matches HTN performance on positive-case tasks, the
   hierarchical inductive bias is unnecessary.

2. ``FlatTransformerIntermediate``
   Same flat architecture, but with auxiliary cross-attention heads that
   predict intermediate states (block parities, carry bits, subtree
   values).  This tests whether providing *supervision targets* for local
   summaries is enough — without architectural decomposition — to close
   the gap with HTNs.

3. ``OracleHTN``
   Two-level hierarchy with *ground-truth* segment boundaries supplied at
   inference time.  A shared ``LocalAgent`` transformer processes each
   segment independently, producing a fixed-size summary vector.  A
   ``GlobalAggregator`` transformer then attends over the ordered sequence
   of summaries and emits the final prediction.  This model isolates the
   benefit of *architectural* decomposition, assuming perfect routing.

4. ``LearnedHTN``
   Same two-level hierarchy, but segment boundaries are *learned* via a
   ``LearnedSegmenter`` that uses Gumbel-softmax soft routing to assign
   each token to one of ``max_segments`` groups.  Summaries are then
   computed as weighted pools of token representations within each group.
   This is the most realistic HTN variant: it must discover both the
   decomposition *and* the summarisation strategy from data alone.

Scientific Implications
-----------------------
* On positive-case tasks (where local summaries suffice), the expected
  ordering is: Flat < Flat+Intermediate <= Learned-HTN < Oracle-HTN.
* On negative-control tasks (where local summaries do *not* suffice),
  HTNs should show *no* advantage or even a disadvantage relative to the
  flat baselines, because the hierarchical bottleneck discards globally
  entangled information.
* A significant gap between Oracle-HTN and Learned-HTN quantifies the
  difficulty of *learning to route* versus being told the correct routing.
"""
