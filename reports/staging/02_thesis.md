# Scientific Thesis

## The claim under test

This benchmark tests a single, carefully scoped thesis:

> The HAN benchmark tests whether hierarchical architectures help
> **specifically** when hard raw-input dependence can be reorganized into
> computation over **small, sufficient, verifiable, compositional summaries**,
> and whether that gain appears on explicit **resource-performance frontiers**
> rather than as a vague universal win.

That sentence is dense, so here is what it means in plain language. Many
difficult tasks force a model to keep a large amount of raw input jointly
active in order to produce a correct answer. The thesis says: when a task
happens to admit a decomposition into small intermediate summaries -- each of
which can be computed locally, verified locally, and composed into a final
answer -- then a hierarchical architecture should outperform a flat one. The
gain should be visible not just as a higher accuracy number, but as a better
tradeoff on resource-performance frontiers (accuracy versus compute, accuracy
versus context length, accuracy versus noise level, and so on).

Crucially, the claim is **conditional**. It does not say hierarchy is always
better. It says hierarchy helps in a specific structural regime and should
weaken or fail outside that regime. A benchmark that only showed wins would be
incomplete; the negative controls matter just as much as the positive results.

## Minimal success criteria

The benchmark succeeds if it demonstrates all four of the following:

1. **Positive separation exists.** Hierarchy wins on at least one
   summary-compatible task family, by a statistically meaningful margin.

2. **The gain is structured.** The win appears on one or more explicit
   resource-performance frontiers, not merely as a raw score bump on a single
   operating point.

3. **The gain is not universal.** The hierarchical advantage weakens or
   disappears on negative-control tasks where no safe local summary exists.

4. **The gain strengthens under scale stress.** Longer sequences, more noise,
   deeper composition, or tighter budgets should expose clearer separation,
   not muddier results.

All four criteria must hold simultaneously. Meeting only one or two would
leave the thesis undersupported. In particular, criterion 3 is the
anti-overclaim guard: without it the project would risk drifting into the
unscientific statement that "hierarchy helped somewhere," which is not a
useful scientific finding.
