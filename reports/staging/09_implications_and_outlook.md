## 10. Implications for Test-Time Hierarchy and Language Reasoning

> **2026-12-26 status:** Historical April results only. The [current interpretation and next decision](../BENCHMARK_REPORT.md#current-interpretation-and-next-decision) supersede causal architecture and structural negative-control claims. Same-information/supervision comparisons, untouched evaluation and practical-effect margins are required. Earlier prose and data remain as provenance; no new run was conducted.

The Oracle-HTN results carry a sharp message for practitioners: the
*architecture* helps, not just the training signal.  Flat+Aux receives exactly
the same intermediate supervision targets as Oracle-HTN -- it knows what each
segment's summary should be, and it is rewarded for predicting them.  Yet
Flat+Aux achieves only 0.52 on tree_parity while Oracle reaches 1.00.  The
difference is not data, not labels, not model capacity (their parameter counts
are nearly identical at 157K--306K).  The difference is the structural
constraint: local processing followed by a bottleneck followed by global
aggregation.  This constraint forces the model to compress each segment before
reasoning over the ensemble, and that compression turns out to be the
mechanism that makes learning tractable.

For LLM-based hierarchical agents, these toy-scale findings point toward
concrete applications.  Long-context question answering, multi-document
synthesis, and repository-scale code reasoning all exhibit the same structural
signature as our positive-polarity tasks: the input decomposes into segments
(documents, files, passages), each segment can be summarized independently,
and the final answer depends on an aggregation of those summaries rather than
on fine-grained cross-segment token interactions.  The benchmark predicts that
hierarchical decomposition -- whether implemented as multi-agent pipelines,
retrieval-augmented generation with per-chunk summarization, or explicit
segment-and-aggregate prompting -- should yield gains on those tasks relative
to flat long-context processing.

The carry-propagation challenge in segmented_addition (82.3%) offers a
complementary warning.  Even when local summaries are perfect, aggregating
them can require sequential reasoning: carry_out[i] depends on carry_in[i],
which depends on carry_out[i-1].  This mirrors sequential chain-of-thought
reasoning in language, where each inference step depends on the conclusion of
the previous step.  A parallel transformer aggregator can approximate serial
chaining, but it hits a depth-dependent ceiling.  Practitioners building
hierarchical agents for tasks with sequential aggregation logic -- iterative
planning, multi-hop reasoning, incremental code refactoring -- should expect
imperfect aggregation and may need chain-of-thought prompting or recurrent
mechanisms to close the gap.

Finally, the negative controls (crossblock_match, global_hash) serve as
diagnostic guideposts.  They tell practitioners *where not* to apply
hierarchy.  Problems with hidden global dependencies that span all segments
(crossblock), or that require combining every input token into a single
cryptographic digest (global_hash), defeat the summary bottleneck by
construction.  Before deploying a hierarchical agent, practitioners should ask:
can each segment be summarized without reference to the others?  If not, a
flat architecture may be the more honest choice.

## 11. Limitations and Outlook

This benchmark operates entirely within Layer I of the planned evaluation
hierarchy: small synthetic tasks with known ground-truth decompositions, tiny
transformer models (64-dimensional embeddings, 2 layers), and CPU-only
training.  These constraints were deliberate -- they allow exhaustive
experimentation and unambiguous attribution of performance differences -- but
they limit the conclusions that can be drawn about real-world applicability.
Layer II realistic tasks, including LLM-based long-context question answering
and repository-scale code reasoning, are the next milestone on the benchmark
roadmap.

Statistical power is a known gap.  With only 3 seeds per configuration, the
tree_formula comparison between Oracle-HTN and Flat does not reach
significance (p = 0.26), even though Oracle holds the numerically highest mean.
A wider seed sweep (10--20 seeds) would resolve whether Oracle holds a genuine
edge on this task or whether all architectures converge to similar performance
once the root gate is provided.

The most consequential gap is between Oracle-HTN and Learned-HTN.  Oracle
receives perfect segment boundaries; Learned-HTN must discover them from data.
Learned-HTN does not approach Oracle-level accuracy on any task, achieving
gaps of 0.089 compared to Oracle's 0.360.  This means the *routing problem*
-- learning where to segment the input -- remains unsolved in our setting.
Closing this gap is the critical bridge between the theoretical promise
demonstrated by Oracle and practical deployment of hierarchical agents that
do not require hand-crafted decompositions.

Several evaluation dimensions prescribed by the benchmark program are not yet
implemented.  Length extrapolation (training on short inputs, testing on long),
noise injection, and structural variation splits would test whether
hierarchical advantages generalize beyond the training distribution.  These
splits are designed and documented but await implementation.

Model scale is deliberately tiny.  Whether the Oracle-vs-Flat separation
persists, widens, or narrows at larger model scales (wider embeddings, deeper
networks, larger datasets) is an open empirical question.  Scaling experiments
on GPU hardware would address this directly and are a natural next step.

The path forward has four priorities: (1) implement extrapolation and
robustness splits to test out-of-distribution generalization, (2) build
Layer II realistic tasks that bridge the gap between synthetic benchmarks and
language model deployment, (3) improve Learned-HTN routing through better
segmentation architectures or curriculum learning, and (4) run scaling
experiments to determine whether hierarchical advantages are stable across
model sizes.  Each of these steps converts one of the current limitations into
a concrete finding, progressively strengthening the empirical foundation for
hierarchical test-time reasoning.
