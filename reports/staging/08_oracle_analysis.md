## 9. Why Oracle Doesn't Always Hit 100%

Oracle-HTN receives a perfect decomposition: the segment boundaries are
correct, and the local agent sees exactly the right slice of input.  One might
expect this to guarantee perfect accuracy on every positive task.  It does not.
Understanding why is essential for predicting where hierarchical decomposition
will help in practice and where it will fall short.

### 9.1 Perfect Performance: tree_parity and sparse_certificate

Both tasks reach 100% test accuracy across all seeds.  They share three
properties that make them ideal for hierarchical processing.

First, the local summary is an exact 1-bit compression.  In tree_parity, each
subtree evaluates to 0 or 1.  In sparse_certificate, each document either
contains the target certificate or it does not.  No information is lost at the
bottleneck.

Second, the segments are statistically independent.  The value of one subtree
or document tells you nothing about the others, so the local agent can
process each segment in isolation without any loss of relevant context.

Third, the aggregation function is trivial.  Tree_parity requires XOR over
the subtree parities.  Sparse_certificate requires checking whether at least
k documents contain the certificate (a simple counting threshold).  A small
transformer learns these functions perfectly with modest data.

### 9.2 Strong but Imperfect: segmented_addition (82.3%)

Segmented addition asks the model to add multi-digit numbers where each digit
pair is presented as a separate segment.  The local agent can compute the
per-position sum and local carry with perfect accuracy.  The difficulty lies
in carry propagation, which is inherently sequential: carry_out[i] depends on
carry_in[i], which equals carry_out[i-1].

A transformer aggregator processes all positions in parallel via
self-attention.  To simulate serial carry threading, it must learn attention
patterns that effectively chain information from the least-significant to the
most-significant position across multiple layers.  This is a well-studied
hard problem for transformers: learning sequential state machines from
examples requires depth proportional to the chain length, and our 2-layer
aggregator has limited sequential capacity.

The practical implication is direct.  Real chain-of-thought reasoning has
similar sequential dependencies -- each reasoning step depends on the
conclusion of the previous step.  Even with perfect local summaries,
aggregating them in the correct order requires sequential compute.  A parallel
architecture can approximate this, but it hits a ceiling determined by model
depth and the length of the dependency chain.

### 9.3 Good but Modest: tree_formula (71.0%)

Tree_formula asks the model to evaluate a Boolean formula tree with 5
different gate types (AND, OR, XOR, NAND, NOR) at the root.  This creates two
compounding difficulties.

First, the aggregation function is gate-specific.  AND, OR, and XOR have
different truth tables, and the aggregator must learn all five mappings and
select the correct one based on the root gate identifier.  With 1000 training
examples spread across 5 gate types and 4 possible subtree-value combinations
(00, 01, 10, 11), each specific (gate, value-pair) combination appears only
about 50 times -- a thin margin for reliable learning.

Second, the local agent faces genuine complexity.  Each depth-2 subtree
contains 7 nodes with mixed gate types.  The local agent must learn to
evaluate arbitrary Boolean circuits, not just a single gate.  While the
segment boundary is correct, the *within-segment* computation is nontrivial.

A revealing debugging lesson emerged during development.  An early version of
the decomposition omitted the root gate type from the aggregator's input,
dropping Oracle accuracy to 0.57.  Restoring the root gate recovered
performance to 0.71.  The lesson: the decomposition must expose ALL relevant
information to each component.  Missing even a single bit (the gate type) can
collapse performance from strong to mediocre.

### 9.4 General Principle

Oracle-HTN performance is a function of three factors:

- **Summary exactness**: Is the local summary a lossless compression of the
  task-relevant information?
- **Aggregation complexity**: Is the function over summaries simple (XOR,
  counting) or complex (serial carry, gate-conditional logic)?
- **Data efficiency**: Does the training set provide enough examples of each
  aggregation sub-case?

Performance is perfect when the summary is exact and the aggregation is
trivial.  Performance degrades gracefully when the summary is exact but the
aggregation requires sequential computation (segmented_addition) or must
generalize across diverse sub-cases with limited data (tree_formula).  This
framework predicts that hierarchical agents applied to real-world tasks will
perform best when the decomposition boundaries align with natural information
boundaries and the aggregation logic is compositional rather than sequential.
