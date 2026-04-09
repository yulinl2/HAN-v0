## 7. Budget and Cost Analysis

This section examines the computational cost of each model family across four
dimensions: active-state tokens, parameter count, inference latency, and
training time.  The central finding is that Oracle-HTN achieves higher accuracy
at lower or comparable cost on most metrics, contradicting the intuition that
better results must require larger budgets.

### 7.1 Active-State Tokens

Active-state tokens measure what the model must hold jointly in its attention
window during a single forward pass -- the working memory of inference.

- **Oracle-HTN**: 16 tokens (tree_parity, segmented_addition) to 64 tokens
  (tree_formula, sparse_certificate).  Because the local agent processes one
  segment at a time and emits a fixed-width summary, the aggregator never sees
  the raw input.
- **Flat models**: 36--488 tokens.  The entire input must be held at once,
  since the model has no decomposition boundary.

The key insight is that Oracle achieves *higher* accuracy with a *lower*
active-state burden.  The information bottleneck between local agent and
aggregator is a feature, not a bug.  By forcing the local agent to compress
each segment into a small summary, the architecture discards irrelevant
surface variation and retains only the bits that matter for the final answer.
This is directly analogous to how a well-designed API abstracts away
implementation details: less information flowing across the boundary makes
the downstream consumer's job easier, not harder.

### 7.2 Parameter Counts

| Model Family | Parameter Range |
|--------------|-----------------|
| Flat         | 122K -- 271K    |
| Flat+Aux     | 157K -- 306K    |
| Oracle-HTN   | 157K -- 306K    |
| Learned-HTN  | 217K -- 367K    |

Oracle-HTN and Flat+Aux share nearly identical parameter budgets because both
include an auxiliary prediction head.  The difference is purely architectural:
Oracle routes information through a local-then-global pipeline, while Flat+Aux
processes everything in one pass and merely adds a supervision target.
Despite matched parameter counts, Oracle vastly outperforms Flat+Aux
(e.g., 1.00 vs 0.52 on tree_parity), confirming that the performance gap is
structural, not a matter of model capacity.

Learned-HTN is the largest family (217K--367K) because it adds a trainable
segmenter module on top of the HTN backbone.  Despite this extra capacity,
it does not approach Oracle-level accuracy, underscoring that the routing
problem -- learning *where* to segment -- is harder than having more
parameters.

### 7.3 Inference Latency

- **Oracle-HTN**: 24--267 ms.  Fast on small tasks (tree_parity: ~25 ms for
  two 8-token segments plus aggregation), slower on sparse_certificate
  (~267 ms) due to processing 8 separate documents sequentially.
- **Flat**: 22--474 ms.  Scales with total input length since attention is
  quadratic in sequence length.

Oracle is notably faster on tree_parity (25 ms vs 65 ms) because it processes
two 16-token segments independently rather than attending over the full
90-token input.  On larger tasks the sequential segment processing adds
overhead, but Oracle never exceeds the Flat latency ceiling because each
segment is small.

### 7.4 Training Convergence

Oracle-HTN converges rapidly.  On the easier tasks (tree_parity,
sparse_certificate), the best validation accuracy is reached by epoch 2--6.
Even tree_formula, the hardest positive task, converges by epoch 21.  This
fast convergence reflects the reduced learning burden: the local agent only
needs to learn a segment-level function, and the aggregator only needs to
learn a summary-level function.  Neither component faces the full complexity
of the end-to-end mapping.

Flat models, by contrast, plateau at near-chance accuracy within the first
few epochs.  Early stopping (patience = 10 epochs) terminates training before
any meaningful learning occurs on most positive tasks.  The Flat model is not
failing to converge -- it is converging to the wrong solution, one that
ignores the hierarchical structure entirely and falls back on superficial
input statistics.

### 7.5 The Pareto Picture

Taken together, these four dimensions paint a consistent Pareto picture.
Oracle-HTN sits in the upper-left quadrant of every accuracy-vs-cost plot:
highest accuracy, lowest active-state burden, comparable parameters, faster
inference on small tasks, and dramatically faster training convergence.  There
is no accuracy-cost trade-off to navigate -- Oracle simply dominates.
