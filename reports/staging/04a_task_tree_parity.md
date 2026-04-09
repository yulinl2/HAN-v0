### Tree Parity -- Independent Decomposition (Positive Case 1)

**Motivation.**
Tree Parity is the *cleanest* positive-case task in the benchmark. The input is
partitioned into independent blocks, each containing a mix of relevant and
distractor bits. A compact local summary -- the XOR of the relevant bits -- is
both sufficient and verifiable per block, and the global target is a
deterministic XOR tree over those summaries. Because XOR is associative and the
block parities are independent, a hierarchical model that correctly summarises
each block can solve the task with O(B) local work regardless of total input
length.

**Compositional structure.**
Given blocks b\_1, ..., b\_K with relevant-bit sets R\_i:

    local_summary_i  =  sum(R_i) mod 2          (1-bit block parity)
    target           =  XOR(local_summary_1, ..., local_summary_K)

Each block summary is exactly 1 bit, independently computable, and the
aggregation rule is trivially learnable.

**Configuration:** `num_blocks=4, block_size=8, num_relevant_per_block=3`.
Training set: 1000 examples, test set: 200. Average input length: 90 tokens.
Label balance: 506/494 (train), 97/103 (test) -- near-perfect.

| Model | Accuracy (mean +/- 95% CI) | Params | Active-State Tokens |
|---|---|---|---|
| Oracle HTN | **1.000 +/- 0.000** | 156,644 | 16 |
| Flat+Aux | 0.518 +/- 0.012 | 156,868 | 90 |
| Flat Transformer | 0.515 +/- 0.017 | 122,562 | 90 |
| Learned HTN | 0.515 +/- 0.017 | 217,324 | 90 |

**Key audit.** Labels are balanced to within 1.2% in train and 3% in test.
All three seeds for the oracle converge to 1.000; all three seeds for the flat
models remain at chance (~0.50). Variance across seeds is negligible for every
model, confirming these are stable outcomes rather than lucky draws.

**Discussion.**
The oracle achieves perfect accuracy by epoch 3 (seed 42), converging from 50%
to 100% in a single epoch once the local agent discovers block parity. This is
the benchmark's cleanest demonstration of compositional advantage: the oracle
operates on only 16 active-state tokens (4 summary vectors), while the flat
models must attend over all 90 tokens. The flat models never escape chance
performance. To succeed, a flat transformer would need to (a) discover which 3
of 8 bits per block are relevant, (b) compute parity over those bits, and
(c) XOR the results across 4 blocks -- all via attention over the full
sequence. With only 1000 training examples, this implicit function is too
complex for the flat architecture to learn.

Oracle vs Flat pairwise: diff = +0.485, p < 0.0001 (***).

**Plot reference:** See `fig1_accuracy_overview.png`, `fig2_training_curves.png`.
