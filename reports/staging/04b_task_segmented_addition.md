### Segmented Addition -- Sequential Carry Propagation (Positive Case 2)

**Motivation.**
Segmented Addition tests hierarchical processing on a problem with *serial
dependencies* between segments. Unlike Tree Parity, where segments are fully
independent, binary addition requires carry propagation from the
least-significant chunk to the most-significant chunk. The local summary of
each chunk is a (partial\_sum, carry\_out) pair that depends on the carry\_in from
the previous chunk. The task is still compositionally decomposable -- each chunk
can independently compute its local addition given a carry-in bit -- but the
aggregator must process chunk summaries *in order*, threading a single-bit carry
through each step.

**Compositional structure.**
Given two N-bit binary numbers A and B, chunked into K pieces of size C:

    For chunk_i (LSB to MSB):
        sum_chunk_i, carry_out_i = add(A_chunk_i, B_chunk_i, carry_in_i)
    carry_in_0 = 0;  carry_in_{i+1} = carry_out_i

Summary type: carry-out bit per chunk (1-bit serial state).

**Configuration:** `total_bits=16, chunk_size=4, carry_density_mode=mixed`.
Training set: 1000 examples, test set: 200. Average input length: 36 tokens.
Label balance: 496/504 (train), 107/93 (test) -- well-balanced.

| Model | Accuracy (mean +/- 95% CI) | Params | Active-State Tokens |
|---|---|---|---|
| Oracle HTN | **0.823 +/- 0.012** | 305,892 | 16 |
| Flat+Aux | 0.555 +/- 0.020 | 305,988 | 36 |
| Flat Transformer | 0.540 +/- 0.035 | 271,810 | 36 |
| Learned HTN | 0.535 +/- 0.023 | 366,572 | 36 |

**Key audit.** Labels are balanced. Oracle seeds cluster tightly (0.815--0.835),
while flat seeds scatter more widely (0.515--0.575). The oracle's advantage is
consistent across all three seeds.

**Discussion.**
The oracle reaches 82.3% -- a substantial gain over the flat baselines, but
well short of perfection. This is by design. Carry propagation is *sequential*:
the carry-out of chunk i depends on the carry-in from chunk i-1. The
GlobalAggregator (a 2-layer transformer) must learn strict sequential logic
over 4 summary vectors. Transformers are inherently parallel processors that
struggle with strict serial chains: to correctly propagate carry through all 4
positions, the aggregator must learn an ordered state machine, which is a known
difficulty for attention-based models. The target is the final carry-out (not
the sum), so the aggregator must thread state through every position without
short-circuiting.

This is the benchmark's closest analogue to chain-of-thought reasoning, where
each step depends on the previous conclusion. The oracle's 28.3-point advantage
over the flat model (p = 0.0001, ***) confirms that compositional
decomposition helps even when aggregation is sequential, because it reduces the
problem from attending over 36 raw tokens to reasoning over 4 compact summaries.

**Plot reference:** See `fig1_accuracy_overview.png`, `fig2_training_curves.png`.
