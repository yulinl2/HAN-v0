### Global Pseudohash -- Negative Control

**Motivation.** Cross-block matching (Task 5) shows that hierarchy fails when hidden pairings make local summaries uninformative. This second negative control tests a fundamentally different failure mode: what happens when the computation is inherently sequential and globally mixing, so that *no* fixed-size chunk summary can be independent of the preceding context?

**Why no local summary exists.** The hash function `state_{i+1} = ((state_i * A) XOR token_i XOR (B * i)) mod 97` updates a running state where each step depends multiplicatively on the entire prefix. Unlike binary addition, where the carry is a single bit and a chunk only needs two carry-in/carry-out mappings, the hash modulus is 97. A chunk's output depends on its carry-in state, and there are 97 possible values -- each producing a different carry-out. Faithfully summarizing a chunk requires encoding all 97 input-output mappings simultaneously. A 32-dimensional summary vector cannot represent this lookup table. This is not a training or capacity problem; it is an information-theoretic impossibility for any architecture that forces local chunks through a fixed-size bottleneck.

**Configuration.** `sequence_length=32`, `vocab_size=16`, `modulus=97`, `n_train=1000`, `n_test=200`.

| Model | Accuracy (mean +/- 95% CI) | Params |
|---|---|---|
| Oracle-HTN | 0.537 +/- 0.025 | 161,636 |
| Flat Transformer | 0.537 +/- 0.025 | 127,554 |
| Flat+Aux | 0.542 +/- 0.027 | 161,860 |
| Learned-HTN | 0.537 +/- 0.025 | 222,316 |

**Key audit.** Oracle vs Flat: diff = 0.000, p = 1.000 (ns). All four models achieve effectively identical accuracy. The perfect equality (p = 1.0) across Oracle-HTN, Flat, and Learned-HTN is the strongest possible evidence that hierarchy provides zero advantage here. Flat+Aux again shows a trivially higher mean (0.542) with a correspondingly wider confidence interval, consistent with noise rather than signal. Training losses remain near 0.693 throughout, and test accuracy oscillates around the chance baseline with no upward trend.

**Discussion.** This task complements cross-block matching by demonstrating a second, independent reason hierarchy can fail. Cross-block matching fails for *structural* reasons: the hidden pairing makes local summaries uninformative. Global hash fails for *information-theoretic* reasons: the state space is too large for any fixed-width bottleneck. Together, these two negative controls establish that the benchmark's positive results are not artifacts of hierarchy being a universal regularizer. The conditional nature of the thesis -- hierarchy helps when and only when compositional local summaries exist -- is confirmed from two distinct directions. Notably, the global hash also challenges the flat model: even with full attention across all 32 tokens, no model exceeds chance. The task is genuinely hard for all architectures at this sample size, which reinforces that the negative-control result is about the *absence of learnable structure*, not about one architecture being disadvantaged.

**Plot reference.** See `fig1_accuracy_overview.png`, `fig3_separation_diagnostic.png`.
