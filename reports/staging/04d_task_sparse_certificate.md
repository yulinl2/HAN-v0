### Sparse Certificate -- Multi-Document Verification (Positive Case 4)

**Motivation.**
Sparse Certificate is the positive-case task closest to real-world long-context
reasoning. The input consists of multiple documents (segments), only a few of
which contain locally verifiable certificates. The global answer is an
aggregation over document-level certificate signals. The task tests whether
hierarchical models can (1) independently verify each document's certificate
using only local information, (2) aggregate document-level signals via a simple
counting rule, and (3) ignore adversarial distractor documents that contain no
certificate, a subtly invalid certificate (near-miss), or mimic the format of
valid certificates (format-clone).

**Compositional structure.**
Given D documents d\_1, ..., d\_D:

    For each document d_i:
        has_cert_i, valid_i = verify_certificate(d_i, rule)
    target = aggregate(valid_1, ..., valid_D, rule='exists_k', k=2)

Summary type: certificate validity per document (1 bit).

**Configuration:** `num_docs=8, num_relevant_docs=3, certificate_type=checksum,
aggregator_rule=exists_k, k=2`. Training set: 1000 examples, test set: 200.
Average input length: 489 tokens. Label balance: 502/498 (train), 95/105
(test) -- well-balanced.

| Model | Accuracy (mean +/- 95% CI) | Params | Active-State Tokens |
|---|---|---|---|
| Oracle HTN | **1.000 +/- 0.000** | 269,092 | 64 |
| Flat Transformer | 0.752 +/- 0.040 | 235,010 | 488 |
| Flat+Aux | 0.740 +/- 0.057 | 269,316 | 488 |
| Learned HTN | 0.720 +/- 0.065 | 329,772 | 488 |

**Key audit.** Labels are balanced. All three oracle seeds converge to 1.000.
Flat model seeds show moderate variance (0.715--0.785 for Flat Transformer),
consistent with the difficulty of the task at this sequence length. The
train-test accuracy gap in the flat model (86.2% train vs 67.5% test at
convergence) suggests overfitting to surface patterns rather than learning the
certificate verification rule.

**Discussion.**
The oracle achieves perfect accuracy because each document is self-contained for
certificate verification. The local agent checks: does this document have a
valid checksum? The aggregator then counts valid certificates and applies the
exists\_k rule (are there at least 2?). This decomposition is clean and
complete -- the local decision is a single bit, and the aggregation is a simple
threshold count.

The flat models plateau around 72--75%, despite having access to the same
information. With 8 documents totalling ~489 tokens, the flat model must attend
over the full sequence to find certificates scattered across documents. Some
documents are adversarial distractors -- format-clones that look like valid
certificates but fail checksum verification, and near-misses with off-by-one
errors. Distinguishing these requires precise local computation that is hard to
learn through global attention alone, especially with 1000 training examples.

Oracle vs Flat pairwise: diff = +0.248, p = 0.0003 (***).

This is the benchmark's closest analogue to real-world tasks like
multi-document fact verification, evidence aggregation, and citation checking,
where each source must be independently assessed before conclusions are drawn.

**Plot reference:** See `fig1_accuracy_overview.png`, `fig2_training_curves.png`.
