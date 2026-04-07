"""Task-family data generators.

This sub-package contains one generator module per task family, plus a
shared ``base`` module that defines the ``Example`` dataclass and the
``BaseGenerator`` abstract base class.

Design Principles
-----------------
1. **Determinism** — Every generator is seeded; identical seeds produce
   byte-identical datasets.  This is critical for reproducibility across
   machines and for the scientific validation tests that assert exact
   output equality.

2. **Self-verifying examples** — Each ``Example`` carries a
   ``verifier_info`` dict that allows the generator's ``verify()`` method
   to re-derive the target from first principles, independent of the
   generation path.

3. **Oracle structure** — Each ``Example`` also carries an
   ``oracle_structure`` dict that describes how a perfect hierarchical
   model would decompose the problem (segment boundaries, per-segment
   tasks, aggregator inputs).  This is consumed by ``OracleHTNDataset``
   at training time.

4. **Positive vs. negative design** — Positive-case generators
   (tree_parity, segmented_addition, tree_formula, sparse_certificate)
   are engineered so that local summaries are *provably sufficient* for
   the global target.  Negative-control generators (crossblock_match,
   global_hash) are engineered so that no local summary can recover the
   global target without access to the full input or a hidden global
   structure (random matching or sequential hash state).

Available Generators
--------------------
* ``TreeParityGenerator``          — Tree-of-Parities with Distractors
* ``SegmentedAdditionGenerator``   — Binary addition with carry propagation
* ``TreeFormulaGenerator``         — Recursive Boolean circuit evaluation
* ``SparseCertificateGenerator``   — Certificate retrieval with adversarial distractors
* ``CrossBlockMatchGenerator``     — Negative control: globally entangled pairings
* ``GlobalHashGenerator``          — Negative control: globally mixing hash
"""
