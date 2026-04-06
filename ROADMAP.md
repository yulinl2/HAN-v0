# HAN Separation Benchmark Roadmap

## Working title
**HAN Separation Benchmark: When Hierarchical Architectures Help — and When They Should Not**

## Central Hypothesis

Hierarchical architectures are not universally better than flat models.
They should outperform flat models specifically on tasks where the target
computation admits a **sufficient, verifiable, compositional summary**.

## Benchmark Structure

### Positive Cases (hierarchy should help)

1. **Tree-of-Parities with Distractors** — exact local parity summaries
2. **Segmented Addition / Carry Propagation** — compact serial state
3. **Tree Formula / Circuit Value** — recursive compositional evaluation
4. **Sparse Certificate Retrieval** — locally verifiable certificates

### Negative Controls (hierarchy should not help)

5a. **Cross-Block Random Matching** — global pairing, no local summary suffices
5b. **Global Pseudohash** — globally mixed computation, no local decomposition

## Implementation Phases

| Phase | Task | Status |
|-------|------|--------|
| 1 | Tree-of-Parities | Generator, models, metrics, plotting |
| 2 | Segmented Addition | Generator, models, metrics, plotting |
| 3 | Cross-Block Matching | Generator, models, metrics, plotting |
| 4 | Sparse Certificate | Generator, models, metrics, plotting |
| 5 | Tree Formula | Generator, models, metrics, plotting |
| 6 | Global Pseudohash | Generator, models, metrics, plotting |

## Minimal Success Criteria

1. **Positive separation exists** — hierarchy outperforms flat on summary-compatible tasks
2. **The advantage is structured** — advantage weakens on negative controls
3. **Gain is strongest under extrapolation** — not merely IID fit
