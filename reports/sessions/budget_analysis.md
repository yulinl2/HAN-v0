# Experiment Budget Analysis

**Date:** 2026-04-08
**Based on:** Measured medium-scale run (20260408) + projected full-scale

---

## 1. CPU Cost Summary

All CPU-hour figures are **total compute** (sum across all workers). Wall-clock
time depends on parallelism — see Section 4.

| Scale | CPU-hours | Wall-clock (4 cores) | Wall-clock (12 cores) |
|-------|-----------|----------------------|-----------------------|
| **small** (100/50/10) | ~1 | ~6 min | ~3 min |
| **medium** (1000/200/30) | 11.4 | 184 min | ~71 min |
| **full** (5000/1000/50) | 365 | ~94 h | ~39 h |

### Per-model-type breakdown (medium, measured)

| Model | CPU-hours | % of total | Notes |
|-------|-----------|------------|-------|
| flat_transformer | 4.18 | 36.8% | Full self-attention, d=64, L=2 |
| flat_intermediate | 4.41 | 38.8% | + auxiliary heads → extra fwd/bwd cost |
| htn_learned | 2.44 | 21.5% | Gumbel-softmax segmentation overhead |
| htn_oracle | 0.33 | 2.9% | Short local sequences → 12-18x faster |

**Key insight:** flat models consume 76% of total compute. Oracle-HTN is
essentially free (~3%). This means the benchmark cost is dominated by the
baselines, not the architectures being tested.

### Per-task breakdown (medium, measured)

| Task | CPU-hours | Notes |
|------|-----------|-------|
| sparse_certificate | 3.18 | Large vocab (1839 tokens), longest sequences |
| global_hash | 1.72 | |
| tree_parity | 1.70 | |
| tree_formula | 1.63 | |
| crossblock_match | 1.59 | |
| segmented_addition | 1.55 | |

**Bottleneck:** sparse_certificate accounts for 28% of total compute due to
its large vocabulary and long input sequences. This is also the single-job
bottleneck that limits multi-core scaling beyond ~16 CPUs (see Section 4).

---

## 2. Memory Budget

| Scale | Per worker | Max concurrent (16 GB machine) | Max concurrent (64 GB) |
|-------|------------|-------------------------------|------------------------|
| small | 0.3-0.5 GB | 30+ (CPU-limited, not mem) | 100+ |
| medium | 0.5-1.0 GB | 15 | 60 |
| full | 1.0-2.0 GB | 7-8 | 30 |

Memory is dominated by:
- Model parameters (~0.5-5M params × 4 bytes = 2-20 MB)
- Training data in memory (~1000-5000 examples × tokenized)
- PyTorch autograd graph (~2-3x model size during backward)
- DataLoader buffers

**Rule of thumb:** `max_workers = min(cpu_count, (available_GB - 1) / 1.5)`
for full scale. The script auto-detects this.

---

## 3. Disk Budget

| Artifact | Size | Notes |
|----------|------|-------|
| Results JSON (small) | 55 KB | 10-epoch histories, 24 models |
| Results JSON (medium) | 171 KB | 30-epoch histories, 24 models |
| Results JSON (full) | ~290 KB | 50-epoch histories, 24 models |
| Plots (6 figures) | ~2 MB | PNG format |
| Model checkpoints (per model) | 0.5-5 MB | `.pt` files, gitignored |
| Generated data (per task) | 5-50 MB | JSONL, gitignored |

**Total versioned disk per run:** <1 MB (results JSON + plots).
Checkpoints and generated data are gitignored and ephemeral.

---

## 4. Wall-Clock Projections

Based on LPT (Longest Processing Time first) scheduling simulation using
measured medium-scale job durations:

### Medium scale (1000 train / 200 test / 30 epochs)

| CPUs | Wall-clock | Speedup | Efficiency |
|------|-----------|---------|------------|
| 1 | 11.4 h | 1.0x | 100% |
| 4 | 172 min | 4.0x | 99% |
| 8 | 92 min | 7.4x | 93% |
| 12 | 71 min | 9.6x | 80% |
| 16 | 69 min | 9.9x | 62% |
| 24+ | 69 min | 9.9x | ≤41% |

### Full scale (5000 train / 1000 test / 50 epochs)

| CPUs | Wall-clock | Speedup | Efficiency |
|------|-----------|---------|------------|
| 1 | 365 h (15.2 d) | 1.0x | 100% |
| 4 | 94 h | 3.9x | 97% |
| 8 | 50 h | 7.4x | 92% |
| 12 | 39 h | 9.3x | 78% |
| 16 | 38 h | 9.6x | 60% |
| 24+ | 38 h | 9.6x | ≤40% |

**Ceiling at ~16 CPUs:** The longest single job (sparse_certificate /
flat_intermediate) takes ~38h at full scale. No amount of parallelism
can make the benchmark faster than this single job. To break the ceiling:
add more tasks, use intra-job data parallelism, or split bottleneck jobs.

---

## 5. Cloud Cost Estimates

Indicative pricing for CPU-only instances (as of 2026, approximate):

| Provider | Instance | vCPUs | $/hr | Medium cost | Full cost |
|----------|----------|-------|------|-------------|-----------|
| AWS | c7i.xlarge | 4 | ~$0.17 | $0.52 | $16 |
| AWS | c7i.4xlarge | 16 | ~$0.68 | $0.78 | $26 |
| GCP | c3-standard-8 | 8 | ~$0.35 | $0.54 | $17 |
| GCP | c3-standard-16 | 16 | ~$0.70 | $0.81 | $27 |

**Medium scale costs ~$0.50-0.80.** Full scale costs ~$16-27.
Spot/preemptible instances can reduce this by 60-70%.

**GPU alternative:** A single A10G (~$1.00/hr) would likely complete the full
benchmark in ~4-8 hours via per-model GPU acceleration, costing ~$4-8 total.
This requires adding CUDA support to the training pipeline.

---

## 6. Scaling the Science

To increase statistical power without proportional cost increase:

| Approach | Cost impact | Benefit |
|----------|-------------|---------|
| More test examples (5000→10000) | +10% CPU (eval only) | Tighter confidence intervals |
| More epochs (50→100) | +100% CPU | Better convergence, especially for learned-HTN |
| Larger models (d=256, L=6) | +8-16x CPU | Stronger separation signal |
| More tasks/configs | Linear in job count | Better coverage, breaks parallelism ceiling |
| Multiple seeds (3-5 runs) | 3-5x total cost | Error bars, significance testing |

**Recommended publication budget:** 3 seeds × full scale = ~1100 CPU-hours.
On a 16-core machine: ~3 × 38h = 114h (~5 days). Cloud cost: ~$50-80.

---

## 7. What Gets Expensive

The cost breakdown reveals where optimization effort matters:

```
flat models (76% of cost)
  └─ sparse_certificate task (28% of total)
       └─ flat_intermediate on sparse_certificate (10% of total, the bottleneck)

htn_oracle (3% of cost) — essentially free
htn_learned (21% of cost) — moderate, dominated by Gumbel-softmax overhead
```

If budget is constrained:
1. **Run Oracle-HTN first** — near-instant, gives upper bound on HTN performance
2. **Run flat_transformer next** — the primary baseline, cheaper than flat_intermediate
3. **Run sparse_certificate last** — the most expensive task, 2x others
4. **Skip flat_intermediate** on initial runs — it rarely differs from flat_transformer by more than the noise floor
