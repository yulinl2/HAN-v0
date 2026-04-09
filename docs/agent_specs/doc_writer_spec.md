# HAN-Style Doc Writer Agent Spec

**Purpose:** A reusable specification for writing comprehensive scientific reports
over large codebases and experimental results, using hierarchical summarization
rather than flat context stuffing.

**Date:** 2026-04-09
**Lesson learned from:** The HAN Separation Benchmark report, where a flat
approach (read everything, write everything) repeatedly timed out.

---

## The Problem

Writing a comprehensive scientific report requires:
- Reading dozens of source files (models, generators, configs)
- Ingesting large JSON results (100KB+)
- Cross-referencing plots, statistical tests, theoretical docs
- Producing 2000+ lines of structured prose

A single agent trying to hold all of this in context is a **flat model on a
long-context task** — exactly the failure mode HAN predicts.

---

## The HAN Solution: Hierarchical Doc Writing

### Phase 1: Local Summarization (parallel agents)

Spawn independent "local agent" workers, each responsible for one section.
Each agent reads ONLY what it needs and produces a **self-contained summary
file** (the "local summary") in a shared staging directory.

```
reports/staging/
  01_metadata.md          <- Agent: read git log, JSON metadata
  02_thesis.md            <- Agent: read docs/bench-proxy-synth/00_*.md
  03_models.md            <- Agent: read src/models/*.py docstrings
  04_task_tree_parity.md  <- Agent: read src/generators/tree_parity.py + JSON[tree_parity]
  04_task_seg_addition.md <- Agent: read src/generators/segmented_addition.py + JSON[segmented_addition]
  04_task_tree_formula.md <- Agent: read src/generators/tree_formula.py + JSON[tree_formula]
  04_task_sparse_cert.md  <- Agent: read src/generators/sparse_certificate.py + JSON[sparse_certificate]
  04_task_crossblock.md   <- Agent: read src/generators/crossblock_match.py + JSON[crossblock_match]
  04_task_global_hash.md  <- Agent: read src/generators/global_hash.py + JSON[global_hash]
  05_significance.md      <- Agent: read significance_report.txt
  06_budget.md            <- Agent: read cost_vector from JSON
  07_plots.md             <- Agent: list reports/plots/, describe each
  08_oracle_analysis.md   <- Agent: read oracle results, explain sub-100% cases
  09_implications.md      <- Agent: read thesis + results, write implications
  10_limitations.md       <- Agent: read benchmark program doc, compare vs done
```

Each agent gets a **focused prompt**:
- What section to write
- Which files to read (exact paths)
- What format to produce (markdown with specific headers)
- Word budget (200-500 words per section)
- Key data points to extract and include

### Phase 2: Global Aggregation (single agent)

One aggregator agent:
1. Reads all staging files (small, pre-summarized)
2. Writes the table of contents and cross-references
3. Assembles the final report with consistent voice and transitions
4. Adds the appendix (full results table) from the JSON directly
5. Writes `reports/BENCHMARK_REPORT.md`

The aggregator does NOT re-read source files. It only works with summaries.

---

## Agent Prompts

### Local Agent Template

```
You are writing section "{section_name}" of a scientific benchmark report.

Read these files:
{file_list}

Extract these specific data points:
{data_points}

Write a markdown section (200-500 words) with these headers:
{required_headers}

Style: Friendly but rigorous scientific writing. No emojis.
Include exact numbers with uncertainty (mean +/- CI).
Reference plots as relative paths: reports/plots/figN_name.png

Write the output to: reports/staging/{filename}.md
```

### Aggregator Prompt

```
You are assembling a comprehensive scientific benchmark report from
pre-written section summaries.

Read all files in reports/staging/ (in alphabetical order).

Your job:
1. Write a title page and abstract (synthesize from all sections)
2. Add section numbers and a table of contents
3. Write 1-2 sentence transitions between sections
4. Ensure consistent terminology and voice throughout
5. Add cross-references (e.g., "see Section 4.1" or "as shown in Fig. 3")
6. Append a full results table from the JSON data
7. Write the final report to reports/BENCHMARK_REPORT.md

Do NOT re-read source files. Work only from the staging summaries.
Keep the total report under 3000 lines.
```

---

## Parallelism Map

```
Phase 1 (parallel):
  [metadata] [thesis] [models] [task x 6] [significance] [budget] [plots] [oracle] [implications] [limitations]
      |          |        |        |            |              |       |        |          |              |
      v          v        v        v            v              v       v        v          v              v
  staging/   staging/  staging/  staging/    staging/       staging/ staging/ staging/  staging/       staging/

Phase 2 (sequential):
  staging/* -----> aggregator -----> BENCHMARK_REPORT.md
```

**Total agents:** 14 local + 1 aggregator = 15
**Max parallel:** 14 (all local agents are independent)
**Context per agent:** ~2-5KB input (vs ~50KB+ for flat approach)

---

## Key Design Principles

1. **Each local agent reads only what it needs.** No agent reads the full
   JSON or all source files. This is the "sufficient local summary" principle.

2. **Summaries are the interface.** The staging files ARE the summary vectors.
   The aggregator only sees summaries, never raw data.

3. **Parallelism is natural.** Task sections are independent. Model descriptions
   are independent. This mirrors the block-independence in tree_parity.

4. **The aggregator is lightweight.** Its job is routing and composition,
   not computation. Just like the GlobalAggregator in Oracle-HTN.

5. **Failure is local.** If one task section agent fails, re-run just that
   agent. The others are unaffected.

---

## When to Use This Pattern

Use hierarchical doc writing when:
- Total source material exceeds ~20KB
- The report has 5+ independent sections
- Multiple data sources must be cross-referenced
- A single-pass attempt has timed out or produced shallow results

Use flat doc writing when:
- The report is short (< 500 words)
- There's only one data source
- The whole context fits comfortably in one agent

---

## Reuse Checklist

To adapt this spec for a different project:

1. [ ] Define the section list (what goes in staging/)
2. [ ] Map each section to its source files
3. [ ] Write the per-section data extraction prompts
4. [ ] Set word budgets per section
5. [ ] Define the aggregator's assembly rules
6. [ ] Run Phase 1 (parallel), then Phase 2 (sequential)
