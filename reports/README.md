# `reports/` — Audit Reports and Experiment Results

## Versioned Reports

| File | Date | Contents |
|------|------|----------|
| `audit_v1.md` | 2026-04-06 | Initial audit: 224 tests, 4 bugs found and fixed |
| `audit_v2.md` | 2026-04-06 | Added input validation, 35 edge-case tests (259 total) |
| `audit_v3.md` | 2026-04-07 | Full experiment results, scientific verification, oracle doc alignment |

## Experiment Results

Experiment data (training histories, evaluation metrics, generator statistics) are stored as JSON files alongside the audit reports for reproducibility and future reference.

## Bug History

| # | Severity | Location | Fix |
|---|----------|----------|-----|
| 1 | CRITICAL | Segmented Addition verifier | String comparison → integer comparison (leading zeros) |
| 2 | CRITICAL | Cross-Block Matching interaction | XOR rule was matching-independent → popcount-mod-3 |
| 3 | MODERATE | Sparse Certificate label distribution | Fixed relevant count → randomised per example |
| 4 | MINOR | Sensitivity perturbation | `.split()` newline destruction → `re.sub()` |
