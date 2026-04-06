#!/bin/bash
set -euo pipefail

echo "============================================"
echo "HAN Separation Benchmark - Full Run"
echo "============================================"
echo ""

# Phase 1: Tree Parity (positive case)
echo ">>> Phase 1: Tree-of-Parities with Distractors"
bash scripts/run_tree_parity.sh

# Phase 2: Segmented Addition (positive case)
echo ">>> Phase 2: Segmented Addition"
bash scripts/run_segmented_addition.sh

# Phase 3: Cross-Block Matching (negative control)
echo ">>> Phase 3: Cross-Block Matching (Negative Control)"
bash scripts/run_crossblock_match.sh

# Phase 4: Sparse Certificate Retrieval (positive case)
echo ">>> Phase 4: Sparse Certificate Retrieval"
bash scripts/run_sparse_certificate.sh

# Phase 5: Tree Formula (positive case)
echo ">>> Phase 5: Tree Formula / Circuit Value"
bash scripts/run_tree_formula.sh

# Phase 6: Global Pseudohash (negative control)
echo ">>> Phase 6: Global Pseudohash (Negative Control)"
bash scripts/run_global_hash.sh

echo ""
echo "============================================"
echo "All tasks complete. Results in results/"
echo "============================================"
