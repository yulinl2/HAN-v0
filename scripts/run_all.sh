#!/bin/bash
set -euo pipefail

# Shared accepted correction gate: no default research launch.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUTPUT=$(python "$ROOT/src/research_scope.py" "$@")
cd "$OUTPUT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
echo "Historical reproduction only; no causal hierarchy claim." >&2

echo "============================================"
echo "HAN Separation Benchmark - Full Run"
echo "============================================"

NCPU=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 2)
MODELS_PER_TASK=4
DEFAULT_MAX_PARALLEL=$((NCPU / MODELS_PER_TASK))
if (( DEFAULT_MAX_PARALLEL < 1 )); then
    DEFAULT_MAX_PARALLEL=1
fi
MAX_PARALLEL=${MAX_PARALLEL:-$DEFAULT_MAX_PARALLEL}

echo "Available CPUs: ${NCPU}, parallel tasks: ${MAX_PARALLEL}"
echo ""

# All task scripts — fully independent of each other
TASK_SCRIPTS=(
    scripts/run_tree_parity.sh
    scripts/run_segmented_addition.sh
    scripts/run_crossblock_match.sh
    scripts/run_sparse_certificate.sh
    scripts/run_tree_formula.sh
    scripts/run_global_hash.sh
)

PIDS=()
LOGS=()
RUNNING=0
FAIL=0

mkdir -p logs

for script in "${TASK_SCRIPTS[@]}"; do
    task=$(basename "$script" .sh | sed 's/^run_//')
    logfile="logs/${task}.log"

    # Throttle: wait for a slot if at max parallelism
    while (( RUNNING >= MAX_PARALLEL )); do
        # Wait for any child to finish
        for i in "${!PIDS[@]}"; do
            if ! kill -0 "${PIDS[$i]}" 2>/dev/null; then
                if ! wait "${PIDS[$i]}"; then
                    echo "FAILED: see ${LOGS[$i]}"
                    FAIL=1
                fi
                unset 'PIDS[$i]'
                unset 'LOGS[$i]'
                RUNNING=$((RUNNING - 1))
            fi
        done
        # Re-index arrays after unset
        PIDS=("${PIDS[@]+"${PIDS[@]}"}")
        LOGS=("${LOGS[@]+"${LOGS[@]}"}")
        sleep 0.5
    done

    echo ">>> Launching: ${task} (log: ${logfile})"
    bash "$ROOT/$script" --historical-reproduction "$OUTPUT" > "$logfile" 2>&1 &
    PIDS+=($!)
    LOGS+=("$logfile")
    RUNNING=$((RUNNING + 1))
done

# Wait for all remaining jobs
for i in "${!PIDS[@]}"; do
    if ! wait "${PIDS[$i]}"; then
        echo "FAILED: see ${LOGS[$i]}"
        FAIL=1
    fi
done

echo ""
echo "============================================"
if (( FAIL )); then
    echo "Some tasks FAILED — check logs/ for details."
    exit 1
else
    echo "All tasks complete. Results in results/"
fi
echo "============================================"
