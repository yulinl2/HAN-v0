#!/bin/bash
set -euo pipefail

# Shared accepted correction gate: no default research launch.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUTPUT=$(python "$ROOT/src/research_scope.py" "$@")
cd "$OUTPUT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
echo "Historical reproduction only; no causal hierarchy claim." >&2

TASK="tree_parity"
DATA_DIR="data/${TASK}"
RESULTS_DIR="results/${TASK}"
SEED=42

# Limit intra-op threads per process to avoid CPU oversubscription when
# running multiple trainings concurrently.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TRAIN_MULTI_PROCESS=1

echo "=== Generating ${TASK} data ==="
python -m src.generators.tree_parity \
    --output "${DATA_DIR}/" \
    --n-train 5000 \
    --n-test 1000 \
    --seed ${SEED}

# Train all models in parallel (independent runs)
PIDS=()
for MODEL in flat_transformer flat_intermediate htn_oracle htn_learned; do
    (
        echo "=== Training ${MODEL} on ${TASK} ==="
        python -m src.training.train --historical-reproduction "$OUTPUT" \
            --model ${MODEL} \
            --train-data "${DATA_DIR}/iid_train.jsonl" \
            --test-data "${DATA_DIR}/iid_test.jsonl" \
            --output-dir "${RESULTS_DIR}/${MODEL}" \
            --epochs 50 \
            --batch-size 64 \
            --lr 0.001

        echo "=== Evaluating ${MODEL} ==="
        python -m src.training.evaluate --historical-reproduction "$OUTPUT" \
            --model ${MODEL} \
            --checkpoint "${RESULTS_DIR}/${MODEL}/best_model.pt" \
            --data-dir "${DATA_DIR}" \
            --output-dir "${RESULTS_DIR}/${MODEL}" \
            --config "${RESULTS_DIR}/${MODEL}/config.json"
    ) &
    PIDS+=($!)
done

# Wait for all models
FAIL=0
for pid in "${PIDS[@]}"; do
    wait "$pid" || FAIL=1
done
(( FAIL )) && { echo "ERROR: some models failed for ${TASK}"; exit 1; }

echo "=== Plotting results ==="
python -m src.plots.plot_length --historical-reproduction "$OUTPUT" --results-dir "${RESULTS_DIR}" --title "Tree Parity: Accuracy vs Length"
python -m src.plots.plot_noise --historical-reproduction "$OUTPUT" --results-dir "${RESULTS_DIR}" --title "Tree Parity: Accuracy vs Noise"

echo "=== Done ==="
