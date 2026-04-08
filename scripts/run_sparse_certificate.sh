#!/bin/bash
set -euo pipefail

TASK="sparse_certificate"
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
python -m src.generators.sparse_certificate \
    --output "${DATA_DIR}/" \
    --n-train 5000 \
    --n-test 1000 \
    --seed ${SEED}

# Train all models in parallel
PIDS=()
for MODEL in flat_transformer htn_oracle htn_learned; do
    (
        echo "=== Training ${MODEL} on ${TASK} ==="
        python -m src.training.train \
            --model ${MODEL} \
            --train-data "${DATA_DIR}/iid_train.jsonl" \
            --test-data "${DATA_DIR}/iid_test.jsonl" \
            --output-dir "${RESULTS_DIR}/${MODEL}" \
            --epochs 50 \
            --batch-size 32 \
            --lr 0.001

        echo "=== Evaluating ${MODEL} ==="
        python -m src.training.evaluate \
            --model ${MODEL} \
            --checkpoint "${RESULTS_DIR}/${MODEL}/best_model.pt" \
            --data-dir "${DATA_DIR}" \
            --output-dir "${RESULTS_DIR}/${MODEL}" \
            --config "${RESULTS_DIR}/${MODEL}/config.json"
    ) &
    PIDS+=($!)
done

FAIL=0
for pid in "${PIDS[@]}"; do
    wait "$pid" || FAIL=1
done
(( FAIL )) && { echo "ERROR: some models failed for ${TASK}"; exit 1; }

echo "=== Plotting results ==="
python -m src.plots.plot_length --results-dir "${RESULTS_DIR}" --title "Sparse Certificate: Accuracy vs Num Docs"
python -m src.plots.plot_noise --results-dir "${RESULTS_DIR}" --title "Sparse Certificate: Accuracy vs Fake Cert Ratio"

echo "=== Done ==="
