#!/usr/bin/env bash
# SRSNet baseline: clean training, corrupted validation and test inputs.
# Match the data split and mixed corruption in run_robust_hcsrsnet_4gpu.sh.
# Run horizons 96/192/336/720, one process per GPU.
#
# Usage:
#   bash scripts/run_robust_srsnet_4gpu.sh ETTh1
#   bash scripts/run_robust_srsnet_4gpu.sh Solar 0 1 2 3
#   BATCH_SIZE=8 bash scripts/run_robust_srsnet_4gpu.sh Traffic
#
# DATASET is the CSV basename, with or without ".csv".
# GPU IDs default to 0 1 2 3. BATCH_SIZE defaults to 32.

set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

usage() {
  echo "Usage: $0 DATASET [GPU0 GPU1 GPU2 GPU3]" >&2
  echo "Example: BATCH_SIZE=8 bash $0 Traffic 0 1 2 3" >&2
}

if [[ $# -ne 1 && $# -ne 5 ]]; then
  usage
  exit 2
fi

DATASET="${1%.csv}"
if [[ ! "${DATASET}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "Invalid dataset name: ${1}" >&2
  exit 2
fi

DATA_FILE="${DATASET}.csv"
if [[ ! -f "${ROOT_DIR}/dataset/forecasting/${DATA_FILE}" ]]; then
  echo "Dataset file not found: ${ROOT_DIR}/dataset/forecasting/${DATA_FILE}" >&2
  exit 1
fi

BATCH_SIZE="${BATCH_SIZE:-32}"
if [[ ! "${BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]]; then
  echo "BATCH_SIZE must be a positive integer; got: ${BATCH_SIZE}" >&2
  exit 2
fi

if [[ $# -eq 5 ]]; then
  GPUS=("${@:2:4}")
else
  GPUS=(0 1 2 3)
fi

for GPU in "${GPUS[@]}"; do
  if [[ ! "${GPU}" =~ ^[0-9]+$ ]]; then
    echo "GPU IDs must be non-negative integers; got: ${GPU}" >&2
    exit 2
  fi
done

cd "${ROOT_DIR}"

HORIZONS=(96 192 336 720)
PIDS=()

for INDEX in "${!HORIZONS[@]}"; do
  HORIZON="${HORIZONS[${INDEX}]}"
  GPU="${GPUS[${INDEX}]}"
  SAVE_PATH="${DATASET}/SRSNet_robust_eval_h${HORIZON}_seed2026_bs${BATCH_SIZE}_metrics_only"

  # No robust training losses: SRSNet trains on clean inputs only.
  MODEL_HYPER_PARAMS="{\"alpha\":3.5,\"batch_size\":${BATCH_SIZE},\"d_model\":256,\"dropout\":0.1,\"head_mode\":\"linear\",\"horizon\":${HORIZON},\"lradj\":\"type1\",\"norm\":true,\"num_epochs\":100,\"patch_len\":24,\"patience\":5,\"pos\":false,\"robust_eval_corruption\":true,\"robust_eval_type\":\"mixed\",\"robust_span_len\":24,\"robust_spike_scale\":4.0,\"robust_val_corruption\":true,\"seq_len\":512,\"stride\":24}"

  echo "Starting SRSNet baseline: ${DATASET}, horizon=${HORIZON}, batch_size=${BATCH_SIZE} on GPU ${GPU}"
  python scripts/run_benchmark.py \
    --config-path rolling_forecast_config.json \
    --data-name-list "${DATA_FILE}" \
    --strategy-args "{\"horizon\":${HORIZON},\"train_ratio_in_tv\":{\"${DATA_FILE}\":0.75,\"__default__\":0.75}}" \
    --model-name srsnet.SRSNet \
    --model-hyper-params "${MODEL_HYPER_PARAMS}" \
    --seed 2026 \
    --save-true-pred false \
    --num-workers 1 \
    --eval-backend sequential \
    --gpus "${GPU}" \
    --save-path "${SAVE_PATH}" &

  PIDS+=("$!")
done

STATUS=0
for PID in "${PIDS[@]}"; do
  if ! wait "${PID}"; then
    STATUS=1
  fi
done

if [[ ${STATUS} -ne 0 ]]; then
  echo "One or more SRSNet processes failed. Check the output above." >&2
else
  # The benchmark can record exceptions as NaN and still exit successfully.
  echo "All SRSNet processes exited for ${DATASET}. Check reports for non-empty, finite metrics; exit status alone does not guarantee valid results."
fi

exit "${STATUS}"
