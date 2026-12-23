#!/usr/bin/env bash
# Run robust HCSRSNet at horizons 96/192/336/720, one process per GPU.
#
# Usage:
#   bash scripts/run_robust_hcsrsnet_4gpu.sh ETTh1
#   bash scripts/run_robust_hcsrsnet_4gpu.sh Electricity 0 1 2 3
#
# The dataset argument is the CSV basename, with or without ".csv".
# The optional GPU IDs default to 0 1 2 3.

set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

usage() {
  echo "Usage: $0 DATASET [GPU0 GPU1 GPU2 GPU3]" >&2
  echo "Example: $0 ETTh1 0 1 2 3" >&2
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
  # Do not save full rolling predictions: on wide datasets (e.g. Electricity)
  # these artifacts become very large and can exhaust RAM during report loading.
  # Use a fresh path so an older large artifact is not reloaded into the report.
  SAVE_PATH="${DATASET}/HCSRSNet_robust_h${HORIZON}_seed2026_metrics_only"

  MODEL_HYPER_PARAMS="{\"alpha\":3.5,\"batch_size\":32,\"counterfactual_weight\":0,\"cross_channel_selection\":false,\"d_model\":256,\"dropout\":0.1,\"head_mode\":\"linear\",\"horizon\":${HORIZON},\"horizon_groups\":3,\"lradj\":\"type1\",\"norm\":true,\"num_epochs\":100,\"patch_len\":24,\"patience\":5,\"pos\":false,\"robust_consistency_temperature\":1.0,\"robust_consistency_weight\":0.05,\"robust_corrupted_mass_weight\":0.05,\"robust_corruption_prob\":0.5,\"robust_eval_corruption\":true,\"robust_eval_type\":\"mixed\",\"robust_span_len\":24,\"robust_spike_scale\":4.0,\"robust_train_every\":2,\"robust_train_weight\":0.5,\"robust_val_corruption\":true,\"segment_head_mode\":\"independent\",\"seq_len\":512,\"stride\":24}"

  echo "Starting ${DATASET}, horizon=${HORIZON} on GPU ${GPU}"
  python scripts/run_benchmark.py \
    --config-path rolling_forecast_config.json \
    --data-name-list "${DATA_FILE}" \
    --strategy-args "{\"horizon\":${HORIZON},\"train_ratio_in_tv\":{\"${DATA_FILE}\":0.75,\"__default__\":0.75}}" \
    --model-name srsnet.HCSRSNet \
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
  echo "One or more HCSRSNet runs failed. Check the output above." >&2
else
  echo "All HCSRSNet runs completed for ${DATASET}."
fi

exit "${STATUS}"
