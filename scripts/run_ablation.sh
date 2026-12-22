#!/usr/bin/env bash
# Data-ablation study: 7 training-set sizes x 3 seeds x 2 models.
# Needs AIRFOIL_DATA_DIR and a trained autoencoder checkpoint (see README).
# Quick check: N_CASES_LIST="20" SEEDS="42" EPOCHS=2 DEVICE=cpu scripts/run_ablation.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export AIRFOIL_DATA_DIR="${AIRFOIL_DATA_DIR:-${ROOT}/data/biased_data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT}/data_efficiency/outputs}"
N_CASES_LIST="${N_CASES_LIST:-50 100 200 300 500 700 748}"
SEEDS="${SEEDS:-42 43 44}"
DEVICE="${DEVICE:-cuda}"
EPOCHS="${EPOCHS:-4500}"
ARM="${ARM:-x0_progress_logmag_bwd2grad_wavy_dir150_early075}"
mkdir -p "${OUTPUT_ROOT}"

for n in ${N_CASES_LIST}; do
  for seed in ${SEEDS}; do
    echo "[ablation] n=${n} seed=${seed}"
    (cd "${ROOT}/model_a" && MODEL_A_OUTPUT_ROOT="${OUTPUT_ROOT}" MODEL_A_NCASES="${n}" \
      MODEL_A_SEED="${seed}" MODEL_A_DDM_EPOCHS="${EPOCHS}" python run_pipeline.py)
    (cd "${ROOT}/model_b" && python run_arm.py "${ARM}" --n_cases "${n}" --seed "${seed}" \
      --device "${DEVICE}" --epochs "${EPOCHS}" --output_root "${OUTPUT_ROOT}")
  done
done
