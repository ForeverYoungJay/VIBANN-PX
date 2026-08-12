#!/bin/bash -l
#SBATCH --job-name=vibann_matrix_eval
#SBATCH --partition=gpu1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=00:45:00
#SBATCH --array=0-12%4
#SBATCH --output=outputs/predictor-matrix-eval-%A_%a.out
#SBATCH --error=outputs/predictor-matrix-eval-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export TF_CPP_MIN_LOG_LEVEL=1

experiments=(
  strict_a_mlp_mse strict_b_transformer_mse strict_c_parallel_cqr
  strict_d1_decoder strict_d2_vib strict_d3_multitask strict_full_gate
  group_a_mlp_mse group_b_transformer_mse group_full_gate
  bajpai_a_mlp_mse bajpai_b_transformer_mse bajpai_full_gate
)
experiment="${experiments[${SLURM_ARRAY_TASK_ID}]}"
root="outputs/predictor_matrix/${experiment}"
.venv/bin/python scripts/assemble_ensemble.py \
  --model "${root}/model" --config "${root}/resolved_config.json"
srun .venv/bin/python scripts/evaluate_point_ensemble.py \
  --data data/New_HEA_dataset.csv \
  --config "${root}/resolved_config.json" \
  --model "${root}/model"

mode="$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"]["primary_uncertainty_mode"])' "${root}/resolved_config.json")"
if [[ "${mode}" != "point_mse" ]]; then
  srun .venv/bin/python -m VIBANN.cli evaluate-ensemble \
    --data data/New_HEA_dataset.csv \
    --config "${root}/resolved_config.json" \
    --model "${root}/model"
fi
