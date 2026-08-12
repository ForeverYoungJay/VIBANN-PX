#!/bin/bash -l
#SBATCH --job-name=vibann_matrix_members
#SBATCH --partition=gpu1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=01:00:00
#SBATCH --array=0-64%4
#SBATCH --output=outputs/predictor-matrix-member-%A_%a.out
#SBATCH --error=outputs/predictor-matrix-member-%A_%a.err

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
experiment_index=$((SLURM_ARRAY_TASK_ID / 5))
seed=$((SLURM_ARRAY_TASK_ID % 5 + 1))
experiment="${experiments[${experiment_index}]}"
root="outputs/predictor_matrix/${experiment}"
member="${root}/model/member_${seed}"
mkdir -p "${root}/model"

echo "Predictor matrix ${experiment}, member ${seed} started: $(date --iso-8601=seconds)"
srun .venv/bin/python -m VIBANN.cli train-member \
  --data data/New_HEA_dataset.csv \
  --config "${root}/resolved_config.json" \
  --seed "${seed}" \
  --output "${member}"
echo "Predictor matrix ${experiment}, member ${seed} finished: $(date --iso-8601=seconds)"
