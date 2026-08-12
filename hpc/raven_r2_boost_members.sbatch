#!/bin/bash -l
#SBATCH --job-name=vibann_boost_members
#SBATCH --partition=gpu1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=01:00:00
#SBATCH --array=0-19%4
#SBATCH --output=outputs/r2-boost-member-%A_%a.out
#SBATCH --error=outputs/r2-boost-member-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export TF_CPP_MIN_LOG_LEVEL=1

experiments=(
  direct_mean_mse
  direct_mean_tail_aware
  phase_oracle_quantile_gate
  phase_oracle_direct_mean
)
experiment_index=$((SLURM_ARRAY_TASK_ID / 5))
seed=$((SLURM_ARRAY_TASK_ID % 5 + 1))
experiment="${experiments[${experiment_index}]}"
root="outputs/r2_r2_boost/${experiment}"
member="${root}/model/member_${seed}"
mkdir -p "${root}/model"

echo "R2 boost ${experiment}, member ${seed} started: $(date --iso-8601=seconds)"
srun .venv/bin/python -m VIBANN.cli train-member \
  --data data/New_HEA_dataset.csv \
  --config "${root}/resolved_config.json" \
  --seed "${seed}" \
  --output "${member}"
echo "R2 boost ${experiment}, member ${seed} finished: $(date --iso-8601=seconds)"
