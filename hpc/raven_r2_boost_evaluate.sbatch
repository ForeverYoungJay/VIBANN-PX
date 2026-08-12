#!/bin/bash -l
#SBATCH --job-name=vibann_boost_eval
#SBATCH --partition=gpu1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=00:30:00
#SBATCH --array=0-3%4
#SBATCH --output=outputs/r2-boost-eval-%A_%a.out
#SBATCH --error=outputs/r2-boost-eval-%A_%a.err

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
experiment="${experiments[${SLURM_ARRAY_TASK_ID}]}"
root="outputs/r2_r2_boost/${experiment}"
.venv/bin/python scripts/assemble_ensemble.py \
  --model "${root}/model" --config "${root}/resolved_config.json"
srun .venv/bin/python -m VIBANN.cli evaluate-ensemble \
  --data data/New_HEA_dataset.csv \
  --config "${root}/resolved_config.json" \
  --model "${root}/model"
