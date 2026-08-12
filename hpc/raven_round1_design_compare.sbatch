#!/bin/bash -l
#SBATCH --job-name=vibann_r1_design
#SBATCH --partition=gpu1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=01:00:00
#SBATCH --output=outputs/round1-design-%j.out
#SBATCH --error=outputs/round1-design-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export TF_CPP_MIN_LOG_LEVEL=1

for experiment in full_model weighted_sum_refinement; do
  root="outputs/round1_composition_source/${experiment}"
  echo "Round 1 ${experiment} inverse design started: $(date --iso-8601=seconds)"
  srun .venv/bin/python -m VIBANN.cli inverse-design \
    --data data/New_HEA_dataset.csv \
    --model "${root}/model" \
    --output "${root}/inverse_design_candidates.csv" \
    --refined-output "${root}/inverse_design_refined.csv"
  echo "Round 1 ${experiment} inverse design finished: $(date --iso-8601=seconds)"
done
