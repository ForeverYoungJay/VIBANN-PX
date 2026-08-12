#!/bin/bash -l
#SBATCH --job-name=vibann_r1_design_hi
#SBATCH --partition=gpu1
#SBATCH --constraint=gpu
# Raven ties host-memory entitlement to the GPU share. The 20k-proposal
# inverse-design pool exceeded the 125 GB available with one quarter-node, so
# reserve the full four-GPU node even though TensorFlow uses one device.
#SBATCH --gres=gpu:a100:4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=250000
#SBATCH --time=01:00:00
#SBATCH --array=0-1%1
#SBATCH --output=outputs/round1-design-highmem-%A_%a.out
#SBATCH --error=outputs/round1-design-highmem-%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export TF_CPP_MIN_LOG_LEVEL=1

experiments=(full_model weighted_sum_refinement)
experiment="${experiments[${SLURM_ARRAY_TASK_ID}]}"
root="outputs/round1_composition_source/${experiment}"

echo "Round 1 ${experiment} inverse design started: $(date --iso-8601=seconds)"
srun .venv/bin/python -m VIBANN.cli inverse-design \
  --data data/New_HEA_dataset.csv \
  --model "${root}/model" \
  --output "${root}/inverse_design_candidates.csv" \
  --refined-output "${root}/inverse_design_refined.csv"
echo "Round 1 ${experiment} inverse design finished: $(date --iso-8601=seconds)"
