#!/bin/bash -l
#SBATCH --job-name=vibann_ti_members
#SBATCH --partition=gpu1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=01:00:00
#SBATCH --array=0-24%4
#SBATCH --output=outputs/round2-ti-member-%A_%a.out
#SBATCH --error=outputs/round2-ti-member-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export TF_CPP_MIN_LOG_LEVEL=1

experiments=(
  full_model
  no_physical_edge_bias
  physics27_descriptors
  static_physical_edges
  no_melting_point_edge
)
experiment_index=$((SLURM_ARRAY_TASK_ID / 5))
seed=$((SLURM_ARRAY_TASK_ID % 5 + 1))
experiment="${experiments[${experiment_index}]}"
root="outputs/round2_ti_ood/${experiment}"
member="${root}/model/member_${seed}"
mkdir -p "${root}/model"

echo "Ti-OOD ${experiment}, member ${seed} started: $(date --iso-8601=seconds)"
srun .venv/bin/python -m VIBANN.cli train-member \
  --data data/New_HEA_dataset.csv \
  --config "${root}/resolved_config.json" \
  --seed "${seed}" \
  --output "${member}"
echo "Ti-OOD ${experiment}, member ${seed} finished: $(date --iso-8601=seconds)"
