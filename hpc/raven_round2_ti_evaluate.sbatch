#!/bin/bash -l
#SBATCH --job-name=vibann_ti_eval
#SBATCH --partition=gpu1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=00:30:00
#SBATCH --array=0-4%4
#SBATCH --output=outputs/round2-ti-eval-%A_%a.out
#SBATCH --error=outputs/round2-ti-eval-%A_%a.err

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
experiment="${experiments[${SLURM_ARRAY_TASK_ID}]}"
root="outputs/round2_ti_ood/${experiment}"
.venv/bin/python scripts/assemble_ensemble.py \
  --model "${root}/model" --config "${root}/resolved_config.json"
srun .venv/bin/python -m VIBANN.cli evaluate-ensemble \
  --data data/New_HEA_dataset.csv \
  --config "${root}/resolved_config.json" \
  --model "${root}/model"
