#!/bin/bash -l
#SBATCH --job-name=vibann_process_ti_eval
#SBATCH --partition=gpu1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=00:30:00
#SBATCH --output=outputs/process-ti-eval-%j.out
#SBATCH --error=outputs/process-ti-eval-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export TF_CPP_MIN_LOG_LEVEL=1

experiments=(
  full_model
  no_process_context
  numeric_process_only
  raw_process_route_categories
)

for experiment in "${experiments[@]}"; do
  root="outputs/priority_ablation_process_ti/${experiment}"
  model="${root}/model"
  config="${root}/resolved_config.json"
  echo "Ti holdout ${experiment} merge/evaluation started: $(date --iso-8601=seconds)"
  .venv/bin/python scripts/assemble_ensemble.py \
    --model "${model}" \
    --config "${config}"
  srun .venv/bin/python -m VIBANN.cli evaluate-ensemble \
    --data data/New_HEA_dataset.csv \
    --config "${config}" \
    --model "${model}"
  echo "Ti holdout ${experiment} merge/evaluation finished: $(date --iso-8601=seconds)"
done
