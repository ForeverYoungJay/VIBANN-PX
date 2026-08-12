#!/bin/bash -l
#SBATCH --job-name=vibann_tree_baseline
#SBATCH --partition=general
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000
#SBATCH --time=00:30:00
#SBATCH --array=0-1%2
#SBATCH --output=outputs/tree-baseline-%A_%a.out
#SBATCH --error=outputs/tree-baseline-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

if (( SLURM_ARRAY_TASK_ID == 0 )); then
  name=extratrees
  phase=()
else
  name=extratrees_phase_oracle
  phase=(--include-phase)
fi
srun .venv/bin/python scripts/run_tree_baseline.py \
  --data data/New_HEA_dataset.csv \
  --config configs/new_hea_dataset.json \
  --output "outputs/r2_tree_baselines/${name}" \
  "${phase[@]}"
