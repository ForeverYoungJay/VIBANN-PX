#!/bin/bash -l
#SBATCH --job-name=vibann_stable_merge
#SBATCH --partition=gpu1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=00:30:00
#SBATCH --output=outputs/formal-stable-merge-%j.out
#SBATCH --error=outputs/formal-stable-merge-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export TF_CPP_MIN_LOG_LEVEL=1

model="outputs/formal_round4_stabilized_vib/model"
config="outputs/formal_round4_stabilized_vib/resolved_config.json"
echo "Merge/evaluation started: $(date --iso-8601=seconds)"
.venv/bin/python scripts/assemble_ensemble.py \
  --model "${model}" \
  --config "${config}"

srun .venv/bin/python -m VIBANN.cli evaluate-ensemble \
  --data data/New_HEA_dataset.csv \
  --config "${config}" \
  --model "${model}"

echo "Merge/evaluation finished: $(date --iso-8601=seconds)"
