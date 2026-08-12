#!/bin/bash -l
#SBATCH --job-name=vibann_r1
#SBATCH --partition=gpu1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=06:00:00
#SBATCH --output=outputs/formal-round1-%j.out
#SBATCH --error=outputs/formal-round1-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
mkdir -p outputs/formal_round1

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export TF_CPP_MIN_LOG_LEVEL=1

echo "Started: $(date --iso-8601=seconds)"
sha256sum configs/new_hea_dataset.json
nvidia-smi
.venv/bin/python -c 'import tensorflow as tf; devices = tf.config.list_physical_devices("GPU"); print("TensorFlow", tf.__version__, "GPUs", devices, flush=True); assert devices, "TensorFlow did not detect the allocated GPU"'

srun .venv/bin/python -m VIBANN.cli train \
  --data data/New_HEA_dataset.csv \
  --config configs/new_hea_dataset.json \
  --output outputs/formal_round1/model

echo "Finished: $(date --iso-8601=seconds)"
