#!/bin/bash -l
#SBATCH --job-name=vibann_smoke
#SBATCH --partition=gpu1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=00:30:00
#SBATCH --output=outputs/raven-smoke-%j.out
#SBATCH --error=outputs/raven-smoke-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
mkdir -p outputs

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export TF_CPP_MIN_LOG_LEVEL=1

nvidia-smi
.venv/bin/python -c 'import tensorflow as tf; devices = tf.config.list_physical_devices("GPU"); print("TensorFlow", tf.__version__, "GPUs", devices, flush=True); assert devices, "TensorFlow did not detect an allocated GPU"'

srun .venv/bin/python scripts/run_ablations.py \
  --manifest configs/raven_smoke_manifest.json \
  --only raven_smoke \
  --output outputs/raven_smoke
