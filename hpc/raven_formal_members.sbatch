#!/bin/bash -l
#SBATCH --job-name=vibann_stable_member
#SBATCH --partition=gpu1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=01:00:00
#SBATCH --array=1-5%4
#SBATCH --output=outputs/formal-stable-member-%A_%a.out
#SBATCH --error=outputs/formal-stable-member-%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
mkdir -p outputs/formal_round4_stabilized_vib/model

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export TF_CPP_MIN_LOG_LEVEL=1

seed="${SLURM_ARRAY_TASK_ID}"
member="outputs/formal_round4_stabilized_vib/model/member_${seed}"
echo "Member ${seed} started: $(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,uuid,memory.total --format=csv,noheader
.venv/bin/python -c 'import tensorflow as tf; devices = tf.config.list_physical_devices("GPU"); print("TensorFlow", tf.__version__, "GPUs", devices, flush=True); assert len(devices) == 1, devices'

srun .venv/bin/python -m VIBANN.cli train-member \
  --data data/New_HEA_dataset.csv \
  --config outputs/formal_round4_stabilized_vib/resolved_config.json \
  --seed "${seed}" \
  --output "${member}"

echo "Member ${seed} finished: $(date --iso-8601=seconds)"
