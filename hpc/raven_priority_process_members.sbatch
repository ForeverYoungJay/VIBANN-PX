#!/bin/bash -l
#SBATCH --job-name=vibann_process_ablation
#SBATCH --partition=gpu1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=01:00:00
#SBATCH --array=0-14%4
#SBATCH --output=outputs/process-ablation-%A_%a.out
#SBATCH --error=outputs/process-ablation-%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export TF_CPP_MIN_LOG_LEVEL=1

experiments=(
  no_process_context
  numeric_process_only
  raw_process_route_categories
)
experiment_index=$((SLURM_ARRAY_TASK_ID / 5))
seed=$((SLURM_ARRAY_TASK_ID % 5 + 1))
experiment="${experiments[${experiment_index}]}"
root="outputs/priority_ablation_process/${experiment}"
member="${root}/model/member_${seed}"

mkdir -p "${root}/model"
echo "Experiment ${experiment}, member ${seed} started: $(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,uuid,memory.total --format=csv,noheader
.venv/bin/python -c 'import tensorflow as tf; devices = tf.config.list_physical_devices("GPU"); print("TensorFlow", tf.__version__, "GPUs", devices, flush=True); assert len(devices) == 1, devices'

srun .venv/bin/python -m VIBANN.cli train-member \
  --data data/New_HEA_dataset.csv \
  --config "${root}/resolved_config.json" \
  --seed "${seed}" \
  --output "${member}"

echo "Experiment ${experiment}, member ${seed} finished: $(date --iso-8601=seconds)"
