#!/bin/bash -l
#SBATCH --job-name=vibann_r1_members
#SBATCH --partition=gpu1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=01:00:00
#SBATCH --array=0-130%4
#SBATCH --output=outputs/round1-member-%A_%a.out
#SBATCH --error=outputs/round1-member-%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export TF_CPP_MIN_LOG_LEVEL=1

five_member_experiments=(
  full_model
  fraction_f0_raw
  fraction_f1_mlp
  fraction_f2_linear_pe
  concat_token_fusion
  global_weighted_token_fusion
  no_descriptor_log_transform
  physics27_descriptors
  static_physical_edges
  no_melting_point_edge
  composition_mlp
  deterministic_latent
  stabilized_vib
  single_latent
  softmax_decoder
  no_process_context
  numeric_process_only
  raw_process_route_categories
  no_disentanglement_penalty
  gaussian_primary_uq
  no_physical_edge_bias
  no_tail_aware_primary_loss
  no_alloy_descriptor_supervision
  single_task_ys
  no_family_frequency_weighting
  fraction_log_epsilon_1e8
)

if (( SLURM_ARRAY_TASK_ID < 130 )); then
  experiment_index=$((SLURM_ARRAY_TASK_ID / 5))
  seed=$((SLURM_ARRAY_TASK_ID % 5 + 1))
  experiment="${five_member_experiments[${experiment_index}]}"
else
  experiment="mc_dropout"
  seed=1
fi

root="outputs/round1_composition_source/${experiment}"
member="${root}/model/member_${seed}"
mkdir -p "${root}/model"

echo "Round 1 ${experiment}, member ${seed} started: $(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,uuid,memory.total --format=csv,noheader
.venv/bin/python -c 'import tensorflow as tf; devices = tf.config.list_physical_devices("GPU"); print("TensorFlow", tf.__version__, "GPUs", devices, flush=True); assert len(devices) == 1, devices'

srun .venv/bin/python -m VIBANN.cli train-member \
  --data data/New_HEA_dataset.csv \
  --config "${root}/resolved_config.json" \
  --seed "${seed}" \
  --output "${member}"

echo "Round 1 ${experiment}, member ${seed} finished: $(date --iso-8601=seconds)"
