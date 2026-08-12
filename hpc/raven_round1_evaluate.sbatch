#!/bin/bash -l
#SBATCH --job-name=vibann_r1_eval
#SBATCH --partition=gpu1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=00:30:00
#SBATCH --array=0-30%4
#SBATCH --output=outputs/round1-eval-%A_%a.out
#SBATCH --error=outputs/round1-eval-%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export TF_CPP_MIN_LOG_LEVEL=1

experiments=(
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
  mc_dropout
  no_process_context
  numeric_process_only
  raw_process_route_categories
  no_disentanglement_penalty
  gaussian_primary_uq
  global_conformal
  no_physical_edge_bias
  no_tail_aware_primary_loss
  no_alloy_descriptor_supervision
  single_task_ys
  no_family_frequency_weighting
  weighted_sum_refinement
  row_conformal
  fraction_log_epsilon_1e8
  unclamped_physical_bounds
)

experiment="${experiments[${SLURM_ARRAY_TASK_ID}]}"
root="outputs/round1_composition_source/${experiment}"
model="${root}/model"
config="${root}/resolved_config.json"

case "${experiment}" in
  global_conformal|weighted_sum_refinement|row_conformal|unclamped_physical_bounds)
    mkdir -p "${model}"
    for seed in 1 2 3 4 5; do
      link="${model}/member_${seed}"
      if [[ -e "${link}" || -L "${link}" ]]; then
        echo "Refusing to overwrite existing reuse path: ${link}" >&2
        exit 1
      fi
      ln -s "../../full_model/model/member_${seed}" "${link}"
    done
    ;;
esac

echo "Round 1 ${experiment} merge/evaluation started: $(date --iso-8601=seconds)"
.venv/bin/python scripts/assemble_ensemble.py \
  --model "${model}" \
  --config "${config}"
srun .venv/bin/python -m VIBANN.cli evaluate-ensemble \
  --data data/New_HEA_dataset.csv \
  --config "${config}" \
  --model "${model}"
echo "Round 1 ${experiment} merge/evaluation finished: $(date --iso-8601=seconds)"
