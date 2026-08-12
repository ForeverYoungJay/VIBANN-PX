#!/bin/bash -l
#SBATCH --job-name=vibann_matrix_summary
#SBATCH --partition=gpu1
#SBATCH --constraint=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000
#SBATCH --time=00:20:00
#SBATCH --output=outputs/predictor-matrix-summary-%j.out
#SBATCH --error=outputs/predictor-matrix-summary-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
.venv/bin/python scripts/summarize_predictor_matrix.py --root outputs/predictor_matrix
