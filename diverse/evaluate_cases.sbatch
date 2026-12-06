#!/usr/bin/env bash
#SBATCH --job-name=cases-14999
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/ma9911/rob_gy_6323/ROB-6323_RL1_Project/logs/%x-%j.out
#SBATCH --error=/scratch/ma9911/rob_gy_6323/ROB-6323_RL1_Project/logs/%x-%j.err
set -eu -o pipefail
PROJ=/scratch/ma9911/rob_gy_6323/ROB-6323_RL1_Project
export PROJ LAIR_OPENPI="$PROJ/external/openpi" RLFT_ROOT="$PROJ/runs/upstream"
source "$PROJ/overnight/env.sh"
export HF_HUB_OFFLINE=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$PROJ/overnight${PYTHONPATH:+:$PYTHONPATH}"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
cd "$PROJ"
"$RLFT_ROOT/venv/bin/python" "$PROJ/diverse/evaluate_cases.py" "$PROJ/runs/generalization/$SLURM_JOB_ID"
