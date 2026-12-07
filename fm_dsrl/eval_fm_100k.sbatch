#!/bin/bash
#SBATCH --job-name=fm-eval100k
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/ocb-logs/eval100k-%j.log

set -euo pipefail

export WORK=/scratch/$USER/ocb-fm
export PROJ="${SLURM_SUBMIT_DIR:-$PWD}"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WARP_CACHE_PATH="$WORK/cache/warp"
export XDG_CACHE_HOME="$WORK/cache"
export HF_HOME="$WORK/cache/huggingface"
export TMPDIR="$WORK/tmp"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

source "$WORK/venv/bin/activate"
cd "$PROJ"

echo "Job: $SLURM_JOB_ID"
echo "Started: $(date)"

nvidia-smi -L

python -u rl/eval_fm_100k.py

echo "Finished: $(date)"
