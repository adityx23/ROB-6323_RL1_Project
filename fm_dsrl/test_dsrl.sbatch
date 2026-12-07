#!/bin/bash
#SBATCH --job-name=dsrl-test
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/home/%u/ocb-logs/dsrl-test-%j.log

set -euo pipefail

export WORK=/scratch/$USER/ocb-fm
export PROJ="${SLURM_SUBMIT_DIR:-$PWD}"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WARP_CACHE_PATH="$WORK/cache/warp"
export XDG_CACHE_HOME="$WORK/cache"
export TMPDIR="$WORK/tmp"
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

source "$WORK/venv/bin/activate"
cd "$PROJ"

echo "Started: $(date)"
nvidia-smi -L

python -u rl/dsrl_env.py

echo "Finished: $(date)"
