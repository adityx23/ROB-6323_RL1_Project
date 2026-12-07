#!/bin/bash
#SBATCH --job-name=dsrl
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/ocb-logs/dsrl-%j.log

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

BASE=${1:-fm_main/best.pt}
RUN=${2:-dsrl_20k_seed42}
STEPS=${3:-5000}
SEED=${4:-42}
UTD=${5:-1}

echo "Job: $SLURM_JOB_ID"
echo "Base: $BASE"
echo "Run: $RUN"
echo "Started: $(date)"

nvidia-smi -L

python -u rl/train_dsrl.py \
    --base "$BASE" \
    --run "$RUN" \
    --steps "$STEPS" \
    --seed "$SEED" \
    --utd "$UTD" \
    --save-every 200 \
    --eval-every 1000 \
    --eval-reps 2

echo "Finished: $(date)"
