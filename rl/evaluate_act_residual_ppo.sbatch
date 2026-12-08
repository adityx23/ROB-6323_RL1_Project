#!/usr/bin/env bash
#SBATCH --job-name=act120k-residual-eval
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ma9911/rob_gy_6323/ROB-6323_RL1_Project/logs/%x-%j.out
#SBATCH --error=/scratch/ma9911/rob_gy_6323/ROB-6323_RL1_Project/logs/%x-%j.err

set -euo pipefail
PROJ=/scratch/ma9911/rob_gy_6323/ROB-6323_RL1_Project
RLFT_ROOT="$PROJ/runs/upstream"
BASE="$RLFT_ROOT/runs/act_diverse_120k"
RESIDUAL="${1:?Pass residual_final.pt path}"
OUT="$PROJ/runs/rl/act120k_residual_eval/${SLURM_JOB_ID:-local}"
export PROJ RLFT_ROOT \
  PYTHONPATH="$PROJ/rl:$PROJ/diverse:$PROJ/overnight:$PROJ/external/ocbench${PYTHONPATH:+:$PYTHONPATH}" \
  HF_HOME="$RLFT_ROOT/cache/huggingface" HF_HUB_OFFLINE=1 \
  TMPDIR="$RLFT_ROOT/tmp" WARP_CACHE_PATH="$RLFT_ROOT/cache/warp" \
  CUDA_CACHE_PATH="$RLFT_ROOT/cache/cuda" PYTHONUNBUFFERED=1 WANDB_MODE=disabled \
  MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
mkdir -p "$PROJ/logs" "$(dirname "$OUT")"
cd "$PROJ"
"$RLFT_ROOT/venv/bin/python" "$PROJ/rl/evaluate_act_residual_ppo.py" \
  --checkpoint "$BASE" --residual "$RESIDUAL" --out "$OUT" --episodes 100
