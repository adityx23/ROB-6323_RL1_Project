#!/usr/bin/env bash
# Train a PPO target-space residual over frozen ACT-120k.
#SBATCH --signal=USR1@180
#SBATCH --job-name=act120k-residual-ppo
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ma9911/rob_gy_6323/ROB-6323_RL1_Project/logs/%x-%j.out
#SBATCH --error=/scratch/ma9911/rob_gy_6323/ROB-6323_RL1_Project/logs/%x-%j.err

set -euo pipefail
PROJ=/scratch/ma9911/rob_gy_6323/ROB-6323_RL1_Project
RLFT_ROOT="$PROJ/runs/upstream"
CHECKPOINT="$RLFT_ROOT/runs/act_diverse_120k"
OUT="$PROJ/runs/rl/act120k_residual_ppo/${SLURM_JOB_ID:-local}"
export PROJ RLFT_ROOT \
  PYTHONPATH="$PROJ/rl:$PROJ/diverse:$PROJ/overnight:$PROJ/external/ocbench${PYTHONPATH:+:$PYTHONPATH}" \
  HF_HOME="$RLFT_ROOT/cache/huggingface" HF_HUB_OFFLINE=1 \
  TMPDIR="$RLFT_ROOT/tmp" WARP_CACHE_PATH="$RLFT_ROOT/cache/warp" \
  CUDA_CACHE_PATH="$RLFT_ROOT/cache/cuda" PYTHONUNBUFFERED=1 WANDB_MODE=disabled \
  MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1

mkdir -p "$PROJ/logs" "$OUT"
test "$("$RLFT_ROOT/venv/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["step"])' "$CHECKPOINT/progress.json")" = 120000 || {
  echo "Expected ACT checkpoint at step 120000: $CHECKPOINT" >&2; exit 2;
}
cd "$PROJ"
"$RLFT_ROOT/venv/bin/python" "$PROJ/rl/train_act_residual_ppo.py" \
  --checkpoint "$CHECKPOINT" --out "$OUT" --updates 100000 --num-envs 8 \
  --rollout-steps 128 --max-episode-steps 2500 --max-hours 3.0 \
  --checkpoint-every 5 --eval-every 10 --eval-episodes 10 --eval-seed 920000 \
  --residual-scale 0.05 --learning-rate 3e-4 --seed 120017
