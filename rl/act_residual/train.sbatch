#!/usr/bin/env bash
# Residual PPO over frozen ACT-120k (rl/act_residual/train.py), 1 GPU. On Burst submit with burst/submit.sh (adds
# account / partition / CPUs / memory). RUN = runs/act_residual/<TAG>; resubmitting the same TAG resumes.
#   burst/submit.sh --export=ALL,TAG=orig rl/act_residual/train.sbatch                          # Mudit's reward
#   burst/submit.sh --export=ALL,TAG=wrong1,ARGS="--wrong-penalty 1" rl/act_residual/train.sbatch
# HOURS = PPO training hours (evals not counted); keep it ~1.5 h under --time. USR1 15 min before the limit
# stops the run cleanly (last update, eval, residual_final.pt).
#SBATCH --job-name=act-res-ppo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --signal=USR1@900
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
: "${PROJ:?submit with burst/submit.sh (or source config.sh first)}"
: "${TAG:?export TAG=<run name>}"
set -euo pipefail
source $PROJ/overnight/env.sh
export MUJOCO_EGL_DEVICE_ID=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
CK=${CK:-$RLFT_ROOT/runs/act/act_diverse_120k}
RUN=${RUN:-$RLFT_ROOT/runs/act_residual/$TAG}
HOURS=${HOURS:-10.5}
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID ckpt=$CK run=$RUN hours=$HOURS args=${ARGS:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv
[ -f $CK/policy/model.safetensors ] || { echo "missing $CK: run rl/act_residual/fetch_act120k.sh"; exit 1; }
cd $RLFT_ROOT
$PY $PROJ/rl/act_residual/train.py --checkpoint $CK --out $RUN --max-hours $HOURS ${ARGS:-}
echo "end=$(date -Is)"
