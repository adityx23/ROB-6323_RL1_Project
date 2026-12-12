#!/usr/bin/env bash
# Evaluate ACT-120k alone or with a residual on the 240 `id` episodes of diverse/eval_colored.py's plan
# (rl/act_residual/evaluate.py), 1 GPU, array index = shard of 4. Results: OUT/results.jsonl (default
# runs/color_eval, next to the pi0.5 / DSRL rows; diverse/eval_colored.py summary makes the tables).
#   burst/submit.sh --array=0-3 --export=ALL,NAME=act120k rl/act_residual/eval.sbatch
#   burst/submit.sh --array=0-3 --export=ALL,NAME=act120k_orig,RESIDUAL=$RLFT_ROOT/runs/act_residual/orig/residual_final.pt rl/act_residual/eval.sbatch
# A rerun skips the episodes already in results.jsonl for NAME.
#SBATCH --job-name=act-res-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
: "${PROJ:?submit with burst/submit.sh (or source config.sh first)}"
: "${NAME:?export NAME=<policy name for results.jsonl>}"
set -euo pipefail
source $PROJ/overnight/env.sh
export MUJOCO_EGL_DEVICE_ID=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
CK=${CK:-$RLFT_ROOT/runs/act/act_diverse_120k}
OUT=${OUT:-$RLFT_ROOT/runs/color_eval}; mkdir -p $OUT
SHARD=${SLURM_ARRAY_TASK_ID:-0}; NSHARDS=${NSHARDS:-4}
echo "start=$(date -Is) host=$(hostname) name=$NAME shard=$SHARD/$NSHARDS ckpt=$CK residual=${RESIDUAL:-}"
[ -f $CK/policy/model.safetensors ] || { echo "missing $CK: run rl/act_residual/fetch_act120k.sh"; exit 1; }
cd $RLFT_ROOT
$PY $PROJ/rl/act_residual/evaluate.py run --checkpoint $CK --out $OUT --name $NAME --shard $SHARD \
  --nshards $NSHARDS ${RESIDUAL:+--residual $RESIDUAL} ${ARGS:-}
echo "end=$(date -Is)"
