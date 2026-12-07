#!/usr/bin/env bash
# RL on the ACT / DP baselines (rl/residual_rl.py, rl/critic_rl.py) and their full evals (rl/eval_bc_full.py).
#   ./submit.sh --export=ALL,ALGO=residual,BASE=act_200k,NAME=res_act rl/train_bc_rl.sbatch
#   ./submit.sh --export=ALL,ALGO=vgps,BASE=diffusion,NAME=vgps_dp rl/train_bc_rl.sbatch
#   ./submit.sh --export=ALL,ALGO=parl,BASE=diffusion,NAME=parl_dp rl/train_bc_rl.sbatch
#   ./submit.sh --export=ALL,ALGO=eval,POLICY=dp_vgps,EVAL_ARGS="--base ... --critic ..." rl/train_bc_rl.sbatch
#   SMOKE=1: tiny settings (8 envs, 2 iterations, short episodes)
# BASE = a run under $RLFT_ROOT/runs/diverse/bc; runs land in $RLFT_ROOT/runs/rl/<NAME>.
#SBATCH --job-name=rl-bc
#SBATCH --account=torch_pr_50_tandon_priority
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100|h100|h200
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
: "${PROJ:?submit with ./submit.sh (or source config.sh first)}"
: "${ALGO:?set ALGO=residual|vgps|parl|dsrl|sil|dppo|rppo|cfg|eval}"
set -uo pipefail
source $PROJ/overnight/env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false  # rollout.py imports jax; keep it off the GPU
cd $PROJ/rl
B=$RLFT_ROOT/runs/diverse/bc/${BASE:-}
S=(); [ -n "${SMOKE:-}" ] && S=(--envs 8 --iters 2 --max-steps 300 --eval-every 1)
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID algo=$ALGO base=${BASE:-} name=${NAME:-} args=${ARGS:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run() {
  case $ALGO in
    residual) $PY -X faulthandler residual_rl.py --base $B --out $RLFT_ROOT/runs/rl/$NAME "${S[@]}" ${SMOKE:+--warmup 1} ${ARGS:-} ;;
    vgps|parl) $PY -X faulthandler critic_rl.py --mode $ALGO --base $B --out $RLFT_ROOT/runs/rl/$NAME "${S[@]}" \
                 ${SMOKE:+--distill-after 0 --distill-states 64 --sl-steps 5 --n-cand 4} ${ARGS:-} ;;
    dsrl) $PY -X faulthandler dsrl_bc.py --base $B --out $RLFT_ROOT/runs/rl/$NAME "${S[@]}" ${SMOKE:+--actor-warmup 1} ${ARGS:-} ;;
    sil) $PY -X faulthandler selfimit_bc.py --base $B --out $RLFT_ROOT/runs/rl/$NAME "${S[@]}" ${SMOKE:+--sl-steps 5} ${ARGS:-} ;;
    dppo|rppo) $PY -X faulthandler ppo_bc.py --algo $ALGO --base $B --out $RLFT_ROOT/runs/rl/$NAME "${S[@]}" ${ARGS:-} ;;
    cfg) $PY -X faulthandler cfg_bc.py --base $B --out $RLFT_ROOT/runs/rl/$NAME "${S[@]}" ${SMOKE:+--sl-steps 5} ${ARGS:-} ;;
    eval) $PY -X faulthandler eval_bc_full.py --out ${OUT:-$RLFT_ROOT/runs/rl/eval_bc_full} --policy $POLICY \
            ${SMOKE:+--limit 8 --max-steps 300} ${EVAL_ARGS:-} ;;
    *) echo "unknown ALGO $ALGO"; return 1 ;;
  esac
}
# the MuJoCo renderer aborts now and then (rc 134); evals resume, training runs restart (their dirs are reused)
for try in 1 2 3; do run; rc=$?; [ $rc -eq 0 ] && break; [ $ALGO = eval ] || break; echo "attempt $try rc=$rc; retrying"; done
echo "end=$(date -Is) rc=$rc"; exit $rc
