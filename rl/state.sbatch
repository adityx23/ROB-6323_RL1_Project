#!/usr/bin/env bash
# State-based flow policy from scratch (rl/state_policy.py): STAGE=data (CPU) | smoke (GPU) | train (GPU).
#   data : rl/state_data.py -> $RLFT_ROOT/runs/state/data.npz (the 1000 ocb_diverse_1k demos, every control step)
#   smoke: tiny data (8 demos) + 300 train steps + 2-iteration DSRL + an 8-episode eval, all in runs/state/smoke*
#   train: rl/state_train.py -> $RLFT_ROOT/runs/diverse/bc/state (BCPolicy dispatches to StatePolicy there)
# Queue everything with rl/queue_state.sh.
#SBATCH --job-name=st
#SBATCH --account=torch_pr_50_tandon_priority
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
: "${PROJ:?submit with ./submit.sh}"; : "${STAGE:?set STAGE=data|smoke|train}"
set -euo pipefail
source $PROJ/overnight/env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd $PROJ/rl
S=$RLFT_ROOT/runs/state; BC=$RLFT_ROOT/runs/diverse/bc
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID stage=$STAGE"
case $STAGE in
  data) $PY state_data.py --out $S/data.npz --workers ${SLURM_CPUS_PER_TASK:-16} ;;
  train) $PY state_train.py --data $S/data.npz --out $BC/state ${ARGS:-} ;;
  smoke)
    rm -rf $S/smoke $BC/state_smoke $RLFT_ROOT/runs/rl/dsrl_state_smoke $S/smoke_eval
    $PY state_data.py --out $S/smoke/data.npz --limit 8 --workers 8
    $PY state_train.py --data $S/smoke/data.npz --out $BC/state_smoke --steps 300 --batch 256 --val-frac 0.2
    $PY -X faulthandler dsrl_bc.py --base $BC/state_smoke --out $RLFT_ROOT/runs/rl/dsrl_state_smoke \
        --envs 8 --iters 2 --max-steps 300 --eval-every 1 --actor-warmup 1
    $PY -X faulthandler eval_bc_full.py --base $BC/state_smoke --out $S/smoke_eval --policy state_smoke \
        --limit 8 --max-steps 300 --eval-seed 1
    $PY -X faulthandler eval_bc_full.py --base $BC/state_smoke --out $S/smoke_eval --policy state_smoke_dsrl \
        --dsrl $RLFT_ROOT/runs/rl/dsrl_state_smoke/ckpt/latest.pt --limit 8 --max-steps 300
    echo SMOKE_OK ;;
  *) echo "unknown STAGE $STAGE"; exit 1 ;;
esac
echo "end=$(date -Is)"
