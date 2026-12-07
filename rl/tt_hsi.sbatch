#!/usr/bin/env bash
# Test-time hindsight self-improvement: per-task online reward-weighted regression (success-only fine-tuning +
# wrong-order stacks relabeled with the swapped prompt) on one held-out task, starting from the frozen base.
#   POLICY=pi05|act|dp  PAIR=top:bottom  GROUP=id|swap|never|ood   [SMOKE=1]
# Output: $RLFT_ROOT/runs/rl/tt_hsi/<POLICY>_<GROUP>_<top>_<bottom>/metrics.jsonl (per-round success = the curve).
#SBATCH --job-name=rl-tt
#SBATCH --account=torch_pr_50_tandon_priority
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
: "${PROJ:?submit with ./submit.sh}"; : "${POLICY:?}"; : "${PAIR:?}"; : "${GROUP:?}"
PAIR=${PAIR/:/,}   # passed as top:bottom (sbatch --export splits on commas)
set -uo pipefail
source $PROJ/overnight/env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd $PROJ/rl
OUT=$RLFT_ROOT/runs/rl/tt_hsi${SMOKE:+_smoke}/${POLICY}_${GROUP}_${PAIR/,/_}
BC=$RLFT_ROOT/runs/diverse/bc
if [ -n "${SMOKE:-}" ]; then
  RB="--envs 8 --max-steps 300"; R=2; SL=5; EPR=8
else
  RB="--envs 64"; R=9; SL=300; EPR=64
fi
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID policy=$POLICY task=$PAIR group=$GROUP out=$OUT"
run() {
  rm -rf $OUT; mkdir -p $OUT   # a retry restarts the task from the base (no mid-run checkpoints)
  case $POLICY in
    pi05) $PY -X faulthandler awbc.py --ckpt $RLFT_ROOT/runs/diverse/checkpoints/pi05_ocbdiv1k/run/14999 --out $OUT \
            --pair $PAIR --hindsight --rounds $R --episodes-per-round $EPR --keep-rounds 100 \
            --exec-rows 30 --bc-steps $SL --mb 32 --demo-frac 0.25 --lr 5e-6 $RB ;;
    act|dp) B=$BC/$([ $POLICY = act ] && echo act_200k || echo diffusion)
            $PY -X faulthandler selfimit_bc.py --base $B --out $OUT --pair $PAIR --hindsight --iters $R \
              --sl-steps $SL --sl-lr 1e-5 --mb 32 --demo-frac 0.25 $RB ;;
  esac
}
for try in 1 2 3; do run; rc=$?; [ $rc -eq 0 ] && break; echo "attempt $try rc=$rc; retrying from the base"; done
echo "end=$(date -Is) rc=$rc"; exit $rc
