#!/usr/bin/env bash
# Full 816-episode color eval (rl/eval_full.py) of the base or an RL result; optional openpi export first.
#   export RLFT_ROOT=/scratch/aap9348/rlft-bench
#   ./submit.sh --export=ALL,POLICY=base rl/eval_full.sbatch
#   ./submit.sh --export=ALL,POLICY=grpo_v2,PARAMS=<run>/ckpt/iter_64.pkl,EXPORT=<run>/export_iter64 rl/eval_full.sbatch
#   ./submit.sh --export=ALL,POLICY=dsrl_v2,DSRL=<run>/ckpt/best.pkl rl/eval_full.sbatch
# Results: $RLFT_ROOT/runs/rl/eval_full/{results.jsonl,SUMMARY.md,summary.json} (OUT to change)
#SBATCH --job-name=rl-evalfull
#SBATCH --account=torch_pr_50_tandon_priority
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
: "${PROJ:?submit with ./submit.sh (or source config.sh first)}"
: "${POLICY:?set POLICY=<name>}"
[ -d $RLFT_ROOT/runs/diverse/checkpoints ] || { echo "export RLFT_ROOT=/scratch/aap9348/rlft-bench before ./submit.sh"; exit 1; }
set -uo pipefail
source $PROJ/overnight/env.sh
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
OUT=${OUT:-$RLFT_ROOT/runs/rl/eval_full}
source $PROJ/rl/claim.sh $OUT/.claim-$POLICY
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID policy=$POLICY params=${PARAMS:-} dsrl=${DSRL:-}"
cd $PROJ/rl
if [ -n "${EXPORT:-}" ]; then $PY export_ckpt.py --params $PARAMS --out $EXPORT || exit 1; fi
for try in 1 2 3; do  # the MuJoCo renderer aborts now and then (rc 134); eval_full.py skips episodes already done
  $PY -X faulthandler eval_full.py --out $OUT --policy $POLICY ${PARAMS:+--params $PARAMS} ${DSRL:+--dsrl $DSRL} \
      ${DSRL_MEAN:+--dsrl-mean} ${LIMIT:+--limit $LIMIT} ${MAX_STEPS:+--max-steps $MAX_STEPS} ${EXTRA:-}
  r=$?; [ $r -eq 0 ] && break; echo "attempt $try failed rc=$r; retrying"
done
cd $PROJ/diverse && $PY eval_colored.py summary $OUT > /dev/null
[ $r -eq 0 ] && claim_done
echo "end=$(date -Is) rc=$r"; exit $r
