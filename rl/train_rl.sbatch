#!/usr/bin/env bash
# RL on the diverse pi0.5 expert (rl/PLAN.md): ALGO = grpo | ppo | awbc | dsrl | ngrpo | nppo (noise-space PG, pg_noise.py); extra args in ARGS.
#   export RLFT_ROOT=/scratch/aap9348/rlft-bench
#   ./submit.sh --export=ALL,ALGO=grpo,NAME=grpo_s0 rl/train_rl.sbatch
#   ./submit.sh --export=ALL,ALGO=dsrl,NAME=dsrl_box1.5,ARGS="--box 1.5" rl/train_rl.sbatch
# Backup copy: submit again with the same --job-name plus the gh133 reservation; rl/claim.sh runs only one.
# Resubmitting with the same NAME resumes pg.py runs (grpo/ppo) from their latest checkpoint.
#SBATCH --job-name=rl-train
#SBATCH --account=torch_pr_50_tandon_priority
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
: "${PROJ:?submit with ./submit.sh (or source config.sh first)}"
: "${ALGO:?set ALGO=grpo|ppo|awbc|dsrl|ngrpo|nppo}"
[ -d $RLFT_ROOT/runs/diverse/checkpoints ] || { echo "export RLFT_ROOT=/scratch/aap9348/rlft-bench before ./submit.sh"; exit 1; }
set -uo pipefail
source $PROJ/overnight/env.sh
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
CK=${CKPT:-$RLFT_ROOT/runs/diverse/checkpoints/pi05_ocbdiv1k/run/14999}
OUT=$RLFT_ROOT/runs/rl/${NAME:-${ALGO}_s0}; mkdir -p $OUT
source $PROJ/rl/claim.sh $OUT/.claim
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID algo=$ALGO out=$OUT args=${ARGS:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 > $OUT/gpu-$SLURM_JOB_ID.csv &
cd $PROJ/rl
case $ALGO in
  grpo|ppo) $PY -X faulthandler pg.py --algo $ALGO --ckpt $CK --out $OUT ${ARGS:-} ;;
  awbc|dsrl) $PY -X faulthandler $ALGO.py --ckpt $CK --out $OUT ${ARGS:-} ;;
  ngrpo|nppo) $PY -X faulthandler pg_noise.py --algo ${ALGO#n} --ckpt $CK --out $OUT ${ARGS:-} ;;
  *) echo "unknown ALGO $ALGO"; exit 1 ;;
esac
rc=$?
# the MuJoCo renderer aborts now and then (rc 134): pg_noise.py and awbc.py resume from ckpt/latest.pkl, so retry them
for try in 2 3 4; do
  [ $rc -eq 0 ] && break
  case $ALGO in ngrpo|nppo|awbc) ;; *) break ;; esac
  echo "attempt $((try - 1)) failed rc=$rc; retrying (resume)"
  if [ $ALGO = awbc ]; then $PY -X faulthandler awbc.py --ckpt $CK --out $OUT ${ARGS:-}
  else $PY -X faulthandler pg_noise.py --algo ${ALGO#n} --ckpt $CK --out $OUT ${ARGS:-}; fi
  rc=$?
done
[ $rc -eq 0 ] && claim_done
echo "end=$(date -Is) rc=$rc"; exit $rc
