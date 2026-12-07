#!/usr/bin/env bash
# End-to-end smoke of all four RL methods with tiny settings (8 worlds, 250-step episodes, 1-2 iterations).
#   export RLFT_ROOT=/scratch/aap9348/rlft-bench; ./submit.sh rl/smoke.sbatch      (ONLY="grpo dsrl" to pick)
#SBATCH --job-name=rl-smoke
#SBATCH --account=torch_pr_50_tandon_priority
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
: "${PROJ:?submit with ./submit.sh (or source config.sh first)}"
set -uo pipefail
source $PROJ/overnight/env.sh
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
CK=$RLFT_ROOT/runs/diverse/checkpoints/pi05_ocbdiv1k/run/14999
S=$RLFT_ROOT/runs/rl/smoke-$SLURM_JOB_ID
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $PROJ/rl
RC=0
for m in ${ONLY:-grpo ppo awbc dsrl}; do
  echo "=== $m $(date -Is)"
  case $m in
    grpo) $PY pg.py --algo grpo --ckpt $CK --out $S/grpo --groups 2 --group-size 4 --iters 2 --max-steps 250 \
            --samples-per-iter 64 --mb 8 --eval-every 2 --save-every 2 ;;
    ppo)  $PY pg.py --algo ppo --ckpt $CK --out $S/ppo --envs 8 --iters 2 --max-steps 250 \
            --samples-per-iter 64 --mb 8 --eval-every 2 --save-every 2 ;;
    awbc) $PY awbc.py --ckpt $CK --out $S/awbc --envs 8 --rounds 2 --episodes-per-round 8 --bc-steps 8 \
            --mb 8 --max-steps 250 ;;
    dsrl) $PY dsrl.py --ckpt $CK --out $S/dsrl --envs 8 --iters 2 --eval-every 2 --max-steps 250 --batch 64 ;;
  esac
  r=$?; echo "=== $m rc=$r"; [ $r = 0 ] || RC=1
done
echo "end=$(date -Is) rc=$RC"; exit $RC
