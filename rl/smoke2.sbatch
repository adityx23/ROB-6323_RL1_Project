#!/usr/bin/env bash
# Smoke of the v2b code paths: eval_full (base, 8 episodes), export_ckpt + eval_full on exported-param pickle,
# pg.py grpo (flow SDE + shared x0) and ppo (flow SDE, fixed start), dsrl.py v2 (fixed start). Tiny settings.
#SBATCH --job-name=rl-smoke2
#SBATCH --account=torch_pr_50_tandon_priority
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100|h200
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
: "${PROJ:?submit with ./submit.sh}"
set -uo pipefail
source $PROJ/overnight/env.sh
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
CK=$RLFT_ROOT/runs/diverse/checkpoints/pi05_ocbdiv1k/run/14999
S=$RLFT_ROOT/runs/rl/smoke2-$SLURM_JOB_ID; mkdir -p $S
G=$RLFT_ROOT/runs/rl/v2_grpo/ckpt/$(ls $RLFT_ROOT/runs/rl/v2_grpo/ckpt | grep iter_ | head -1)
cd $PROJ/rl; RC=0
step() { echo "=== $1 $(date -Is)"; shift; "$@"; r=$?; echo "=== rc=$r"; [ $r = 0 ] || RC=1; }
step eval_base $PY eval_full.py --out $S/eval --policy base --envs 8 --limit 8
step export $PY export_ckpt.py --params $G --out $S/export
step eval_params $PY eval_full.py --out $S/eval --policy grpo_v2 --params $G --envs 8 --limit 8
step grpo_flow $PY pg.py --algo grpo --ckpt $CK --out $S/grpo --groups 2 --group-size 4 --iters 2 --max-steps 250 \
     --samples-per-iter 64 --mb 8 --eval-every 2 --save-every 2 --sde flow --noise-level 0.5 --shared-x0
step ppo_flow $PY pg.py --algo ppo --ckpt $CK --out $S/ppo --envs 8 --iters 2 --max-steps 250 --samples-per-iter 64 \
     --mb 8 --eval-every 2 --save-every 2 --sde flow --noise-level 0.5 --fixed-start
step dsrl_v2 $PY dsrl.py --ckpt $CK --out $S/dsrl --envs 8 --iters 2 --eval-every 2 --max-steps 250 --batch 64 \
     --actor-warmup 1 --fixed-start
step eval_dsrl $PY eval_full.py --out $S/eval --policy dsrl --dsrl $S/dsrl/ckpt/latest.pkl --envs 8 --limit 8
echo "end=$(date -Is) rc=$RC"; exit $RC
