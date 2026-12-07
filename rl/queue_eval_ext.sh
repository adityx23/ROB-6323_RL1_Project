#!/usr/bin/env bash
# Extensive eval of the settled comparison: base vs DSRL for pi0.5 / ACT / DP (+ distilled pi0.5), on fresh eval
# seeds (1..3) that no checkpoint was selected on. Each seed = the full 816-episode plan with new env seeds,
# top-cube draws and sampling noise. Seed 0 (the original plan) already exists in runs/rl/eval_full / eval_bc_full.
# Results: $RLFT_ROOT/runs/rl/eval_ext/seed<k>/results.jsonl
#   SEEDS="1 2 3" rl/queue_eval_ext.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export RLFT_ROOT=/scratch/aap9348/rlft-bench
R=$RLFT_ROOT/runs/rl; BC=$RLFT_ROOT/runs/diverse/bc
SEEDS=${SEEDS:-"1 2 3"}
DSRL_ACT_JOB=${DSRL_ACT_JOB:-25872546}  # round-2 DSRL ACT training (not finished when this was written)
sub(){ ./submit.sh --constraint=l40s "$@" | awk '{print $4}'; }
for k in $SEEDS; do
  O=$R/eval_ext/seed$k
  # pi0.5 (rl/eval_full.sbatch; unique job names: its claim.sh cancels pending jobs sharing a name)
  pi(){ local name=$1 extra=$2; echo "pi05_$name s$k $(sub --job-name=rl-ext-pi05-$name-s$k --time=08:00:00 \
        "--export=ALL,POLICY=pi05_$name,OUT=$O,$extra" rl/eval_full.sbatch)"; }
  pi base      "EXTRA=--eval-seed $k"
  pi dsrl_s0   "DSRL=$R/v3_dsrl_b005_s0/ckpt/iter_149.pkl,EXTRA=--eval-seed $k"
  pi dsrl_s1   "DSRL=$R/v3_dsrl_b005_s1/ckpt/iter_149.pkl,EXTRA=--eval-seed $k"
  pi dsrl_b002 "DSRL=$R/v3_dsrl_b002_s0/ckpt/iter_49_best.pkl,EXTRA=--eval-seed $k"
  pi distill   "PARAMS=$R/v4b_distill_dsrl/ckpt/round_15_final.pkl,EXTRA=--eval-seed $k"
  # ACT / DP (rl/train_bc_rl.sbatch ALGO=eval)
  bc(){ local name=$1 eargs=$2; shift 2; echo "$name s$k $(sub "$@" --job-name=rl-ext-$name-s$k --time=08:00:00 \
        "--export=ALL,ALGO=eval,POLICY=$name,OUT=$O,EVAL_ARGS=$eargs --eval-seed $k" rl/train_bc_rl.sbatch)"; }
  bc act_base  "--base $BC/act_200k"
  bc dp_base   "--base $BC/diffusion"
  bc act_dsrl  "--base $BC/act_200k --dsrl $R/dsrl_act/ckpt/best.pt" --dependency=afterok:$DSRL_ACT_JOB
  bc dp_dsrl   "--base $BC/diffusion --dsrl $R/dsrl_dp/ckpt/best.pt"
done
