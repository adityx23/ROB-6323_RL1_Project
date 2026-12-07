#!/usr/bin/env bash
# Final experiment batch (2026-12-07), all detached Slurm jobs (no watchers):
#  A  headline pi0.5 numbers on fresh eval seeds 1,2: base, DSRL final ckpts (s0/s1 it149, unselected), DSRL best
#     (b002 it49, selected on seed 0), distilled DSRL           -> runs/rl/eval_ext/seed<k>
#  B  is the gain RL or just less noise? (seed 1): base noise x0, base noise x0.5, DSRL actor mean -> eval_ext/seed1
#  C  DSRL learning curve on the original plan (seed 0): s0 iter 24/49/74/99           -> runs/rl/eval_full
#  D  DSRL on every policy class: train DSRL on ACT, full evals of DSRL ACT + DSRL DP (seed 0) -> runs/rl/eval_bc_full
set -euo pipefail
cd "$(dirname "$0")/.."
export RLFT_ROOT=/scratch/aap9348/rlft-bench
R=$RLFT_ROOT/runs/rl; BC=$RLFT_ROOT/runs/diverse/bc
sub(){ ./submit.sh --constraint=l40s "$@" | awk '{print $4}'; }
# pi0.5 eval (rl/eval_full.sbatch). Job names must be unique: its claim.sh cancels pending jobs sharing a name.
pi(){ local tag=$1 pol=$2 out=$3 vars=$4
  echo "$tag $pol $(sub --job-name=rl-fin-$pol --time=06:00:00 "--export=ALL,POLICY=$pol,OUT=$out,$vars" rl/eval_full.sbatch)"; }
# A
for k in 1 2; do O=$R/eval_ext/seed$k
  pi A pi05_base_s$k      $O "EXTRA=--eval-seed $k"
  pi A pi05_dsrl_s0_s$k   $O "DSRL=$R/v3_dsrl_b005_s0/ckpt/iter_149.pkl,EXTRA=--eval-seed $k"
  pi A pi05_dsrl_s1_s$k   $O "DSRL=$R/v3_dsrl_b005_s1/ckpt/iter_149.pkl,EXTRA=--eval-seed $k"
  pi A pi05_dsrl_b002_s$k $O "DSRL=$R/v3_dsrl_b002_s0/ckpt/iter_49_best.pkl,EXTRA=--eval-seed $k"
  pi A pi05_distill_s$k   $O "PARAMS=$R/v4b_distill_dsrl/ckpt/round_15_final.pkl,EXTRA=--eval-seed $k"
done
# B
O=$R/eval_ext/seed1
pi B pi05_base_noise0_s1   $O "EXTRA=--eval-seed 1 --noise-scale 0"
pi B pi05_base_noise05_s1  $O "EXTRA=--eval-seed 1 --noise-scale 0.5"
pi B pi05_dsrl_s0_mean_s1  $O "DSRL=$R/v3_dsrl_b005_s0/ckpt/iter_149.pkl,DSRL_MEAN=1,EXTRA=--eval-seed 1"
# C
for it in 24 49 74 99; do
  pi C dsrl_v3_s0_it$it $R/eval_full "DSRL=$R/v3_dsrl_b005_s0/ckpt/iter_$it.pkl"
done
# D
j=$(sub --job-name=rl-fin-dsrl_act "--export=ALL,ALGO=dsrl,BASE=act_200k,NAME=dsrl_act" rl/train_bc_rl.sbatch)
echo "D dsrl_act train $j"
echo "D act_dsrl eval $(sub --dependency=afterok:$j --job-name=rl-fin-ev-act_dsrl --time=06:00:00 \
  "--export=ALL,ALGO=eval,POLICY=act_dsrl,EVAL_ARGS=--base $BC/act_200k --dsrl $R/dsrl_act/ckpt/best.pt" rl/train_bc_rl.sbatch)"
echo "D dp_dsrl eval $(sub --job-name=rl-fin-ev-dp_dsrl --time=06:00:00 \
  "--export=ALL,ALGO=eval,POLICY=dp_dsrl,EVAL_ARGS=--base $BC/diffusion --dsrl $R/dsrl_dp/ckpt/best.pt" rl/train_bc_rl.sbatch)"
