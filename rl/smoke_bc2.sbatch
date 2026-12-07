#!/usr/bin/env bash
#SBATCH --job-name=rl-bcsmoke2
#SBATCH --account=torch_pr_50_tandon_priority
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
source $PROJ/overnight/env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd $PROJ/rl
S="--envs 8 --iters 2 --max-steps 300 --eval-every 1"
O=$RLFT_ROOT/runs/rl/smoke2; rm -rf $O; mkdir -p $O
B=$RLFT_ROOT/runs/diverse/bc
E="--out $O/eval --limit 8 --max-steps 300 --envs 8"
fail=0; t(){ echo "### $*"; "$@" || { echo "FAILED: $*"; fail=1; }; }
t $PY -X faulthandler smoke_bc2.py
t $PY dsrl_bc.py --base $B/act_200k --out $O/dsrl_act $S --actor-warmup 1
t $PY dsrl_bc.py --base $B/diffusion --out $O/dsrl_dp $S --actor-warmup 1
t $PY selfimit_bc.py --base $B/act_200k --out $O/sil_act $S --sl-steps 5
t $PY selfimit_bc.py --base $B/diffusion --out $O/sil_dp $S --sl-steps 5
t $PY ppo_bc.py --algo rppo --base $B/act_200k --out $O/rppo_act $S
t $PY ppo_bc.py --algo dppo --base $B/diffusion --out $O/dppo_dp $S
t $PY eval_bc_full.py $E --policy s_dsrl_act --base $B/act_200k --dsrl $O/dsrl_act/ckpt/latest.pt
t $PY eval_bc_full.py $E --policy s_dsrl_dp --base $B/diffusion --dsrl $O/dsrl_dp/ckpt/latest.pt
t $PY eval_bc_full.py $E --policy s_sil_act --base $O/sil_act/ckpt/policy_latest
t $PY eval_bc_full.py $E --policy s_rppo_act --base $B/act_200k --rppo $O/rppo_act/ckpt/rppo_latest.pt
t $PY eval_bc_full.py $E --policy s_dppo_dp --base $O/dppo_dp/ckpt/policy_latest
t $PY selfimit_bc.py --base $B/act_200k --out $O/hsil_act $S --sl-steps 5 --hindsight
t $PY cfg_bc.py --base $B/act_200k --out $O/cfg_act $S --sl-steps 5
t $PY cfg_bc.py --base $B/diffusion --out $O/cfg_dp $S --sl-steps 5
t $PY eval_bc_full.py $E --policy s_cfg_act --base $O/cfg_act/ckpt/policy_latest
t $PY eval_bc_full.py $E --policy s_cfg_dp --base $O/cfg_dp/ckpt/policy_latest
echo "SMOKE fail=$fail"; exit $fail
