#!/usr/bin/env bash
#SBATCH --job-name=rl-bcsmoke3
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
O=$RLFT_ROOT/runs/rl/smoke3; rm -rf $O; mkdir -p $O
B=$RLFT_ROOT/runs/diverse/bc
E="--out $O/eval --limit 8 --max-steps 300 --envs 8"
fail=0; t(){ echo "### $*"; "$@" || { echo "FAILED: $*"; fail=1; }; }
t $PY -X faulthandler smoke_bc3.py
t $PY selfimit_bc.py --base $B/act_200k --out $O/hsil_act $S --sl-steps 5 --hindsight
t $PY cfg_bc.py --base $B/act_200k --out $O/cfg_act $S --sl-steps 5
t $PY cfg_bc.py --base $B/diffusion --out $O/cfg_dp $S --sl-steps 5
t $PY eval_bc_full.py $E --policy s_cfg_act --base $O/cfg_act/ckpt/policy_latest
t $PY eval_bc_full.py $E --policy s_cfg_dp --base $O/cfg_dp/ckpt/policy_latest
echo "SMOKE fail=$fail"; exit $fail
