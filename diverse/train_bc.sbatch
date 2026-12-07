#!/usr/bin/env bash
# ACT / Diffusion Policy baselines on local/ocb_diverse_1k (diverse/bc_train.py), one GPU, no rendering.
#   ./submit.sh --export=ALL,POLICY=act diverse/train_bc.sbatch
#   ./submit.sh --export=ALL,POLICY=diffusion diverse/train_bc.sbatch
#   ./submit.sh --export=ALL,POLICY=act,SMOKE=1 diverse/train_bc.sbatch   # 200 steps + server inference check
# Runs: $RLFT_ROOT/runs/diverse/bc/<POLICY>[_smoke]; eval with diverse/eval_diverse.sbatch BC_RUN=<run>.
#SBATCH --job-name=dv-bc
#SBATCH --account=torch_pr_50_tandon_priority
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100|h100|h200
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
: "${PROJ:?submit with ./submit.sh (or source config.sh first)}"
: "${POLICY:?set POLICY=act|diffusion}"
set -euo pipefail
source $PROJ/overnight/env.sh
OUT=$RLFT_ROOT/runs/diverse/bc/${NAME:-$POLICY}${SMOKE:+_smoke}
echo "start=$(date -Is) host=$(hostname) job=$SLURM_JOB_ID policy=$POLICY out=$OUT args=${ARGS:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $PROJ/diverse
if [ -n "${SMOKE:-}" ]; then
  rm -rf $OUT
  $PY bc_train.py --policy $POLICY --out $OUT --steps 200 --save-every 200 --workers 8
  $PY - <<PY
import json, numpy as np, sys, torch
sys.argv = ["x"]
from bc_serve import BCServer
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
srv = BCServer("$OUT")
ds = LeRobotDataset("local/ocb_diverse_1k")
s = ds[1234]
img = lambda k: (s[k].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
obs = {"observation/front": img("observation.images.front"), "observation/wrist": img("observation.images.wrist"),
       "observation/state": s["observation.state"].numpy(), "prompt": s["task"]}
a = srv.infer(obs)["actions"]
for p in ("stack the orange cube on top of the cyan cube",):  # unseen colors must work too
    a2 = srv.infer(dict(obs, prompt=p))["actions"]
print("actions", a.shape, "finite", bool(np.isfinite(a).all()), "first row", np.round(a[0], 3))
print("state  ", np.round(s["observation.state"].numpy()[:7], 3), "| ood prompt ok", a2.shape)
assert a.shape[1] == 7 and a.shape[0] >= 5 and np.isfinite(a).all() and np.isfinite(a2).all()
print("BC SMOKE OK")
PY
else
  $PY bc_train.py --policy $POLICY --out $OUT ${ARGS:-}
fi
echo "end=$(date -Is)"
