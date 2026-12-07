#!/usr/bin/env bash
#SBATCH --job-name=dv-openloop
#SBATCH --account=torch_pr_50_tandon_priority
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s|a100|h100|h200
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
source $PROJ/overnight/env.sh
for r in act act_200k diffusion; do echo "=== $r"; $PY $PROJ/diverse/diag/openloop.py $RLFT_ROOT/runs/diverse/bc/$r; done
