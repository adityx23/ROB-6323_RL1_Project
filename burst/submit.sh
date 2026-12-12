#!/usr/bin/env bash
# Submit a job script of this repo on NYU Burst (the HPC cloud-bursting cluster used by courses).
# The job scripts were written for Torch: their #SBATCH account / partition / constraint / cpus / mem / gres lines
# don't exist or don't fit on Burst's fixed node types. This drops those lines from a copy of the script, and then
# submits the copy like ../submit.sh does (from RLFT_ROOT, env exported). The copy goes to $RLFT_ROOT/tmp/burst.
#   export ACCOUNT=<your course account, see `sacctmgr show assoc user=$USER format=account%30`>
#   burst/submit.sh [sbatch options] <script.sbatch> [script args]
# A script that asks for a GPU goes to $GPU_PARTITION, anything else to $CPU_PARTITION. Check the partition
# names with `sinfo -s` and override them if they differ, e.g. GPU_PARTITION=g2-standard-48 burst/submit.sh ...
# Options given here override the defaults (sbatch: command line beats #SBATCH; later options beat earlier ones).
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$here/config.sh"
: "${ACCOUNT:?export ACCOUNT=<your Burst course account>}"
GPU_PARTITION=${GPU_PARTITION:-c12m85-a100-1}   # 1x A100 40 GB, 12 vCPU, 85 GB RAM
GPU_CPUS=${GPU_CPUS:-12} GPU_MEM=${GPU_MEM:-80G}
CPU_PARTITION=${CPU_PARTITION:-n2c48m24}         # CPU only (setup, downloads)
CPU_CPUS=${CPU_CPUS:-8} CPU_MEM=${CPU_MEM:-16G}
mkdir -p "$RLFT_ROOT/logs" "$RLFT_ROOT/tmp/burst"
pre=() post=() script=
for a in "$@"; do
  if [ -z "$script" ] && [[ "$a" == *.sbatch || "$a" == *.slurm ]] && [ -f "$a" ]; then
    script=$(cd "$(dirname "$a")" && pwd)/$(basename "$a")
  elif [ -z "$script" ]; then pre+=("$a"); else post+=("$a"); fi
done
[ -n "$script" ] || { echo "usage: burst/submit.sh [sbatch options] <script.sbatch> [args]" >&2; exit 1; }
copy=$RLFT_ROOT/tmp/burst/$(basename "$script")
grep -vE '^#SBATCH +--(account|partition|constraint|cpus-per-task|mem|gres)([ =]|$)' "$script" > "$copy"
if grep -qE '^#SBATCH +--gres=gpu' "$script"; then
  res=(--partition="$GPU_PARTITION" --gres=gpu:1 --cpus-per-task="$GPU_CPUS" --mem="$GPU_MEM")
else
  res=(--partition="$CPU_PARTITION" --cpus-per-task="$CPU_CPUS" --mem="$CPU_MEM")
fi
cd "$RLFT_ROOT"
exec sbatch --export=ALL --account="$ACCOUNT" "${res[@]}" ${pre[@]+"${pre[@]}"} "$copy" ${post[@]+"${post[@]}"}
