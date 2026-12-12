# Shared paths for every script in this repo.  Usage:  source config.sh
# Default layout = a recursive clone of this repo: external/rlft-bench, external/lair-openpi and external/ocbench side
# by side (rlft-bench's pyproject installs ../lair-openpi and ../ocbench). Data, caches, venvs, runs and logs all live
# inside RLFT_ROOT, so put the clone on /scratch, not $HOME. Override RLFT_ROOT / LAIR_OPENPI / OCBENCH for other
# checkouts.
#
# Public dependencies (the original private adityx23/rlft-bench and adityx23/lair-openpi are not accessible):
#   external/lair-openpi  Physical-Intelligence/openpi @ LAIR_COMMIT + external/patches/openpi-lair-compat.patch
#                         (train-time RTC, RTC-prefix inference, openpi.training.norm_stats.ensure)
#   external/ocbench      seohongpark/ocbench @ OCBENCH_COMMIT
#   external/rlft-bench   in-repo stand-in for rlft-bench (OCBench adapter / importer / generator API), see its README
# torch-setup/prepare_deps.sh checks the commits and applies the patch; setup.sbatch / maxwell/setup.sh call it.
PROJ=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PROJ
export RLFT_ROOT=${RLFT_ROOT:-$PROJ/external/rlft-bench}
export LAIR_OPENPI=${LAIR_OPENPI:-$(dirname "$RLFT_ROOT")/lair-openpi}
export OCBENCH=${OCBENCH:-$(dirname "$RLFT_ROOT")/ocbench}
export LAIR_COMMIT=215abfb217dbac7d5f1273282331b9b1866c0479     # Physical-Intelligence/openpi, main
export OCBENCH_COMMIT=ab6a2c2602b9ac2196e786aea7b7fab2fe779d98  # seohongpark/ocbench, main (ocbench 1.0.2)
# Slurm account: the scripts default to torch_pr_50_tandon_priority (setup: torch_pr_50_general);
# set ACCOUNT to override it for every job submitted with submit.sh.
export ACCOUNT=${ACCOUNT:-}
