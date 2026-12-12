# ROB-6323 Reinforcement Learning Project: VLA Policy Behavior Steering experiments

## Installation

```bash
git clone https://github.com/adityx23/ROB-6323_RL1_Project.git
cd ROB-6323_RL1_Project
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init external/lair-openpi external/ocbench
source config.sh && bash torch-setup/prepare_deps.sh   # pinned commits + openpi compat patch
cd external/rlft-bench
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11   # Linux x86_64 + CUDA 12; installs ../lair-openpi and ../ocbench editable
```

Dependencies are public: [openpi](https://github.com/Physical-Intelligence/openpi) (+ `external/patches/openpi-lair-compat.patch`)
and [OCBench](https://github.com/seohongpark/ocbench); `external/rlft-bench` is an in-repo stand-in for the private
rlft-bench. Cluster steps (Slurm, NYU Torch / Maxwell): [AGENTS.md](AGENTS.md).

## Checkpoints

- π0.5 OCBench cube-stacking checkpoint ladder: https://huggingface.co/adityx23/pi05-ocb-stack-ladder
