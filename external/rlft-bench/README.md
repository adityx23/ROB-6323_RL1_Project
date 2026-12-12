# rlft-bench (public stand-in)

The original `adityx23/rlft-bench` (branch `binary-advc`) is private. This directory replaces it with the small
part of its API that ROB-6323_RL1_Project imports, re-implemented on the public
[OCBench](https://github.com/seohongpark/ocbench) (`../ocbench`) and
[openpi](https://github.com/Physical-Intelligence/openpi) (`../lair-openpi`, patched with
`../patches/openpi-lair-compat.patch`).

| Module | Provides |
|---|---|
| `rlft_bench.envs.ocbench_adapter` | `OCBenchAdapter`: batched MJWarp env, absolute joint-target stepping, CPU rendering, sim-state get/set |
| `rlft_bench.data.ocb_import` | `load_ocb`: regenerated `.npz` parts -> per-episode dicts (actions, joints, images, 19-d proprio) |
| `rlft_bench.data.regenerate` | `generate`, `GenKnobs`, `_scale_box` (coverage / speed / DART knobs) |
| `rlft_bench.actions.spaces` | `OCB_JOINT_SCALE`, `JointSpace`, `relabel_episode_abs` |
| `rlft_bench.third_party.ocbench_streaming_data` | OCBench's streaming MJWarp collector + `HOOKS` |
| `scripts/gen_data.py` | `regen` (GPU demo generation) and `download` (released OCBench shards) |

Not reproduced: rlft-bench's Hydra training stack (`scripts/train_base.py`, `scripts/train_rl.py`, `tests/`), so
`torch-setup/train_base.sbatch`, `train_rl.sbatch`, `submit_bases.sh` and `test_binary_advc.sbatch` do not run.
For flow-BC / binary-AdvC baselines on OCBench use `../ocbench/impls/main.py` instead.

Install (Linux x86_64 + CUDA 12; the lock only resolves for that platform):

```bash
cd external/rlft-bench
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11
```
