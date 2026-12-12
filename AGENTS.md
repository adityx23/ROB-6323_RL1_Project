# AGENTS.md

Exact setup and run steps for this repo on the NYU Torch cluster, in the order we ran them. Everything below was run
through Slurm. Nothing heavy runs on a login node.

## 0. Layout and what is pinned

```
ROB-6323_RL1_Project/          this repo (job scripts, configs, notes); clone it on /scratch, not $HOME
  config.sh                    PROJ, RLFT_ROOT, LAIR_OPENPI, pinned commits, ACCOUNT  (source it first)
  submit.sh                    submit any job script the way we did (from RLFT_ROOT, env exported)
  torch-setup/  overnight/  ladder/
  maxwell/                     setup + training on the Maxwell cluster (8x RTX A6000), see section 4b
  external/rlft-bench          in-repo public stand-in for rlft-bench (see its README)          = RLFT_ROOT
  external/lair-openpi         Physical-Intelligence/openpi @ 215abfb + patches/openpi-lair-compat.patch = LAIR_OPENPI
  external/ocbench             seohongpark/ocbench @ ab6a2c2 (ocbench 1.0.2)                    = OCBENCH
  external/patches/            openpi-lair-compat.patch (train-time RTC, RTC-prefix inference, norm_stats.ensure)
```

* **Public dependencies.** The original private repos (`adityx23/rlft-bench` @ ee7968d, `adityx23/lair-openpi`
  @ 82dd427) are not accessible. They are replaced by public openpi + a small patch, public OCBench, and an in-repo
  `rlft_bench` package that re-implements the API this repo imports (`OCBenchAdapter`, `load_ocb`, `JointSpace`,
  `regenerate`, `scripts/gen_data.py regen|download`). `torch-setup/prepare_deps.sh` checks the commits and applies
  the patch; `setup.sbatch` and `maxwell/setup.sh` run it. Differences from the originals that can matter:
  * The 19-d proprio of exported demos is recomputed from stored qpos/qvel on the CPU model; the gripper-contact
    dim (index 18) is approximate. Data regenerated with this stand-in is not bit-identical to the original parts.
  * rlft-bench's Hydra RL stack is not reproduced (section 6).
  * The published checkpoints (HF `adityx23/pi05-ocb-stack-*`) load with the patched openpi: the patch adds no
    parameters.
* rlft-bench's `pyproject.toml` installs `../lair-openpi` and `../ocbench` (editable), so the checkouts must be
  siblings.
* Data, caches, venvs, runs and logs all live **inside `RLFT_ROOT`** (`data/`, `cache/`, `environments/`, `.venv/`,
  `runs/`, `logs/`, `tmp/`). The full pipeline needs about 300 GB and a few hundred thousand files.
* Pinned software, all checked by `torch-setup/check_env.sh`:
  * **rlft-bench venv:** uv 0.9.5, CPython 3.11.14 (uv-managed), `uv sync --frozen` from rlft-bench's `uv.lock`.
    Key packages: jax 0.5.3, torch 2.7.1+cu128, mujoco 3.17.0, mujoco-warp 3.17.0, numpy<2 (same pins as the
    original venv, `torch-setup/rlft_venv_freeze.txt`, kept for the record). The first `check_env.sh` run records
    the public-deps venv in `torch-setup/rlft_venv_freeze.public.txt`; commit it, later installs must match it.
  * **Weights:** `gs://openpi-assets/checkpoints/pi05_base/params` (12 GB) and the PaliGemma tokenizer, both
    stored in `$RLFT_ROOT/cache/openpi`.
* Slurm accounts: `torch_pr_50_tandon_priority` for jobs and `torch_pr_50_general` for setup. To use a different
  account, `export ACCOUNT=<yours>` before calling `submit.sh`.

## 1. Clone

```bash
cd /scratch/$USER
git clone https://github.com/adityx23/ROB-6323_RL1_Project.git
cd ROB-6323_RL1_Project
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init external/lair-openpi external/ocbench
source config.sh
bash torch-setup/prepare_deps.sh   # checks commits, applies external/patches/openpi-lair-compat.patch
```
Do not run `git submodule update --init --recursive`: openpi's own submodules (`third_party/aloha`,
`third_party/libero`) are not used here. We only use OCBench.

## 2. Environments (CPU jobs)

```bash
source config.sh
./submit.sh torch-setup/setup.sbatch            # uv 0.9.5 bootstrap -> Python 3.11 -> uv sync --frozen (~10 min)
./submit.sh torch-setup/prefetch_weights.sbatch # pi05_base params + PaliGemma tokenizer -> cache/openpi
bash torch-setup/check_env.sh                   # IDENTICAL (after the first run), expected commits, patch applied
```
* `setup.sbatch` refuses to run if `.venv` already exists, if the checkouts are at different commits, or if
  lair-openpi / ocbench are not the siblings `../lair-openpi` / `../ocbench`. It never edits `uv.lock`.
* Never run an unfrozen `uv sync`, `uv lock` or `pip install` in the rlft-bench venv: jax, flax, numpy<2 and
  pyarrow have to match lair-openpi.
* All later Python runs inside jobs go through `torch-setup/run.sh` (for rlft-bench code) or `$PY` from
  `overnight/env.sh`. Both use `$RLFT_ROOT/.venv`.

## 3. OCBench cube stacking data (block-double-task2)

```bash
# 200-demo set first (parts p000-p003, seeds 1-4; 110 episodes per part, ~85% success), no export
./submit.sh --export=ALL,PARTS='0 1',NOEXPORT=1 overnight/regen_ocb.sbatch
./submit.sh --export=ALL,PARTS='2 3',NOEXPORT=1 overnight/regen_ocb.sbatch
# 3k set: parts p004-p033 (seeds 5-34), 2 parts per array task; skips parts that already exist
./submit.sh --array=0-14%2 --constraint=l40s ladder/regen_3k.sbatch
# LeRobot export: 3000 successful demos -> cache/huggingface/lerobot/local/ocb_stack_3k (CPU, ~6 h)
./submit.sh ladder/export_3k.sbatch
```
Output: `data/ocbench/regen/visual-block-double-task2-v0/i5/train-p000..p033.npz`. That's 3,740 episodes,
3,256 of them successful, 67 GB. The `ocb_stack_3k` export is 3,000 episodes, 835,556 frames at 10 fps, 15 GB.
* Run the regen on **L40S** (`--constraint=l40s`): about 13 min per task, versus about 40 min on H100. Node `gh003`
  crashed in EGL rendering (`Fatal Python error: Aborted`). Torch rejects `--exclude`; report bad nodes to
  hpc@nyu.edu.
* `export_3k.sbatch` runs on a CPU node. `export_3k.py` switches MuJoCo to `glfw` because CPU nodes have no EGL.
  It first checks itself bit-for-bit against the 200-demo `ocb_stack` export when that export exists.
* The 200-demo `local/ocb_stack` export (overnight run) is `overnight/export_ocb.sbatch`. It needs a GPU node.

## 4. π0.5 checkpoint ladder (ladder/)

Config: `ladder/pi05_ladder.py`, built on `overnight/ovn_pi05.py`. That file starts from openpi's `pi05_libero`
TrainConfig only for the `pi05_base` weights and defaults, and replaces its data config with OCBench's.
* Data and model: `local/ocb_stack_3k`, π0.5 from `pi05_base`, action chunk 30, train-time RTC (delay
  ~ U[0, 15)), continuous state.
* Optimization: batch 128, 30k steps, AdamW, lr 5e-5 cosine to 5e-6 (500 warmup), grad clip 1.0, EMA 0.999.
* Compute: two profiles in `pi05_ladder.py`, picked with `LDR_CLUSTER`. Model, data and optimization are
  identical; only the GPU layout differs (batch stays 128):

  | `LDR_CLUSTER` | Cluster | GPUs | FSDP | Per GPU | Job script |
  |---|---|---|---|---|---|
  | `hpc` (default) | NYU Torch | 4x A100/H100 80 GB | 4 | 32 | `ladder/train_ladder.sbatch` |
  | `maxwell` | Maxwell | 8x RTX A6000 48 GB | 8 | 16 | `maxwell/train_ladder.sh` |
* Checkpoints: saved every 2500 steps. Kept: 5k, 10k, 15k, 20k, 25k, 29999 (`ladder/ladder_steps.txt`). For
  each kept step, `prune_ckpts.sh` deletes the optimizer state and keeps params + assets, except for the newest
  checkpoint.

```bash
J=$(./submit.sh --parsable ladder/norm_ladder.sbatch)                                   # norm stats, CPU
T=$(./submit.sh --parsable --dependency=afterok:$J ladder/train_ladder.sbatch)          # 24 h limit, resumes
F1=$(./submit.sh --parsable --dependency=afterany:$T ladder/train_ladder.sbatch)        # resume 1
F2=$(./submit.sh --parsable --dependency=afterany:$F1 ladder/train_ladder.sbatch)       # resume 2
./submit.sh --dependency=afterany:$F2 ladder/upload.sbatch  # public HF upload, needs ~/.config/ldr-hf/token (mode 600)
```
* `train_ladder.sbatch` handles the chain itself:
  * If training crashes, it cancels the queued resume and upload jobs.
  * If it hits the 24 h limit, the next resume job continues from the newest checkpoint.
  * Once step 29999 is saved, it cancels the leftover resume jobs, so the upload starts right away.
* `smoke_ladder.sbatch` (60 steps, then an inference check) is optional. We skipped it to avoid a second 4-GPU queue
  wait.
* Training data on HF: `./submit.sh ladder/upload_data.sbatch` uploads `local/ocb_stack_3k` plus the norm stats to
  the private dataset repo https://huggingface.co/datasets/adityx23/ocb-stack-3k. Maxwell downloads from there.
* Outputs: `runs/ladder/checkpoints/pi05_ocbs3k/run/<step>/` and `runs/ladder/assets/` (norm stats). The
  checkpoints are uploaded to https://huggingface.co/adityx23/pi05-ocb-stack-ladder.
* Never hold a GPU for CPU-only work (norm stats, export, downloads). Root has cancelled such jobs after about
  2 h.
* To resubmit `train_ladder.sbatch`, just submit it again: it resumes from the newest checkpoint.
* `eval_ladder.sbatch` and `eval_watcher.slurm` were written for the 10-step, non-RTC policy (the overnight eval
  protocol: replan every 5 rows, each row held 5 control steps, 200 seeds 12345..12544). They are **not yet
  adapted** to the H=30 RTC ladder; use `rl/eval.sbatch` (section 6b).

## 4b. π0.5 checkpoint ladder on Maxwell (maxwell/)

Maxwell can't submit to Torch or read its `/scratch`, so the data comes from Hugging Face and the environment is
rebuilt from the same lockfile.
```bash
git clone https://github.com/adityx23/ROB-6323_RL1_Project.git && cd ROB-6323_RL1_Project
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init external/lair-openpi external/ocbench
source config.sh
export HF_TOKEN=<token with read access to adityx23/ocb-stack-3k>    # or: hf auth login
bash maxwell/setup.sh      # uv 0.9.5 -> uv sync --frozen -> check_env; data + norm stats from HF; pi05_base + tokenizer
nohup bash maxwell/train_ladder.sh > $RLFT_ROOT/logs/ldr-maxwell.log 2>&1 &      # or via sbatch, see the script header
```
* `setup.sh` needs internet, git, `python3` with pip, and ~45 GB free in `RLFT_ROOT`:
  * venv ~10 GB, data 15 GB, weights 12 GB.
  * Every step is skipped when its output exists, so rerun it after an interrupted download.
  * `check_env.sh` must print `IDENTICAL`.
* `train_ladder.sh` sets `LDR_CLUSTER=maxwell`:
  * It refuses to start unless JAX sees 8 GPUs (or `LDR_FSDP` set to a divisor) and the norm stats are in place.
  * It logs GPU utilization every 30 s to `logs/ldr-maxwell-gpu.csv`.
  * Rerun it to resume from the newest checkpoint.
* The outputs use the same paths and checkpoint ladder as on Torch: `runs/ladder/checkpoints/pi05_ocbs3k/run/<step>/`.
  `ladder/upload_hf.py` uploads them the same way (`HF_TOKEN` set, `$RLFT_ROOT/.venv/bin/python ladder/upload_hf.py`).
* If the loader can't keep the GPUs busy (low `utilization.gpu`), raise `LDR_WORKERS` (default 16) if the node has
  the cores.

## 5. Overnight run (overnight/, 200 OCBench demos; see overnight/STATUS.md)

```bash
./submit.sh overnight/export_ocb.sbatch                                                  # local/ocb_stack (GPU)
./submit.sh --export=ALL,NAME=pi05_ocbs overnight/train_pi05.sbatch
./submit.sh --export=ALL,POLICY=pi05,BENCH=ocbs overnight/eval.sbatch                    # or POLICY=act
./submit.sh --export=ALL,BENCH=ocbs overnight/train_act.sbatch
./submit.sh overnight/gallery.sbatch
```
Results (`overnight/RESULTS.txt`):

| Policy | OCBench stacking |
|---|---|
| π0.5 | 66% |
| ACT | 0% |

## 6. rlft-bench RL (torch-setup/)

**Not available with the public dependencies.** `train_base.sbatch`, `train_rl.sbatch`, `submit_bases.sh` and
`test_binary_advc.sbatch` ran the private rlft-bench's Hydra stack (`scripts/train_base.py`, `scripts/train_rl.py`,
`tests/`), which is not reproduced. `download_data.sbatch` still works (`scripts/gen_data.py download`). For
flow-BC / binary-AdvC baselines on OCBench use OCBench's reference implementations, `external/ocbench/impls/main.py`
(see `external/ocbench/impls/commands.sh`).

## 6b. RL on the ladder: DSRL steering + H=30 eval (rl/)

The π0.5 weights stay frozen. DSRL trains a small SAC actor that picks the flow's starting noise; `rl/eval.sbatch`
is also the H=30 RTC ladder eval that `eval_ladder.sbatch` lacks (in-process, batched, no websocket server).
```bash
./submit.sh --array=0-5 rl/eval.sbatch                                       # base success per ladder step
./submit.sh --export=ALL,STEP=15000 rl/dsrl.sbatch                           # -> runs/dsrl/s15000 (resubmit resumes)
./submit.sh --export=ALL,STEP=15000,AGENT=$RLFT_ROOT/runs/dsrl/s15000/agent_latest.pkl,NAME=dsrl_s15000 rl/eval.sbatch
```
* `rl/steer_env.py`: `BatchedPi05` (one `sample_actions` call for all worlds, caller's noise) and `SteeredStacking`.
  One decision = one H=30 chunk, first 5 rows executed, each held 5 control steps (the overnight protocol). Reward 1
  on success. No RTC prefix at inference.
* `rl/dsrl.py`: latent SAC. Latent = the first 7 noise dims of every chunk row (210 dims), `noise_scale * tanh`;
  padding dims stay N(0, 1). The actor and critic see OCBench's privileged state vector (sim-only, asymmetric).
* `rl/run_dsrl.py train`:
  * 50 worlds per round, 10 warm-up rounds with untrained-actor latents, then 1 update per transition.
  * Eval every 25 rounds on 100 eval seeds.
  * Logs: `train.jsonl`, `eval.jsonl`, `agent_r*.pkl`.
  * Tuning flags: `--noise-scale`, `--utd`, `--replan`, `--hidden`. Pass them with `ARGS="..."` and `TAG=` per run.
* Eval writes overnight-format rows to `runs/rl_eval/results.jsonl` (`NAME` is the policy name).
* Tested locally only with stand-ins:
  * dummy π0.5: batched output equals per-world `Policy.infer`;
  * replayed demos: rewards, terminations, time limit, train → eval → resume;
  * toy bandit: the agent learns.
  Not yet run with a real checkpoint, so throughput and good hyperparameters are unknown.

## 6c. RL methods on the colored-prompt π0.5 (rl/color_*)

Four methods use one trainer and one evaluator: DSRL, AWBC, PPO and GRPO (flow-noise policy gradients). They run on
`main`'s `ColoredStackEnv`, `Pi05RL` and `collect()`, with the diverse checkpoint (`adityx23/pi05-ocb-stack-diverse`,
private). Every method is scored on the 816-episode `diverse/eval_colored.py` plan (`id`, `swap`, `never`, `ood`).
The steps are in [rl/README.md](rl/README.md), "Training and comparing RL methods".

## 7. Using the original checkouts

Our runs used `RLFT_ROOT=/scratch/aap9348/rlft-bench` and `LAIR_OPENPI=/scratch/aap9348/lair-openpi` (the private
repos, at ee7968d / 82dd427). With access to them: `export RLFT_ROOT=/scratch/aap9348/rlft-bench; source config.sh`,
and skip `prepare_deps.sh` (it checks the public commits).
The `*.md` status notes in `torch-setup/` and `overnight/` are historical records and keep those absolute paths.
