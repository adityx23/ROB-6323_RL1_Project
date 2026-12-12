# Architecture

This repo:
1. generates OCBench cube-stacking demos;
2. fine-tunes π0.5 (and trains ACT) on them;
3. evaluates the policies in simulation;
4. runs RL on top of the frozen policies.

The commands are in [AGENTS.md](AGENTS.md); the working rules for agents are in [CLAUDE.md](CLAUDE.md).

## Layout and dependencies

```
config.sh                 PROJ, RLFT_ROOT, LAIR_OPENPI, OCBENCH, pinned commits, ACCOUNT (every script sources it)
submit.sh                 sbatch wrapper for NYU Torch (runs from RLFT_ROOT, env exported)
burst/                    the same for NYU Burst: submit.sh rewrites #SBATCH resources; setup.sbatch one-time setup
torch-setup/              venv setup (uv sync --frozen), weight prefetch, prepare_deps.sh, check_env.sh
external/
  rlft-bench/             RLFT_ROOT: in-repo stand-in for the private rlft-bench (OCBenchAdapter, load_ocb,
                          JointSpace, regenerate). Also holds the venv, data, caches, runs and logs at run time.
  lair-openpi/            Physical-Intelligence/openpi @ 215abfb + patches/openpi-lair-compat.patch
  ocbench/                seohongpark/ocbench @ ab6a2c2 (MuJoCo Warp cube stacking, block-double-task2)
  patches/                openpi patch: train-time RTC, RTC-prefix inference, norm_stats.ensure
overnight/                first run: 200 demos -> pi0.5 and ACT, websocket policy server + eval client
ladder/                   pi0.5 checkpoint ladder on 3k demos (H=30 chunks, RTC), Torch or Maxwell
maxwell/                  ladder training on the Maxwell cluster
diverse/                  colored-cube task: demo generation, LeRobot export, pi0.5 fine-tune, 816-episode eval plan
rl/                       RL on frozen policies (pi0.5 color methods, DSRL on the ladder, residual PPO on ACT)
```

- There is one Python environment: `$RLFT_ROOT/.venv`, from `external/rlft-bench/uv.lock`. It holds jax 0.5.3,
  torch 2.7.1+cu128, mujoco / mujoco-warp 3.17.0, numpy<2 and LeRobot @ 0cf8648 (for ACT).
- rlft-bench's `pyproject.toml` installs `../lair-openpi` and `../ocbench` in editable mode, which is why the three
  checkouts must sit next to each other.
- Jobs reach the environment through `overnight/env.sh` (`$PY`) or `torch-setup/run.sh`.

## Pipeline

```
OCBench generator ──> demos (.npz) ──> LeRobot v2.1 dataset ──> pi0.5 fine-tune (openpi, JAX) ──> checkpoints (HF)
 (overnight/, ladder/,                (export_*.py)               (ovn_pi05 / pi05_ladder /           │
  diverse/gen_colored.py)                                          pi05_diverse configs)              │
                                                                  ACT (overnight/act_train.py) ───────┤
                                                                                                      v
                                     evaluation: OCBench rollouts (overnight/ocb_eval.py via websocket,
                                     rl/eval.sbatch and diverse/eval_colored.py plan in-process, batched)
                                                                                                      │
                                                                                                      v
                                     RL on frozen policies (rl/) ──> steered / residual policies ──> same eval
```

## The colored-cube task (diverse/)

- **Demos:** `gen_colored.py` regenerates block-double-task2 demos with:
  - 5 cube colors, with stacking rules from `color_rules.json`;
  - colored prompts ("stack the {top} cube on top of the {bottom} cube");
  - wider start states and some DART noise.
- **Fine-tune:** `export_diverse.py` writes `local/ocb_diverse_1k`, and `pi05_diverse.py` fine-tunes π0.5 on it.
  The checkpoints are `adityx23/pi05-ocb-stack-diverse`, steps 5k/10k/14999.
- **Eval plan:** `eval_colored.py` defines 816 episodes in four groups:
  - `id`: training color pairs;
  - `swap`: reversed order;
  - `never`: pairs never seen;
  - `ood`: unseen colors.

  The rows go to `results.jsonl`. `eval_colored.py summary DIR` writes `SUMMARY.md`.

## RL (rl/)

There are three tracks. In every one the base policy stays frozen.

### 1. Color RL methods on the diverse π0.5 (`rl/color_*`)

| File | Role |
|---|---|
| `color_env.py` | `ColoredStackEnv`: N batched MJWarp worlds through rlft-bench's `OCBenchAdapter`. It writes the chunk's absolute joint targets directly. One step runs the first 5 rows of the chunk, each held for 5 control steps. Success reward goes only to the prompted order; there is also a progress potential `phi`. |
| `pi05_rl.py` | `Pi05RL`: batched in-process π0.5 with ODE / SDE decoding and a caller-supplied initial noise |
| `rollout.py` | `collect()`, plus return / GAE / shaping helpers |
| `color_methods.py` | DSRL, AWBC, PPO and GRPO (flow-noise policy gradients), plus `rewards()` (shaping, wrong-order penalty, time penalty, milestone bonus) |
| `dsrl.py` | Latent SAC over the flow's starting noise. The `kl` mode keeps the actor close to N(0, I). |
| `color_rl.py` | Command line. `train` writes `train.jsonl`, `eval.jsonl` and `policy_latest.pkl`, and resumes from `resume.pkl`. `eval` runs the 816-episode plan. |
| `color_train.sbatch`, `color_eval.sbatch` | Job scripts. Variables: `METHOD`, `TAG`, `ARGS`; `NAME`, `PARAMS` or `AGENT`. Evaluation uses an array of 4 shards. |

### 2. DSRL on the ladder checkpoints

`steer_env.py`, `run_dsrl.py`, `dsrl.sbatch` and `eval.sbatch` run the uncolored overnight protocol: 200 seeds,
H=30 chunks.

### 3. Residual PPO on ACT-120k (`rl/act_residual/`)

This is Mudit's method, copied from `origin/ma9911` rather than merged.

| File | Role |
|---|---|
| `act_residual_ppo.py` | `FrozenACT120k` (LeRobot ACT; outputs 512-d features and a 10×7 chunk of absolute targets), `ResidualActorCritic` (bounded residual on the first 5 rows) and `ppo_update` |
| `color_env.py`, `upstream_ocbench.py` | The colored env on OCBench's own `BlockAdapter`. It turns targets into clipped relative actions, so motion is rate-limited. This differs from track 1's direct targets, so compare ACT and π0.5 results with care. |
| `train.py` | PPO training. Options: Mudit's reward or `--wrong-penalty` / `--time-penalty` / `--milestone` / `--bootstrap-timeouts`. Resumes from `latest.pt`. `SIGUSR1` makes it stop cleanly and write `residual_final.pt`. |
| `evaluate.py` | `run`: the 240 `id` episodes, with or without the residual (ACT only knows the 12 training prompts), in the `eval_colored` row format. `compare`: paired comparison with an exact McNemar test. |
| `fetch_act120k.sh` | Downloads the checkpoint from GitHub LFS (`mudit-adityaja/rob-gy-6323-policy-checkpoints`), checks its sha256 and prefetches ResNet-18 |

## Running on NYU Burst

Burst is the target cluster for the final runs. Its job graph runs in dependency order:

```
burst/setup.sbatch (CPU)
  - prepare_deps (commits + openpi patch)
  - uv sync --frozen
  - tokenizer + pi0.5 diverse 14999 from HF
  - "PASS: imports"
    │
    ├─> rl/act_residual/fetch_act120k.sh
    │     - ACT-120k from GitHub LFS (sha256 checked)
    │     - ResNet-18
    │     - load test
    │       │
    │       ├─> act_residual/train.sbatch, TAG = orig | wrong1 | boot
    │       │     └─> act_residual/eval.sbatch (RESIDUAL = .../residual_final.pt)
    │       └─> act_residual/eval.sbatch, NAME=act120k (baseline)
    │
    ├─> rl/color_train.sbatch, METHOD=dsrl, TAG = dense05 | sparse
    │     └─> rl/color_eval.sbatch (AGENT = .../policy_latest.pkl)
    │
    └─> rl/color_eval.sbatch, NAME=base (baseline)

all evals ──> diverse/eval_colored.py summary, and evaluate.py compare (McNemar)
```

- **Submitting:** every job goes through `burst/submit.sh`. It copies the script to `$RLFT_ROOT/tmp/burst/`,
  removes Torch's `#SBATCH` resource lines, and adds the account plus Burst's fixed node types:
  - GPU: `c12m85-a100-1`, 1x A100 40 GB, 12 CPUs, 80 GB;
  - CPU: `n2c48m24`.
- **Eval jobs** are arrays of 4 shards, sharded by episode % 4. All of them append to one `runs/color_eval/results.jsonl`.
- **Line endings:** the code has to reach Burst with LF endings and the exec bits intact (see CLAUDE.md, "Line endings").
  The laptop's working tree is CRLF.

## Where outputs go

Everything lives under `$RLFT_ROOT`:

| Path | Contents |
|---|---|
| `data/` | demos |
| `cache/` | openpi weights, LeRobot datasets, torch hub |
| `runs/diverse/hf/<step>` | π0.5 checkpoints |
| `runs/act/act_diverse_120k` | ACT checkpoint |
| `runs/color_rl/<method>-<tag>/` | color RL runs |
| `runs/act_residual/<tag>/` | residual PPO runs |
| `runs/color_eval/` | `results.jsonl` and `SUMMARY.md` for every policy |
| `logs/` | Slurm logs (`%x-%j.out/.err`) |
