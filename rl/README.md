# Rollout environment for the colored cube-stacking task

Batched simulator adapter used by all of our RL rollouts and the 816-episode color eval.

| File | What it is |
|---|---|
| `color_env.py` | `ColoredStackEnv`: N parallel OCBench `block-double-task2` worlds (MuJoCo Warp, via rlft-bench's `OCBenchAdapter` in `external/rlft-bench`) with per-world cube colors, prompts and the stacking rules of `diverse/color_rules.json`; executes action chunks with the eval protocol; sparse success reward (prompted cube on top) and a dense progress potential |
| `rollout.py` | `collect()`: runs one batch of episodes to the end with a policy and returns flat per-decision records (`Batch`) plus per-episode outcomes; return / GAE / reward-shaping helpers |
| `pi05_rl.py` | `Pi05RL`: the fine-tuned π0.5 (openpi, JAX) loaded in-process and batched: prefix encoding, ODE / SDE decoding, conversion to absolute joint targets |
| `../diverse/eval_colored.py` | the eval plan (seeds, color pairs incl. out-of-distribution colors) that `color_env.py` takes its OOD colors from |

## Protocol

- Start states: OCBench sampling boxes scaled 1.3x (the coverage of the diverse demos).
- Observations per world: `observation/front`, `observation/wrist` (128x128 RGB), `observation/state` (19-d proprio), `prompt` ("stack the {top} cube on top of the {bottom} cube").
- `env.step(chunk)` takes an `(N, H, 7)` chunk of absolute joint targets (6 arm + gripper) and executes its first 5 rows, each held 5 control steps; finished worlds hold their joints.
- An episode ends on a stack (reward 1 only if the prompted cube is on top) or after 2500 control steps.
- `env.phi` / `info["phi"]`: progress in [0, 1] = 0.4 * lift of the top cube (saturating at 5 cm) + 0.6 * lift * closeness over the bottom cube (fades in from 15 cm in xy).

## Usage

Set up the environment as in the top-level README (rlft-bench and lair-openpi submodules, `uv` venv). Rendering needs a working EGL (`MUJOCO_GL=egl`) on the GPU node.

```python
import sys; sys.path.insert(0, "rl")
import jax
from color_env import ColoredStackEnv
from pi05_rl import Pi05RL
from rollout import collect

env = ColoredStackEnv(num_envs=64)                    # max_steps=2500, rows_per_step=5, hold=5, coverage=1.3
obs = env.reset(seeds=None, pairs=None, top_idx=None)  # random seeds / training color pairs / cube order
obs, reward, done, info = env.step(chunk)              # chunk: (64, H, 7) absolute joint targets

pol = Pi05RL("<pi0.5 checkpoint dir, e.g. 14999 from adityx23/pi05-ocb-stack-diverse>")
batch = collect(env, pol, pol.state, jax.random.key(0), "ode")   # one batch of full episodes
print(batch.ep_success.mean())
```

Checkpoints: [adityx23/pi05-ocb-stack-diverse](https://huggingface.co/adityx23/pi05-ocb-stack-diverse) (public since 2026-12-08; steps 5000/10000/14999 with norm-stat assets).

## Training and comparing RL methods

| File | What it is |
|---|---|
| `color_methods.py` | The four methods, one interface (`collect`, `update`, `eval_kwargs`, `export`, resume): `dsrl` (frozen π0.5, SAC over the initial flow noise, critic on frozen PaliGemma features + proprio), `awbc` (iterative advantage-weighted BC of the action expert), `ppo` (flow-noise SDE policy gradient, GAE + value net), `grpo` (same SDE, group-relative episode advantages, no critic) |
| `color_rl.py` | CLI: `train --method ...` and `eval` on the 816-episode plan of `diverse/eval_colored.py` (results in its format, so `eval_colored.py summary` makes the tables) |
| `color_train.sbatch`, `color_eval.sbatch` | Slurm jobs for the two |
| `dsrl.py` | the latent SAC agent `dsrl` uses |

**1. The checkpoint.** It is public (no token needed; set `HF_TOKEN` only if it goes private again). `burst/setup.sbatch` already downloads it; otherwise run this once, on a login node:
```bash
source config.sh
$RLFT_ROOT/.venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('adityx23/pi05-ocb-stack-diverse', revision='bedadc01bb2997ce7fb124039a5854e7f96416f3',
                  allow_patterns=['14999/**'], local_dir='$RLFT_ROOT/runs/diverse/hf')"
```
The revision is the one `diverse/record_red_blue.py` on branch `ma9911` uses.
For a different checkpoint, pass `CK=<dir>` to the jobs.

**2. Baseline.** Evaluate the checkpoint itself, as 4 shards:
```bash
./submit.sh --array=0-3 --export=ALL,NAME=base rl/color_eval.sbatch
```

**3. Smoke-test each method** (about 1 h, 8 worlds, 2 iterations), then **train**. Resubmitting resumes.
```bash
for M in dsrl awbc ppo grpo; do
  ./submit.sh --time=02:00:00 --export=ALL,METHOD=$M,TAG=smoke,ARGS="--num-envs 8 --group 4 --iters 2 --eval-every 1" rl/color_train.sbatch
done
for M in dsrl awbc ppo grpo; do ./submit.sh --export=ALL,METHOD=$M rl/color_train.sbatch; done
```
Progress for each run goes to `runs/color_rl/<method>/`:
* `train.jsonl`: batch success, losses, time.
* `eval.jsonl`: fixed 32 training-pair episodes every 10 iterations.

**4. Evaluate each method on the same 816 episodes and compare:**
```bash
for M in awbc ppo grpo; do
  ./submit.sh --array=0-3 --export=ALL,NAME=$M,PARAMS=$RLFT_ROOT/runs/color_rl/$M/policy_latest.pkl rl/color_eval.sbatch
done
./submit.sh --array=0-3 --export=ALL,NAME=dsrl,AGENT=$RLFT_ROOT/runs/color_rl/dsrl/policy_latest.pkl rl/color_eval.sbatch
$RLFT_ROOT/.venv/bin/python $PROJ/diverse/eval_colored.py summary $RLFT_ROOT/runs/color_eval   # SUMMARY.md
```
The summary gives success for each group (`id`, `swap`, `never`, `ood`), plus a success table for each color pair. For the learning curves, use the `env_steps`/`it` columns of each `train.jsonl`.

**Notes:**
* The defaults are first guesses. Nothing has been run with the real checkpoint yet. Tune these first:
  * `--sde-a`: SDE exploration noise for `ppo` and `grpo`.
  * `--lr`: action-expert learning rate, default 1e-5.
  * `--beta-kl` (default 0.05) and `--actor-warmup`: `dsrl`.
  * `--beta`: `awbc`.
  * `--shaping`: progress-potential shaping. 0 means sparse reward.
* Only the action expert trains (`pi05_rl.TRAINABLE`); PaliGemma stays frozen. Exported policies hold only the action expert (`policy_*.pkl`), so evaluation always needs the base checkpoint as well.
* Log-probs and BC losses cover only the chunk rows that are executed (`--replan`, default 5).
* The evaluated policy is the deterministic one:
  * ODE decoding from N(0, I) for `awbc`, `ppo` and `grpo`;
  * the actor's mean noise for `dsrl`.

**On NYU Burst** use `burst/submit.sh` in place of `./submit.sh` (same arguments). It removes the Torch-only `#SBATCH` lines (account, `a100|h100` constraint, 16 CPUs / 128 GB), then submits to `GPU_PARTITION` (default `c12m85-a100-1`) or `CPU_PARTITION` (default `n2c48m24`) under `$ACCOUNT`. First run `burst/setup.sbatch` once: it builds the venv and downloads the tokenizer and checkpoint (no `HF_TOKEN` needed while the repo is public).

**DSRL details.** The default `--dsrl-mode kl` follows the DSRL that worked on branch `RL_all_AP` (its `rl/dsrl.py` v2; a tanh-SAC v1 collapsed):
* The actor's output layers start at zero, so the untrained actor gives N(0, I) noise, the same as the base. The noise is clipped to [-3, 3].
* A KL penalty to N(0, I) (`--beta-kl`) replaces the SAC entropy bonus.
* The critic trains alone first: `--warmup-iters` iterations with no updates (observation statistics), then `--actor-warmup` iterations of critic-only updates.
* Evaluation samples the actor's noise, like the base. Add `--agent-mean` to use the actor's mean instead.
* `--dsrl-mode sac` is the old tanh-SAC.

Dense-reward DSRL (`--shaping 0.5`: potential-based progress shaping) against a matched sparse control (`--shaping 0`):
```bash
burst/submit.sh --time=14:00:00 --export=ALL,METHOD=dsrl,TAG=dense05,ARGS="--shaping 0.5 --iters 150" rl/color_train.sbatch
burst/submit.sh --time=14:00:00 --export=ALL,METHOD=dsrl,TAG=sparse,ARGS="--shaping 0 --iters 150" rl/color_train.sbatch
```

**Residual PPO over ACT-120k** (Mudit's method from branch `ma9911`, with the same reward options and its own
Burst jobs): see [act_residual/README.md](act_residual/README.md).

**Reward variants** (`color_rl.py train` flags; all off by default, which is the sparse success reward; `rl/color_methods.rewards`):

| Flag | Term | Effect |
|---|---|---|
| `--shaping c` | + c (γ φ' − φ), φ = progress (lift the prompted cube, carry it over the bottom one) | Potential-based: earlier learning signal; the best policy is unchanged |
| `--wrong-penalty p` | − p when the episode ends in a wrong-order stack | Targets wrong-cube failures (13% of base failures) |
| `--time-penalty k` | − k every decision | Favors finishing sooner (15% of base failures were too slow) |
| `--milestone m` | + m the first time the cube is lifted (φ ≥ 0.4), and again once it is over the bottom cube (φ ≥ 0.9) | Not potential-based: can change what is optimal |

`dsrl`, `awbc` and `ppo` use every term. `grpo` scores whole episodes, so only `--shaping` and `--wrong-penalty` apply to it. Rewards differ between variants, so compare runs on success, not reward. One run per variant, each with its own `TAG`:
```bash
burst/submit.sh --time=14:00:00 --export=ALL,METHOD=dsrl,TAG=wrong1,ARGS="--wrong-penalty 1 --iters 150" rl/color_train.sbatch
```
