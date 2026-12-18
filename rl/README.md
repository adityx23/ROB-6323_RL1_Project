# Rollout environment for the colored cube-stacking task

## NYU Burst pilot with public dependencies

From the extracted project directory, run the commands below in order. The launcher
uses one A100, OpenPI at `215abfb`, public OCBench 1.0.2 and the diverse checkpoint
at step 14999. It loads only the VLA weights, normalization assets and dataset metadata.
The first run also installs the Linux dependencies and compiles the simulator.

```bash
bash burst_preflight.sh                         # three replans on a separate blue-on-red pilot seed
bash burst_preflight.sh eval --zero             # one full matched baseline and zero-correction pair
bash burst_preflight.sh train --updates 1       # four complete episodes, then one PPO update
bash burst_preflight.sh eval --group swap --limit 4
bash burst_preflight.sh eval --group never --limit 4
```

Check the preflight and zero comparison before training. The short preflight checks
timing and normalization. An unfinished episode has a null success result. Use
`--decisions 0` for a full pilot episode. Compare a fixed observation and noise
against the original fork if available to establish numerical agreement.

In a Burst submission shell, replace `bash` with `sbatch` to queue a job. The
launcher requests one hour by default. Use the logged inference, rendering,
collection and update times to size subsequent jobs. `--stage` prepares dependencies
and weights and exits. Logs go to `~/ocb-logs/public-JOBID.log`. The default run
directory is `/scratch/$USER/ocb-public/runs/residual-0` when SCRATCH is unset.
Use the same seed and episode count to resume from `latest.pt`. `--updates` sets
the total target. A job interrupted mid-update replays that update. Use distinct
`--seed` values for independent runs. Each completed evaluation pair has its own
JSON file. Repeating the command skips saved pairs for that update.

### Experimental choices

- The public backend converts absolute targets to OCBench's bounded joint deltas
  from current measurements every 20 ms. It executes five targets for 100 ms each
  before replanning. This conversion needs comparison with the original adapter.
- The frozen VLA receives the original text, two images and the 19 robot features.
  The public upstream π0.5 implementation with discrete state disabled uses the
  joint positions to restore absolute targets. Verify state conditioning against
  the training fork before claiming equivalent predictions.
- PPO receives the robot features, simulator poses (xyz and wxyz in top/bottom
  order), separate nine-color one-hots, and the five proposed targets. The fixed
  vocabulary starts with red, blue, green, yellow and purple, then orange, cyan,
  pink and brown. Once every 0.5 s it adds one shared correction bounded by a
  quarter of each native per-tick limit (0.045 rad for joints 1–3, 0.09 rad for
  joints 4–6, and 0.03 in normalized gripper units). Zero reproduces the proposal.
- PPO trains on the four reversed orders, using seeds starting at 1000000. The
  sparse reward is one for correct order. Both stack orders end the episode.
  Training adds potential shaping with coefficient 0.25 and discount 0.99,
  setting the terminal potential to zero at a stack or the 2500-tick horizon.
- Evaluation uses the published seeds starting at 20000 with matched VLA noise,
  scene and prompt. The groups are `id` (240 episodes), `swap` (80), `never`
  (80) and `ood` (416 involving new colors). Use `--limit 0` for a whole group.
  Results label exposure to the VLA and to completed RL updates independently.
  Keep evaluation seeds out of training and reserve final comparisons for a
  fixed checkpoint.

## Original rollout environment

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

Checkpoints: [adityx23/pi05-ocb-stack-diverse](https://huggingface.co/adityx23/pi05-ocb-stack-diverse) (private; steps 5000/10000/14999 with norm-stat assets).
