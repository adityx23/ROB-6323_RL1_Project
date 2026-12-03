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

Checkpoints: [adityx23/pi05-ocb-stack-diverse](https://huggingface.co/adityx23/pi05-ocb-stack-diverse) (private; steps 5000/10000/14999 with norm-stat assets).
