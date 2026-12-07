# RL on the diverse π0.5 cube-stacking expert

Base: π0.5 fine-tuned on the 1k colored demos, checkpoint 14999
(`$RLFT_ROOT/runs/diverse/checkpoints/pi05_ocbdiv1k/run/14999`). It reaches 52% on the 12 training color pairs
at the standard 2500-step limit (`diverse/eval_colored.py`). Failures: 15% too slow, 13% wrong cube first,
12% no grasp, 7% no transport (`runs/diverse/eval_diag/FAILURES-pi05div_s14999.md`).

Decisions (user, 2026-11-27): the expert is this π0.5; PPO/GRPO train the **action expert only** (~300M params;
PaliGemma frozen); episodes keep the **2500-step** limit.

## Shared pieces

| File | What |
|---|---|
| `rl/pi05_rl.py` | `Pi05RL`: batched in-process π0.5. Frozen prefix pass → `Ctx(kv_cache, prefix_mask, feat)`. `feat` is the mean-pooled prefix output (2048-d), the observation features for every critic/value. Velocity / ODE decode / SDE decode with per-step log-probs / flow-matching loss as pure jitted functions of the model state. Trainable split = action expert (`llm…_1`) + action/time projections. |
| `rl/color_env.py` | `ColoredStackEnv`: N parallel OCBench worlds with per-world colors and prompts, same coverage and colors as the demos. One step = one policy decision = the first C=5 rows of the 30-row chunk, each row held 5 control steps (the eval protocol), so ≤100 decisions per episode. Sparse reward 1 when the prompted cube ends on top; episode ends at that stack or at 2500 control steps. |
| `rl/test_foundation.py` | Checks batched decode == stock `Policy.infer`, SDE log-prob consistency, gradients through the action expert only, and one rollout batch (success, timing). |

Evaluation of every method: the 816-episode color eval (`diverse/eval_colored.py`) on exported checkpoints, plus
an in-loop eval on fixed seeds (training pairs) every few iterations.

## Methods

**DSRL (noise-space SAC; base frozen).** A small actor maps (feat, proprio) to the initial noise of the 7 used
action dims (30×7, tanh box b); the frozen base decodes it with the deterministic ODE. Ensemble Q on
(feat, proprio, noise), SAC with entropy tuning, per-decision discount, off-policy replay of features (no images).
Cheapest method: no gradients through π0.5. Variants as in rlft-bench (`noise_param`, `box`, DSRL-NA later).

**Iterative AWBC (advantage-weighted flow BC).** Rounds of: collect episodes with the current policy (its own
initial-noise stochasticity) → fit V(feat, proprio) on discounted Monte Carlo returns → advantage A = G − V →
weighted flow-matching loss with w = min(exp(A/β), w_max) on the sampled chunks (model space), optionally mixed
with the original demos → next round from the updated policy. β → 0 gives filtered BC (successes only).

**PPO on the flow policy.** Rollouts with the SDE sampler: every Euler step is Gaussian
x_{k+1} ~ N(x_k + dt·v, σ_k²) on the used dims (flow-noise, as in ReinFlow / π_RL), so each decision has a
tractable log-prob. Value head on (feat, proprio), GAE over decisions (γ=0.99, λ=0.95), clipped ratio per
denoising step, action expert + value trained, a few epochs per batch.

**GRPO on the flow policy.** Same SDE log-probs, no critic: each batch is B start states × G replicas with the
same seed and colors; advantage = success normalized within the group; clipped per-step ratio (Flow-GRPO
style); optional KL to the starting policy.

## Order of work
1. Foundation test on a GPU (decode parity, log-probs, gradients, rollout speed).
2. GRPO (smallest learner given the shared SDE), then PPO (adds the value head + GAE).
3. Iterative AWBC (reuses rollouts + value fitting + `bc_loss`).
4. DSRL (separate off-policy loop; base frozen).
5. Checkpoint export to the openpi format so `diverse/eval_colored.py` evaluates every method the same way.
