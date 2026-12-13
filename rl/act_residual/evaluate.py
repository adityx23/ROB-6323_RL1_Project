"""Evaluate ACT-120k with and without a PPO residual on the `id` episodes of diverse/eval_colored.py's plan.

ACT knows only its 12 training prompts (one-hot task input), so only the `id` group applies: 12 trained pairs x 20
= 240 episodes, with the same seeds, pairs and cube order as the `id` rows of the pi0.5 / DSRL color eval. Episodes
run batched in rl/act_residual/color_env.py (upstream OCBench adapter, as the residual is trained). Rows go to
OUT/results.jsonl in eval_colored's format, so `diverse/eval_colored.py summary OUT` tables them next to the other
policies. Episodes already in results.jsonl for the same policy name are skipped (a rerun finishes a shard).

    python evaluate.py run --checkpoint ACT_DIR --out OUT --name act120k [--shard k --nshards K]
    python evaluate.py run --checkpoint ACT_DIR --out OUT --name res_base --residual RUN/residual_final.pt
    python evaluate.py compare OUT act120k res_base      # paired: same episodes, exact McNemar test
    python evaluate.py grip OUT act120k act120k_snap05   # success, lift and grip diagnostics per policy

Inference-time options (no retraining; each also works with --residual):
  --replan R            execute R chunk rows per ACT call (default 5)
  --ensemble            ACT temporal ensembling (Zhao et al. 2023): call ACT every row and execute the weighted mean
                        of every stored chunk's prediction for that row, weight exp(-m * i), i = 0 for the oldest
                        chunk (--ensemble-m, default 0.01); implies --replan 1
  --gripper-close T     once ACT's gripper target reaches T, command fully closed (1.0) and keep it closed until
  --gripper-open U      ACT's target falls below U (default U = T / 2). The simulator moves the gripper at most
                        0.12 per control step past its measured closure, so a target near the measured closure
                        squeezes with almost no force; a 1.0 target squeezes as the scripted demos do.
  --regrasp             after the fingers close on nothing, force the gripper open for --regrasp-rows chunk rows so
                        ACT can approach again (at most --regrasp-max times per episode; rl/act_residual/grasp_help.py)
  --assist              DIAGNOSTIC, uses the true cube poses: when ACT starts to close near a cube on the table, move
                        the gripper onto that cube with OCBench's IK and close it, then hand the arm back to ACT
                        (--assist-cube nearest: the cube ACT went for; top: the prompted top cube). Its success
                        rate is the ceiling for "if every grasp landed".
Every row also records env.diag (rl/act_residual/color_env.py DIAG_KEYS): largest gripper command, command in
contact, measured closure, pad force, cube lift and contact steps of the episode.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load_residual(path, device):
    import torch

    from act_residual_ppo import PPOConfig, ResidualActorCritic

    bundle = torch.load(path, map_location="cpu", weights_only=False)
    raw_cfg = dict(bundle["ppo_config"])
    raw_cfg["residual_scale"] = tuple(raw_cfg["residual_scale"])
    model = ResidualActorCritic(PPOConfig(**raw_cfg), device)
    model.load_state_dict(bundle["actor_critic"])
    return model.eval(), int(bundle.get("update", -1))


class GripperLatch:
    """Per-world gripper override with hysteresis: closed (1.0) from ACT target >= close until target < open_."""

    def __init__(self, close: float, open_: float):
        if not 0.0 <= open_ <= close <= 1.0:
            raise ValueError(f"need 0 <= --gripper-open ({open_}) <= --gripper-close ({close}) <= 1")
        self.close, self.open_ = close, open_
        self.closed = np.zeros(0, bool)

    def reset(self, n):
        self.closed = np.zeros(n, bool)

    def __call__(self, commanded, _measured):
        self.closed = np.where(commanded >= self.close, True, np.where(commanded < self.open_, False, self.closed))
        return np.where(self.closed, 1.0, commanded).astype(np.float32)


class TemporalEnsemble:
    """ACT temporal ensembling over a batch of worlds: add(chunks) each row, returns the (N, 1, 7) row to execute."""

    def __init__(self, n: int, horizon: int, m: float):
        self.n, self.h, self.m = n, horizon, m
        self.chunks = []  # oldest first, each (N, H, 7); entry j (from the end) predicts the current row at index j

    def add(self, chunks: np.ndarray) -> np.ndarray:
        self.chunks = (self.chunks + [chunks])[-self.h:]
        k = len(self.chunks)
        # chunk i (0 = oldest) was predicted k - 1 - i rows ago, so its row k - 1 - i is the current row
        preds = np.stack([c[:, k - 1 - i] for i, c in enumerate(self.chunks)])  # (k, N, 7)
        w = np.exp(-self.m * np.arange(k))[:, None, None]
        return ((preds * w).sum(0) / w.sum())[:, None, :].astype(np.float32)


def run_batch(env, base, model, eps, ensemble_m=None):
    """Run one batch of episodes to the end; returns the env's final info dict (success, stacked, length, ...)."""
    import torch

    from act_residual_ppo import apply_residual, make_actor_observation

    n = env.n
    padded = eps + [eps[0]] * (n - len(eps))
    obs = env.reset(seeds=np.array([e["seed"] for e in padded], np.uint32),
                    pairs=[(e["top_color"], e["bottom_color"]) for e in padded],
                    top_idx=np.array([e["top"] for e in padded]))
    ens = TemporalEnsemble(n, base.action_horizon, ensemble_m) if ensemble_m is not None else None
    info = None
    with torch.inference_mode():
        while obs is not None:
            features, chunks = base.predict(obs)
            if model is not None:
                states = torch.as_tensor(np.stack([o["observation/state"] for o in obs]), device=base.device)
                residual, _raw, _logp, _value = model.act(
                    make_actor_observation(features, states, chunks[:, 0, :7]), deterministic=True)
                chunks = apply_residual(chunks, residual, rows=env.C)
            chunks = chunks.cpu().numpy()
            obs, _reward, _done, info = env.step(ens.add(chunks) if ens is not None else chunks)
    return info


def cmd_run(a):
    import torch

    from act_residual_ppo import FrozenACT120k
    from color_env import ColoredStackEnv  # puts diverse/ on sys.path
    import eval_colored

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eps = [e for e in eval_colored.plan() if e["group"] == "id" and e["episode"] % a.nshards == a.shard]
    if a.limit:
        eps = eps[:: max(1, len(eps) // a.limit)][: a.limit]
    done = set()
    if (out / "results.jsonl").exists():
        for line in open(out / "results.jsonl"):
            r = json.loads(line)
            if r["policy"] == a.name:
                done.add(r["episode"])
    eps = [e for e in eps if e["episode"] not in done]
    print(f"{a.name}: {len(eps)} episodes to run (shard {a.shard}/{a.nshards}, {len(done)} already done)", flush=True)
    if not eps:
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = FrozenACT120k(a.checkpoint, device)
    model, upd = (None, None) if not a.residual else load_residual(a.residual, device)
    if model is not None:
        print(f"residual {a.residual} (update {upd})", flush=True)
    from color_env import DIAG_KEYS

    replan = 1 if a.ensemble else a.replan
    grip_open = a.gripper_open if a.gripper_open is not None else (a.gripper_close / 2 if a.gripper_close else None)
    env = ColoredStackEnv(num_envs=min(a.num_envs, len(eps)), coverage=1.3, max_steps=a.max_steps,
                          rows_per_step=replan, seed=0)
    if a.gripper_close is not None:
        env.gripper_filter = GripperLatch(a.gripper_close, grip_open)
    from grasp_help import AssistedGrasp, Regrasp

    if a.regrasp:
        env.row_filters.append(Regrasp(closed=a.regrasp_closed, rows=a.regrasp_rows, max_tries=a.regrasp_max))
    if a.assist:
        env.row_filters.append(AssistedGrasp(cube=a.assist_cube, trigger=a.assist_trigger, radius=a.assist_radius,
                                             max_assists=a.assist_max))
    grasp_cfg = dict(regrasp=dict(closed=a.regrasp_closed, rows=a.regrasp_rows, max=a.regrasp_max) if a.regrasp
                     else None,
                     assist=dict(cube=a.assist_cube, trigger=a.assist_trigger, radius=a.assist_radius,
                                 max=a.assist_max) if a.assist else None)
    print(f"inference: replan={replan} ensemble={a.ensemble_m if a.ensemble else None} "
          f"gripper_close={a.gripper_close} gripper_open={grip_open} {grasp_cfg}", flush=True)
    t0 = time.time()
    for i in range(0, len(eps), env.n):
        batch = eps[i:i + env.n]
        info = run_batch(env, base, model, batch, a.ensemble_m if a.ensemble else None)
        success, stacked, length = info["success"], info["stacked"], info["length"]
        with open(out / "results.jsonl", "a") as f:
            for w, e in enumerate(batch):
                f.write(json.dumps(dict(
                    policy=a.name, **{x: e[x] for x in ("episode", "group", "top_color", "bottom_color", "prompt",
                                                        "seed", "top")},
                    stacked=bool(stacked[w]), order_ok=bool(success[w]), success=bool(success[w]),
                    steps=int(length[w]), coverage=1.3, replan_rows=replan, max_steps=a.max_steps,
                    base_checkpoint=str(a.checkpoint), residual=str(a.residual) if a.residual else None,
                    residual_update=upd, ensemble_m=a.ensemble_m if a.ensemble else None,
                    gripper_close=a.gripper_close, gripper_open=grip_open, **grasp_cfg,
                    **{k: int(v[w]) for f in env.row_filters for k, v in f.stats.items()},
                    **{k: round(float(env.diag[k][w]), 4) for k in DIAG_KEYS})) + "\n")
        print(f"{a.name}: {i + len(batch)}/{len(eps)} episodes, batch success {np.mean(success[:len(batch)]):.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)


def cmd_compare(a):
    rows = [json.loads(line) for line in open(pathlib.Path(a.out) / "results.jsonl")]
    res = {name: {r["episode"]: bool(r["success"]) for r in rows if r["policy"] == name} for name in (a.a, a.b)}
    common = sorted(set(res[a.a]) & set(res[a.b]))
    if not common:
        sys.exit(f"no episodes evaluated for both {a.a} and {a.b}")
    sa = np.array([res[a.a][e] for e in common])
    sb = np.array([res[a.b][e] for e in common])
    only_a, only_b = int((sa & ~sb).sum()), int((~sa & sb).sum())
    k, m = min(only_a, only_b), only_a + only_b
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
    print(f"{len(common)} paired episodes")
    print(f"  {a.a}: {sa.mean():.1%} success   {a.b}: {sb.mean():.1%} success   difference {sb.mean() - sa.mean():+.1%}")
    print(f"  only {a.a} succeeds: {only_a}   only {a.b} succeeds: {only_b}   both: {int((sa & sb).sum())}")
    print(f"  exact McNemar two-sided p = {p:.3g}" + ("  (significant at 0.05)" if p < 0.05 else ""))


def cmd_grip(a):
    """Per policy: success, stacked, cube lifted >= 2 cm, and grip diagnostics (rows from runs with env.diag)."""
    rows = [json.loads(line) for line in open(pathlib.Path(a.out) / "results.jsonl")]
    cols = ("grip_cmd_max", "grip_cmd_contact_max", "grip_meas_max", "pad_force_max", "contact_steps",
            "grip_meas_lift", "regrasps", "assists", "assists_top", "assists_reached")
    print(f"| policy | episodes | success | stacked | lifted 2 cm | " + " | ".join(f"mean {c}" for c in cols) + " |")
    print("|---" * (5 + len(cols)) + "|")
    for name in a.names:
        rs = [r for r in rows if r["policy"] == name]
        if not rs:
            print(f"| {name} | 0 | | | | " + " | " * len(cols))
            continue
        mean = lambda k: np.mean([r[k] for r in rs]) if all(k in r for r in rs) else float("nan")
        held = [r["grip_meas_lift"] for r in rs if r.get("grip_meas_lift", 0) > 0]
        dists = [r["close_dist_mm"] for r in rs if r.get("close_dist_mm", -1) >= 0]
        lifted = np.mean([r["lift_max"] >= 0.02 for r in rs]) if all("lift_max" in r for r in rs) else float("nan")
        print(f"| {name} | {len(rs)} | {mean('success'):.1%} | {mean('stacked'):.1%} | {lifted:.1%} | "
              + " | ".join(f"{mean(c):.3g}" for c in cols) + " |")
        if held:
            print(f"|   {name}: closure while holding a lifted cube, median {np.median(held):.2f} "
                  f"(range {min(held):.2f}-{max(held):.2f}, {len(held)} episodes)")
        if dists:
            q = np.percentile(dists, [25, 50, 75])
            print(f"|   {name}: gripper-to-nearest-cube distance when ACT starts to close, mm: median {q[1]:.0f} "
                  f"(quartiles {q[0]:.0f}-{q[2]:.0f}), within 1 cm {np.mean(np.array(dists) <= 10):.0%}, "
                  f"{len(dists)} episodes")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--checkpoint", required=True, help="ACT-120k run dir (meta.json, progress.json, policy/)")
    r.add_argument("--residual", help="residual .pt from train.py (omit to evaluate ACT alone)")
    r.add_argument("--name", required=True, help="policy name in results.jsonl")
    r.add_argument("--out", required=True)
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshards", type=int, default=1)
    r.add_argument("--num-envs", type=int, default=30)
    r.add_argument("--max-steps", type=int, default=2500)
    r.add_argument("--replan", type=int, default=5, help="chunk rows executed per decision")
    r.add_argument("--limit", type=int, default=0, help="smoke test: only this many episodes of the shard")
    r.add_argument("--ensemble", action="store_true", help="ACT temporal ensembling (implies --replan 1)")
    r.add_argument("--ensemble-m", type=float, default=0.01, help="ensembling weight exp(-m * i), i = 0 oldest")
    r.add_argument("--gripper-close", type=float, help="ACT gripper target that latches the gripper fully closed")
    r.add_argument("--gripper-open", type=float, help="ACT gripper target that releases the latch (default close/2)")
    r.add_argument("--regrasp", action="store_true", help="reopen the gripper after it closes on nothing")
    r.add_argument("--regrasp-closed", type=float, default=0.45,
                   help="measured closure that counts as an empty close (a cube stops the fingers before it)")
    r.add_argument("--regrasp-rows", type=int, default=10, help="chunk rows to hold the gripper open")
    r.add_argument("--regrasp-max", type=int, default=3, help="re-grasps per episode")
    r.add_argument("--assist", action="store_true", help="DIAGNOSTIC: IK-assisted grasp with the true cube pose")
    r.add_argument("--assist-cube", choices=("nearest", "top"), default="nearest")
    r.add_argument("--assist-trigger", type=float, default=0.25, help="ACT gripper target that starts the assist")
    r.add_argument("--assist-radius", type=float, default=0.08, help="max xy distance gripper-cube to assist, m")
    r.add_argument("--assist-max", type=int, default=3, help="assisted grasps per episode")
    c = sp.add_parser("compare")
    c.add_argument("out")
    c.add_argument("a", help="policy name, e.g. the ACT-only baseline")
    c.add_argument("b", help="policy name, e.g. a residual")
    g = sp.add_parser("grip")
    g.add_argument("out")
    g.add_argument("names", nargs="+", help="policy names in OUT/results.jsonl")
    a = ap.parse_args()
    {"run": cmd_run, "compare": cmd_compare, "grip": cmd_grip}[a.cmd](a)


if __name__ == "__main__":
    main()
