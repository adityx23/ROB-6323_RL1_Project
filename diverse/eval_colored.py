"""Color-aware eval of a pi0.5 policy server on OCBench cube stacking (block-double-task2), diverse colored set.

Every episode paints the two cubes with a (top, bottom) color pair and prompts "stack the <top> cube on top of the
<bottom> cube" (the training prompt). It is scored three ways:
  stacked   OCBench success: either cube on the other (episode ends there, as in overnight/ocb_eval.py)
  order_ok  at that moment the prompted top cube is the higher one
  success   stacked AND order_ok (the number to report)

Groups (the full plan is deterministic; see plan()):
  id         the 12 (top, bottom) pairs the training data contains
  swap       the 4 fixed-order pairs reversed (blue on red, ...): known colors, order never shown
  never      the 4 ordered pairs of the never-together colors (red/green, blue/yellow): never in one scene
  ood        4 unseen colors (OOD_COLORS) paired with each other and with every training color, both orders
Which cube index gets the top color is random per episode. Start states use the training coverage (1.3x OCBench
default) unless --coverage says otherwise. Protocol as the overnight eval: each policy row is an absolute joint
target held 5 control steps, replan every --replan-rows rows, max_episode_steps (2500) control steps.

    python eval_colored.py plan                                       # print the plan
    python eval_colored.py run --policy NAME --port P --shard k --nshards K --out DIR
    python eval_colored.py summary DIR [--policy NAME]                # tables from DIR/results.jsonl
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import collections  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from gen_colored import load_rules  # noqa: E402

TASK = "block-double-task2"
HOLD = 5
SEED0 = 20000  # eval seeds SEED0 + episode index (training parts used root seeds 101..116)
OOD_COLORS = {"orange": [1.00, 0.50, 0.05], "cyan": [0.05, 0.80, 0.85], "pink": [1.00, 0.50, 0.75],
              "brown": [0.55, 0.33, 0.14]}
EPS = {"id": 20, "swap": 20, "never": 20, "ood": 8}  # episodes per ordered pair


def plan(eps=EPS):
    rules, id_pairs = load_rules()
    known = list(rules["colors"])
    swap = [(b, t) for t, b in rules["fixed"]]
    never = [tuple(p) for p in rules["never"]] + [tuple(p[::-1]) for p in rules["never"]]
    ood = [p for p in itertools.permutations(known + list(OOD_COLORS), 2)
           if p[0] in OOD_COLORS or p[1] in OOD_COLORS]
    rgb = dict(rules["colors"], **OOD_COLORS)
    eps_list = []
    for group, pairs in (("id", id_pairs), ("swap", swap), ("never", never), ("ood", ood)):
        for top, bot in pairs:
            for r in range(eps[group]):
                eps_list.append(dict(group=group, top_color=top, bottom_color=bot, rep=r,
                                     prompt=rules["prompt"].format(top=top, bottom=bot)))
    rng = np.random.default_rng(0)
    for i, e in enumerate(eps_list):
        e.update(episode=i, seed=SEED0 + i, top=int(rng.integers(2)))
        e["rgb"] = [rgb[e["top_color"]], rgb[e["bottom_color"]]][:: 1 if e["top"] == 0 else -1]
    return eps_list


def run(a, *, episodes=None, infer=None, upstream=False, observe_row=None, event_log=None):
    import cv2
    import imageio

    if upstream:
        from upstream_ocbench import BlockAdapter as OCBenchAdapter, scale_box as _scale_box
    else:
        from rlft_bench.data.regenerate import _scale_box
        from rlft_bench.envs.ocbench_adapter import OCBenchAdapter

    eps = [e for e in (plan() if episodes is None else episodes) if e["episode"] % a.nshards == a.shard]
    if a.limit:
        eps = eps[:: max(1, len(eps) // a.limit)][: a.limit]
    out = pathlib.Path(a.out)
    vdir = out / "videos" / a.policy
    vdir.mkdir(parents=True, exist_ok=True)
    done = set()
    if (out / "results.jsonl").exists():
        done = {json.loads(l)["episode"] for l in open(out / "results.jsonl") if f'"policy": "{a.policy}"' in l}
    eps = [e for e in eps if e["episode"] not in done]
    if not eps:
        print("shard already evaluated", flush=True)
        return
    n = len(eps)
    if infer is None:
        from openpi_client import websocket_client_policy as wcp

        client = [wcp.WebsocketClientPolicy("127.0.0.1", a.port)]

        def infer(el):
            for _ in range(3):
                try:
                    return client[0].infer(el)
                except Exception as ex:  # noqa: BLE001
                    print(f"infer failed ({ex!r}); reconnecting", flush=True)
                    time.sleep(2)
                    client[0] = wcp.WebsocketClientPolicy("127.0.0.1", a.port)
            raise RuntimeError("policy server unreachable")

    ad = OCBenchAdapter(TASK, num_envs=n, visual=True, seed=SEED0)
    env, cpu = ad.env, ad.env.cpu_env
    if a.coverage != 1.0:
        for name in ("_arm_sampling_bounds", "_object_sampling_bounds", "_target_sampling_bounds"):
            if hasattr(cpu, name):
                box = getattr(cpu, name)
                ws = cpu._workspace_bounds[:, : box.shape[1]]
                setattr(cpu, name, np.clip(_scale_box(box, a.coverage), ws[0], ws[1]))
    cpu._cube_colors = cpu._cube_colors.copy()
    cpu._cube_success_colors = cpu._cube_success_colors.copy()
    world_rgb = np.array([e["rgb"] for e in eps], np.float64)

    def paint(colors):  # same as gen_colored.py: cube and target geoms, no pale success color
        for i, c in enumerate(colors):
            cpu._cube_colors[i, :3] = c
            cpu._cube_success_colors[i, :3] = c
            for gid in cpu._cube_geom_ids_list[i]:
                cpu._model.geom(gid).rgba[:3] = c
            for gid in cpu._cube_target_geom_ids_list[i]:
                cpu._model.geom(gid).rgba[:3] = c

    def get_pixel_observation(world_ids=None, *, arrays=None):
        world_ids = range(env._nworld) if world_ids is None else world_ids
        arrays = env._get_arrays() if arrays is None else arrays
        images = []
        for w in world_ids:
            env.copy_world_to_cpu_env(w, arrays=arrays)
            paint(world_rgb[w])
            images.append(cpu.get_pixel_observation())
        return np.stack(images)

    env.get_pixel_observation = get_pixel_observation
    seeds = np.array([e["seed"] for e in eps], np.uint32)
    ad.reset(seeds=seeds)
    # The CPU MuJoCo model and its geometry names are compiled on reset.
    pad_geom_ids = set()
    for name in ("ur5e/robotiq/right_pad1", "ur5e/robotiq/right_pad2",
                 "ur5e/robotiq/left_pad1", "ur5e/robotiq/left_pad2"):
        try:
            pad_geom_ids.add(cpu.model.geom(name).id)
        except KeyError:
            pass
    addrs = [int(x) for x in env._object_qpos_addrs]
    initial_cube_z = ad._last_arrays["qpos"][:, [addr + 2 for addr in addrs]].copy()
    lifted = np.zeros((n, len(addrs)), dtype=bool)
    contact_active = np.zeros((n, len(addrs)), dtype=bool)
    top_idx = np.array([e["top"] for e in eps])
    # videos: first episode of every (group, pair) in this shard, plus --videos-all
    vid_on = np.zeros(n, bool)
    seen = set()
    for i, e in enumerate(eps):
        k = (e["group"], e["top_color"], e["bottom_color"])
        vid_on[i] = a.videos_all or k not in seen
        seen.add(k)

    small = lambda x: cv2.resize(x, (128, 128), interpolation=cv2.INTER_AREA)  # noqa: E731
    if a.max_steps:
        ad.max_episode_steps = a.max_steps  # adapter truncates at t >= max_episode_steps
    max_steps = ad.max_episode_steps
    live = np.ones(n, bool)
    stacked = np.zeros(n, bool)
    order_ok = np.zeros(n, bool)
    top_z = np.zeros((n, 2))
    length = np.zeros(n, np.int64)
    frames = [[] for _ in range(n)]
    states = [[] for _ in range(n)]  # --log-states: per policy row, [top xyz, bottom xyz, 7 joint/gripper q]
    plans = [[] for _ in range(n)]
    target = np.zeros((n, 7), np.float32)
    t0, t = time.time(), 0
    while live.any() and t < max_steps:
        obs = ad.observe(render=True)
        imgs, prop = obs["images"], obs["proprio"]
        # Optional auxiliary camera is rendered outside the policy observation
        # so checkpoint inputs and VLA behavior remain unchanged.
        perception_side = ad.observe_perception_side(world_rgb) if observe_row is not None else None
        if a.log_states:
            qp, qm = ad._last_arrays["qpos"], ad.measured_q()
            for i in np.where(live)[0]:
                cubes = [qp[i, addrs[c]:addrs[c] + 3] for c in (top_idx[i], 1 - top_idx[i])]
                states[i].append(np.concatenate(cubes + [qm[i, :7]]).astype(np.float32))
        for i in np.where(live)[0]:
            front, wrist = small(imgs[i, 0]), small(imgs[i, 2])
            if observe_row is not None:
                observe_row(ad, i, eps[i], t, front, perception_side[i])
            if vid_on[i]:
                frames[i].append(np.concatenate([front, wrist], axis=1))
            if not plans[i]:
                el = {"observation/front": front, "observation/wrist": wrist,
                      "observation/state": prop[i].astype(np.float32), "prompt": eps[i]["prompt"]}
                plans[i] = list(np.asarray(infer(el)["actions"])[: a.replan_rows])
            target[i] = plans[i].pop(0)
        q = ad.measured_q()
        target[~live] = q[~live, :7]
        for _ in range(HOLD):
            _, _, term, trunc, info = ad.step(target, absolute=True)
            if event_log is not None:
                arrays = ad._last_arrays
                qpos = arrays["qpos"]
                cube_xyz = np.stack([qpos[:, addr:addr + 3] for addr in addrs], axis=1)
                ee_xyz = arrays["site_xpos"][:, env._pinch_site_id]
                pad_force = np.linalg.norm(arrays["cfrc_ext"][:, env._right_pad_body_id], axis=1)
                contact_now = np.zeros((n, len(addrs)), dtype=bool)
                # MuJoCo's CPU forward pass exposes exact geom-pair contacts for each world.
                for world_id in np.where(live)[0]:
                    env.copy_world_to_cpu_env(int(world_id), arrays=arrays)
                    data = cpu.data
                    for ci in range(data.ncon):
                        contact = data.contact[ci]
                        g1, g2 = int(contact.geom1), int(contact.geom2)
                        cube_idx = next((k for k, gids in enumerate(cpu._cube_geom_ids_list)
                                         if g1 in gids or g2 in gids), None)
                        if cube_idx is not None and ((g1 in pad_geom_ids) or (g2 in pad_geom_ids)):
                            contact_now[world_id, cube_idx] = True
                for world_id in np.where(live)[0]:
                    for cube_idx in range(len(addrs)):
                        is_lifted = cube_xyz[world_id, cube_idx, 2] >= initial_cube_z[world_id, cube_idx] + 0.02
                        if contact_now[world_id, cube_idx] and not contact_active[world_id, cube_idx]:
                            event_log.write(json.dumps({
                                "episode": eps[world_id]["episode"], "control_step": int(length[world_id] + 1),
                                "time_s": round((length[world_id] + 1) / 50.0, 3), "event": "gripper_cube_contact",
                                "cube_index": cube_idx, "color": eps[world_id]["top_color"] if cube_idx == top_idx[world_id] else eps[world_id]["bottom_color"],
                                "block_xyz_m": cube_xyz[world_id, cube_idx].round(5).tolist(),
                                "ee_xyz_m": ee_xyz[world_id].round(5).tolist(), "pad_force_norm": float(pad_force[world_id]),
                            }) + "\n")
                        if is_lifted and not lifted[world_id, cube_idx]:
                            event_log.write(json.dumps({
                                "episode": eps[world_id]["episode"], "control_step": int(length[world_id] + 1),
                                "time_s": round((length[world_id] + 1) / 50.0, 3), "event": "block_lifted_2cm",
                                "cube_index": cube_idx, "color": eps[world_id]["top_color"] if cube_idx == top_idx[world_id] else eps[world_id]["bottom_color"],
                                "block_xyz_m": cube_xyz[world_id, cube_idx].round(5).tolist(),
                                "ee_xyz_m": ee_xyz[world_id].round(5).tolist(), "lift_m": round(float(cube_xyz[world_id, cube_idx, 2] - initial_cube_z[world_id, cube_idx]), 5),
                            }) + "\n")
                        lifted[world_id, cube_idx] |= is_lifted
                    contact_active[world_id] = contact_now[world_id]
                event_log.flush()
            succ = np.asarray(info.get("success", np.zeros(n, bool)), bool) & live
            if succ.any():
                z = ad._last_arrays["qpos"][:, [a_ + 2 for a_ in addrs]]
                for i in np.where(succ)[0]:
                    stacked[i] = True
                    top_z[i] = z[i]
                    order_ok[i] = int(np.argmax(z[i])) == top_idx[i]
            length += live
            live &= ~(np.asarray(term, bool) | np.asarray(trunc, bool) | succ)
            t += 1
            if not live.any():
                break
        if t % 250 < HOLD:
            print(f"t={t} live={live.sum()} stacked={stacked.sum()} success={(stacked & order_ok).sum()} "
                  f"{time.time() - t0:.0f}s", flush=True)

    with open(out / "results.jsonl", "a") as f:
        for i, e in enumerate(eps):
            rec = dict(policy=a.policy, **{k: e[k] for k in ("episode", "group", "top_color", "bottom_color", "prompt",
                                                             "seed", "top")},
                       stacked=bool(stacked[i]), order_ok=bool(order_ok[i]), success=bool(stacked[i] and order_ok[i]),
                       steps=int(length[i]), cube_z=top_z[i].round(4).tolist(), coverage=a.coverage,
                       replan_rows=a.replan_rows, max_steps=int(max_steps))
            if vid_on[i]:
                tag = "success" if rec["success"] else ("wrong_order" if stacked[i] else "failure")
                vid = vdir / f"{e['group']}_{e['top_color']}-on-{e['bottom_color']}_e{e['episode']}_{tag}.mp4"
                imageio.mimwrite(vid, frames[i], fps=10, quality=7, macro_block_size=8)
                rec["video"] = str(vid.relative_to(out))
            if a.log_states:
                sdir = out / "states" / a.policy
                sdir.mkdir(parents=True, exist_ok=True)
                np.save(sdir / f"e{e['episode']}.npy", np.stack(states[i]))
            f.write(json.dumps(rec) + "\n")
    s = stacked & order_ok
    print(f"{a.policy} shard {a.shard}/{a.nshards}: success {s.mean():.3f} ({s.sum()}/{n}), stacked {stacked.mean():.3f}"
          f" in {time.time() - t0:.0f}s", flush=True)


def summary(d, policy=None):
    rows = [json.loads(l) for l in open(pathlib.Path(d) / "results.jsonl")]
    pols = sorted({r["policy"] for r in rows}) if policy is None else [policy]
    rules, _ = load_rules()
    colors = list(rules["colors"]) + list(OOD_COLORS)
    out = {}
    lines = []
    for p in pols:
        rs = [r for r in rows if r["policy"] == p]
        g = collections.defaultdict(list)
        for r in rs:
            g[r["group"]].append(r)
            if r["group"] == "ood":
                both = r["top_color"] in OOD_COLORS and r["bottom_color"] in OOD_COLORS
                g["ood: both new" if both else "ood: one new"].append(r)
        lines.append(f"\n## {p}  ({len(rs)} episodes)\n")
        lines.append(f"| group | episodes | success | stacked | right order when stacked |\n|---|---|---|---|---|")
        out[p] = {}
        for k in ("id", "swap", "never", "ood", "ood: one new", "ood: both new"):
            v = g.get(k, [])
            if not v:
                continue
            ns, nst = sum(r["success"] for r in v), sum(r["stacked"] for r in v)
            out[p][k] = dict(episodes=len(v), success=ns / len(v), stacked=nst / len(v),
                             order_given_stacked=ns / nst if nst else None)
            lines.append(f"| {k} | {len(v)} | {ns / len(v):.1%} | {nst / len(v):.1%} | "
                         f"{(f'{ns / nst:.1%}') if nst else '-'} |")
        # success matrix: rows = top color, cols = bottom color
        cell = collections.defaultdict(list)
        for r in rs:
            cell[(r["top_color"], r["bottom_color"])].append(r["success"])
        lines.append("\nSuccess by pair (row = top cube, column = bottom cube; * = training pair):\n")
        lines.append("| top \\ bottom | " + " | ".join(colors) + " |\n" + "|---" * (len(colors) + 1) + "|")
        id_set = {(r["top_color"], r["bottom_color"]) for r in rs if r["group"] == "id"}
        for tc in colors:
            cells = []
            for bc in colors:
                v = cell.get((tc, bc))
                cells.append("" if not v else f"{np.mean(v):.0%}{'*' if (tc, bc) in id_set else ''} ({len(v)})")
            lines.append(f"| {tc} | " + " | ".join(cells) + " |")
        out[p]["pairs"] = {f"{t} on {b}": dict(n=len(v), success=float(np.mean(v))) for (t, b), v in sorted(cell.items())}
    text = "\n".join(lines)
    print(text)
    (pathlib.Path(d) / "SUMMARY.md").write_text(text + "\n")
    json.dump(out, open(pathlib.Path(d) / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    sub.add_parser("plan")
    r = sub.add_parser("run")
    r.add_argument("--policy", required=True)
    r.add_argument("--port", type=int, default=8000)
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshards", type=int, default=1)
    r.add_argument("--out", required=True)
    r.add_argument("--replan-rows", type=int, default=5)
    r.add_argument("--coverage", type=float, default=1.3)
    r.add_argument("--limit", type=int, default=0, help="smoke test: only this many episodes of the shard")
    r.add_argument("--videos-all", action="store_true")
    r.add_argument("--max-steps", type=int, default=0, help="override the 2500 control-step limit")
    r.add_argument("--log-states", action="store_true", help="save per-row cube xyz + joints to OUT/states/")
    s = sub.add_parser("summary")
    s.add_argument("dir")
    s.add_argument("--policy")
    a = ap.parse_args()
    if a.mode == "plan":
        p = plan()
        c = collections.Counter(e["group"] for e in p)
        print(f"{len(p)} episodes: {dict(c)}")
        for g in ("id", "swap", "never", "ood"):
            print(g, sorted({f"{e['top_color']} on {e['bottom_color']}" for e in p if e["group"] == g}))
    elif a.mode == "run":
        run(a)
    else:
        summary(a.dir, a.policy)
