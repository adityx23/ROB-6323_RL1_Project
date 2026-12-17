"""Plot latest puck residual joint effort and render its paired eval rollouts."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from stable_baselines3 import PPO

from sim.puck_residual_env_v2 import PuckResidualEnvV2


RUN_DIR = ROOT / "checkpoints/puck_residual_act60_pick_contact_authority125_z2x_200ep"
EVAL_DIR = RUN_DIR / "evaluations/episode_000200"
ACT_CHECKPOINT = ROOT / "checkpoints/act_puck_launch_3demo_100ep/policy_epoch_060.pt"
RESIDUAL_CHECKPOINT = RUN_DIR / "residual_episode_000200.zip"
Y_STARTS = (-0.22, -0.11, 0.0, 0.11, 0.22)
SEED = 20261209
CAP_RAD = 0.078125
MULTIPLIER = 1.3


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def joint_columns(prefix: str) -> list[str]:
    return [f"{prefix}_{index}" for index in range(6)]


def plot_effort(output_dir: Path) -> Path:
    steps = read_csv(EVAL_DIR / "steps.csv")
    rows = [row for row in steps if row["policy"] == "residual"]
    joint_cols = joint_columns("applied_joint_delta_rad")
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.92, len(Y_STARTS)))
    effort_by_case: dict[float, np.ndarray] = {}
    time_ref = None
    for color, start_y in zip(colors, Y_STARTS):
        group = sorted(
            (row for row in rows if abs(float(row["puck_start_y_m"]) - start_y) < 1e-7),
            key=lambda row: int(row["step"]),
        )
        if len(group) != 100:
            raise ValueError(f"Expected 100 residual eval steps at y={start_y:+.2f}, found {len(group)}")
        times = np.asarray([float(row["time_s"]) for row in group])
        deltas = np.asarray([[float(row[name]) for name in joint_cols] for row in group])
        effort = np.linalg.norm(deltas, axis=1)
        effort_by_case[start_y] = deltas
        time_ref = times
        axes[0].plot(times, effort, color=color, linewidth=1.35, label=f"start y={start_y*100:+.0f} cm")
    max_norm = np.sqrt(6.0) * CAP_RAD
    axes[0].axhline(max_norm, color="black", linestyle="--", linewidth=1.0,
                    label=f"six-joint cap norm ({max_norm:.3f} rad)")
    axes[0].set_ylabel("Applied residual L2 norm (rad)")
    axes[0].set_title("Residual correction added to frozen ACT joint targets — episode 200 eval")
    axes[0].grid(True, alpha=0.22)
    axes[0].legend(ncol=2, fontsize=9)

    mean_abs = np.mean(np.stack([np.abs(d) for d in effort_by_case.values()]), axis=0)
    labels = ("Shoulder pan", "Shoulder lift", "Elbow", "Wrist 1", "Wrist 2", "Wrist 3")
    for i, label in enumerate(labels):
        axes[1].plot(time_ref, mean_abs[:, i], linewidth=1.4, label=label)
    axes[1].axhline(CAP_RAD, color="black", linestyle="--", linewidth=0.9,
                    label=f"per-joint cap ({CAP_RAD:.4f} rad)")
    axes[1].set_ylabel("Mean absolute correction (rad)")
    axes[1].set_xlabel("Simulation time (s)")
    axes[1].grid(True, alpha=0.22)
    axes[1].legend(ncol=4, fontsize=8)
    path = output_dir / "puck_residual_e200_joint_effort_vs_time.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)

    saturation_rows = []
    for start_y, matrix in effort_by_case.items():
        saturation = np.abs(matrix) >= CAP_RAD - 1e-6
        saturation_rows.append({
            "puck_start_y_m": start_y,
            "mean_l2_effort_rad": float(np.linalg.norm(matrix, axis=1).mean()),
            "max_l2_effort_rad": float(np.linalg.norm(matrix, axis=1).max()),
            "fraction_joint_steps_at_cap": float(saturation.mean()),
        })
    with (output_dir / "effort_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(saturation_rows[0]))
        writer.writeheader()
        writer.writerows(saturation_rows)
    return path


def stitch(images: dict[str, np.ndarray], title: str) -> np.ndarray:
    pane_w, pane_h, header_h = 128, 128, 22
    canvas = Image.new("RGB", (3 * pane_w, pane_h + header_h), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
    draw.text((5, 4), title, fill="white", font=font)
    for i, name in enumerate(("front", "side", "wrist")):
        canvas.paste(Image.fromarray(images[name]).convert("RGB"), (i * pane_w, header_h))
        draw.text((i * pane_w + 4, header_h + 3), name, fill="white", font=font)
    return np.asarray(canvas)


def render_rollouts(output_dir: Path, act_device: str) -> list[dict[str, object]]:
    if act_device == "auto":
        act_device = "cuda" if torch.cuda.is_available() else "cpu"
    expected = read_csv(EVAL_DIR / "episodes.csv")
    model = PPO.load(str(RESIDUAL_CHECKPOINT), device="cpu")
    env = PuckResidualEnvV2(
        act_checkpoint=ACT_CHECKPOINT,
        seed=SEED,
        max_episode_steps=100,
        position_y_range_m=0.22,
        act_device=act_device,
        residual_joint_cap_rad=CAP_RAD,
        residual_joint_multiplier=MULTIPLIER,
        xy_progress_weight_per_m=20.0,
        goal_progress_weight_per_m=20.0,
        goal_overlap_bonus=10.0,
        pick_z_progress_weight_per_m=40.0,
        puck_robot_contact_bonus=10.0,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    try:
        for case, puck_y in enumerate(Y_STARTS, start=1):
            row = next(r for r in expected if r["policy"] == "residual" and int(r["case"]) == case)
            seed = SEED + case
            obs, _ = env.reset(seed=seed, options={"puck_y": puck_y})
            path = output_dir / f"residual_e200_case_{case:02d}_y{puck_y:+.2f}.mp4"
            done = False
            terminal: dict[str, object] = {}
            with imageio.get_writer(path, fps=12.5, codec="libx264", quality=8,
                                    macro_block_size=None) as writer:
                while not done:
                    writer.append_data(stitch(
                        env.last_images,
                        f"residual e200 | y={puck_y:+.2f} | step {env.step_count:03d}",
                    ))
                    action, _ = model.predict(obs, deterministic=True)
                    obs, _, terminated, truncated, info = env.step(np.asarray(action, dtype=np.float32))
                    done = bool(terminated or truncated)
                    if done:
                        terminal = info["episode_metrics"]
                writer.append_data(stitch(
                    env._capture_images(),
                    f"residual e200 | {'success' if terminal['success'] else 'failure'} | final",
                ))
            logged = row["goal_entry"].strip().lower() == "true"
            item = {
                "case": case,
                "puck_start_y_m": puck_y,
                "logged_success": logged,
                "rendered_success": bool(terminal["success"]),
                "outcome_reproduced": logged == bool(terminal["success"]),
                "video": str(path.resolve()),
            }
            manifest.append(item)
            print(f"y={puck_y:+.2f}: rendered success={item['rendered_success']} reproduced={item['outcome_reproduced']}", flush=True)
    finally:
        env.close()
    with (output_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/plots/puck_residual_authority125_e200")
    parser.add_argument("--act-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.render_only:
        print(f"effort plot: {plot_effort(args.output_dir)}", flush=True)
    if not args.plot_only:
        render_rollouts(args.output_dir / "rollouts", args.act_device)


if __name__ == "__main__":
    main()
