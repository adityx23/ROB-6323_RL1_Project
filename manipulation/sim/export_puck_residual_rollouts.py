"""Export fixed-start three-camera videos for saved puck residual checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
from stable_baselines3 import PPO

from sim.evaluate_puck_residual_v2 import DEFAULT_EVAL_Y
from sim.puck_residual_env_v2 import PuckResidualEnvV2


def stitch(images: dict[str, np.ndarray], label: str) -> np.ndarray:
    views = [images[key] for key in ("front", "side", "wrist")]
    canvas = np.concatenate(views, axis=1)
    frame = Image.fromarray(canvas)
    draw = ImageDraw.Draw(frame)
    draw.rectangle((0, 0, frame.width, 18), fill=(0, 0, 0))
    draw.text((4, 2), label, fill=(255, 255, 255))
    return np.asarray(frame)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--episodes", nargs="+", type=int, default=(100, 200))
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    config = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))
    act_checkpoint = Path(config["act_checkpoint"])
    eval_seed = int(config.get("eval_seed", 20261209))
    if not act_checkpoint.is_file():
        raise FileNotFoundError(act_checkpoint)

    for episode in args.episodes:
        checkpoint = run_dir / f"residual_episode_{episode:06d}.zip"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        model = PPO.load(str(checkpoint), device="cpu")
        env = PuckResidualEnvV2(
            act_checkpoint=act_checkpoint,
            seed=eval_seed,
            max_episode_steps=int(config["max_episode_steps"]),
            position_y_range_m=float(config["random_puck_start_y_range_m"][1]),
            act_device=config.get("act_device", "auto"),
            residual_joint_cap_rad=float(config["action"]["joint_correction_cap_rad"]),
            residual_joint_multiplier=float(config["action"]["joint_multiplier"]),
            xy_progress_weight_per_m=float(config["reward"]["weights"]["pinch_puck_progress_per_m"]),
            goal_progress_weight_per_m=float(config["reward"]["weights"]["puck_goal_progress_per_m"]),
            goal_overlap_bonus=float(config["reward"]["weights"]["one_time_goal_overlap_bonus"]),
            pick_z_progress_weight_per_m=float(config["reward"]["weights"]["gated_downward_z_progress_per_m"]),
            puck_robot_contact_bonus=float(config["reward"]["weights"]["one_time_robot_puck_contact_bonus"]),
        )
        output_dir = run_dir / "evaluations" / f"episode_{episode:06d}" / "rollout_videos"
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            for index, puck_y in enumerate(DEFAULT_EVAL_Y, start=1):
                obs, _ = env.reset(seed=eval_seed + index, options={"puck_y": float(puck_y)})
                video_path = output_dir / f"residual_y_{puck_y:+.2f}m_three_views.mp4"
                with imageio.get_writer(video_path, fps=12, codec="libx264", quality=8) as writer:
                    writer.append_data(stitch(env._capture_images(), f"e{episode} residual | puck y={puck_y:+.2f} m | front / side / wrist"))
                    done = False
                    while not done:
                        action, _ = model.predict(obs, deterministic=True)
                        obs, _, terminated, truncated, _ = env.step(np.asarray(action, dtype=np.float32))
                        writer.append_data(stitch(env._capture_images(), f"e{episode} residual | puck y={puck_y:+.2f} m | front / side / wrist"))
                        done = bool(terminated or truncated)
                print(video_path)
        finally:
            env.close()


if __name__ == "__main__":
    main()
