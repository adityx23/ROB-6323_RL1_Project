"""Run matched deterministic evaluation for a residual policy and frozen ACT."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
import imageio.v2 as imageio
from PIL import Image, ImageDraw

from sim.residual_act_ppo_env import COLORS, ResidualACTPPOEnv


EPISODE_FIELDS = (
    "premature_grasp_losses",
    "failed_grasp_attempts", "grasp_attempt_active",
    "pregrasp_alignment_events", "pregrasp_progress_return",
    "pregrasp_xy_progress_return",
    "grasp_approach_progress_return", "alignment_mode",
    "alignment_distance_m", "alignment_potential", "alignment_score",
    "failed_attempt_penalty", "stable_grasp_bonus", "near_block_toggle_penalty",
    "empty_target_entry_penalty_events", "empty_target_entry_penalty_return",
    "wrong_target_held_entry_penalty_events", "wrong_target_held_entry_penalty_return",
    "regrasp_bonus_paid", "grasp_retention_reward_return", "grasp_loss_penalty_return",
    "case", "color", "seed", "policy", "success", "success_area",
    "episode_steps", "start_xy", "final_xy", "lifted", "left_black_area",
    "entered_target", "robot_block_contact", "robot_table_contact",
    "lift_height_m", "block_displacement_m", "final_pickup_distance_m",
    "final_target_distance_xy_m", "gripper_switch_count",
    "gripper_override_count", "gripper_close_override_count",
    "gripper_open_override_count", "reward", "events", "video_file",
)

VIDEO_FPS = 6.25
VIDEO_FRAME_STRIDE = 2
VIDEO_HEADER_HEIGHT = 20
VIDEO_CAMERAS = (("front", "FRONT"), ("side", "SIDE"), ("wrist", "WRIST"))


def _append_stitched_frame(writer, images: dict[str, np.ndarray]) -> None:
    height, width = images["front"].shape[:2]
    canvas = Image.new(
        "RGB", (3 * width, height + VIDEO_HEADER_HEIGHT), (20, 20, 20)
    )
    draw = ImageDraw.Draw(canvas)
    for panel, (camera, label) in enumerate(VIDEO_CAMERAS):
        draw.text((panel * width + 5, 3), label, fill=(255, 255, 255))
        canvas.paste(Image.fromarray(images[camera]), (panel * width, VIDEO_HEADER_HEIGHT))
    writer.append_data(np.asarray(canvas))


def _run_episode(
    env: ResidualACTPPOEnv,
    policy,
    *,
    color: str,
    seed: int,
    video_path: Path | None,
    start_xy: tuple[float, float] | None = None,
    reset_ensemble_before_first_action: bool = False,
) -> dict:
    options = {"color": color}
    if start_xy is not None:
        options["start_xy"] = start_xy
    obs, reset_info = env.reset(seed=seed, options=options)
    if reset_ensemble_before_first_action:
        # ResidualACTPPOEnv primes the ACT ensemble during reset to populate
        # its cached base action. The standalone ACT evaluator starts its
        # temporal ensemble empty, so clear this warm-up chunk for matched
        # inference comparisons.
        env.ensemble.reset()
    events: list[dict] = []
    action_diagnostics: list[dict] = []
    prev_contact = prev_lift = prev_left = prev_target = False
    writer = None
    if video_path is not None:
        video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(
            video_path,
            fps=VIDEO_FPS,
            codec="libx264",
            quality=7,
            macro_block_size=1,
        )
    try:
        if writer is not None:
            _append_stitched_frame(writer, env.last_camera_images)
        for step_index in range(env.max_episode_steps):
            if policy is None:
                action = np.zeros(7, dtype=np.float32)
            else:
                action, _ = policy.predict(obs, deterministic=True)
                action = np.asarray(action, dtype=np.float32)
            obs, step_reward, terminated, truncated, info = env.step(action)
            action_diagnostics.append({
                "step": step_index,
                "step_reward": float(step_reward),
                "policy_action": env.last_policy_action.tolist(),
                "clipped_residual_action": env.last_clipped_residual_action.tolist(),
                "requested_joint_delta_rad": env.last_requested_joint_delta_rad.tolist(),
                "applied_joint_delta_rad": env.last_joint_delta_rad.tolist(),
                "joint_delta_saturated": env.last_joint_delta_saturated.astype(bool).tolist(),
                "base_gripper_closed": bool(env.base_gripper_closed),
                "applied_gripper_closed": bool(env.gripper_state >= 0.5),
                "gripper_override_direction": int(env.gripper_override_direction),
                "gripper_override_streak": int(env.gripper_override_streak),
                "grasp_attempt_started": bool(info.get("grasp_attempt_started", False)),
                "grasp_attempt_failed": bool(info.get("grasp_attempt_failed", False)),
                "grasp_attempt_active": bool(info.get("grasp_attempt_active", False)),
                "failed_grasp_attempts": int(info.get("failed_grasp_attempts", 0)),
                "stable_grasp_event": bool(info.get("stable_grasp_event", False)),
                "held": bool(info.get("held", False)),
                "ever_held": bool(info.get("ever_held", False)),
                "lifted": bool(info.get("lifted", False)),
                "pregrasp_aligned_event": bool(info.get("pregrasp_aligned_event", False)),
                "pregrasp_alignment_active": bool(info.get("pregrasp_alignment_active", False)),
                "alignment_mode": str(info.get("alignment_mode", "")),
                "alignment_distance_m": float(info.get("alignment_distance_m", 0.0)),
                "alignment_potential": float(info.get("alignment_potential", 0.0)),
                "alignment_score": float(info.get("alignment_score", 0.0)),
                "alignment_progress_reward": float(info.get("alignment_progress_reward", 0.0)),
                "pregrasp_xy_distance_m": float(info.get("pregrasp_xy_distance_m", 0.0)),
                "pregrasp_xy_progress_reward": float(info.get("pregrasp_xy_progress_reward", 0.0)),
                "pregrasp_xy_base_reward": float(info.get("pregrasp_xy_base_reward", 0.0)),
                "pregrasp_xy_10cm_bonus": float(info.get("pregrasp_xy_10cm_bonus", 0.0)),
                "pregrasp_xy_5cm_bonus": float(info.get("pregrasp_xy_5cm_bonus", 0.0)),
                "pregrasp_xy_exponential_bonus": float(info.get("pregrasp_xy_exponential_bonus", 0.0)),
                "pregrasp_xy_exponential_bonus": float(info.get("pregrasp_xy_exponential_bonus", 0.0)),
                "pickup_progress_reward": float(info.get("pickup_progress_reward", 0.0)),
                "target_progress_reward": float(info.get("target_progress_reward", 0.0)),
                "contact_bonus_step": float(info.get("contact_bonus_step", 0.0)),
                "lift_bonus_step": float(info.get("lift_bonus_step", 0.0)),
                "target_entry_bonus_step": float(info.get("target_entry_bonus_step", 0.0)),
                "success_bonus_step": float(info.get("success_bonus_step", 0.0)),
                "joint_residual_cost_step": float(info.get("joint_residual_cost_step", 0.0)),
                "gripper_residual_cost_step": float(info.get("gripper_residual_cost_step", 0.0)),
                "grasp_loss_penalty_step": float(info.get("grasp_loss_penalty_step", 0.0)),
                "grasp_retention_reward_step": float(info.get("grasp_retention_reward_step", 0.0)),
                "regrasp_bonus_step": float(info.get("regrasp_bonus_step", 0.0)),
                "near_block_toggle_penalty_step": float(info.get("near_block_toggle_penalty_step", 0.0)),
                "empty_target_entry_penalty_step": float(info.get("empty_target_entry_penalty_step", 0.0)),
                "empty_target_entry_penalty_return": float(info.get("empty_target_entry_penalty_return", 0.0)),
                "empty_target_entry_penalty_events": int(info.get("empty_target_entry_penalty_events", 0)),
                "wrong_target_held_entry_penalty_step": float(info.get("wrong_target_held_entry_penalty_step", 0.0)),
                "wrong_target_held_entry_penalty_return": float(info.get("wrong_target_held_entry_penalty_return", 0.0)),
                "wrong_target_held_entry_penalty_events": int(info.get("wrong_target_held_entry_penalty_events", 0)),
            })
            if writer is not None and step_index % VIDEO_FRAME_STRIDE == 0:
                # These are the three RGB observations supplied to frozen ACT
                # for the same decision, stitched horizontally for inspection.
                _append_stitched_frame(writer, env.last_camera_images)
            now = float(env.data.time)
            if info["robot_block_contact"] and not prev_contact:
                events.append({"event": "block_contact", "time_s": now})
                prev_contact = True
            if info.get("pregrasp_aligned_event"):
                events.append({
                    "event": "pregrasp_aligned",
                    "time_s": now,
                    "alignment_distance_m": info.get("alignment_distance_m"),
                    "alignment_potential": info.get("alignment_potential"),
                })
            if info.get("grasp_attempt_started"):
                events.append({
                    "event": "grasp_attempt_started",
                    "time_s": now,
                    "alignment_mode": info.get("alignment_mode"),
                    "alignment_distance_m": info.get("alignment_distance_m"),
                    "alignment_potential": info.get("alignment_potential"),
                })
            if info.get("grasp_attempt_failed"):
                events.append({
                    "event": "grasp_attempt_failed",
                    "time_s": now,
                    "failed_grasp_attempts": info.get("failed_grasp_attempts"),
                    "alignment_distance_m": info.get("alignment_distance_m"),
                })
            for target_name in info.get("empty_target_entry_targets_this_step", []):
                events.append({
                    "event": "empty_gripper_entered_target",
                    "target_area": target_name,
                    "time_s": now,
                    "penalty": float(env.empty_target_entry_penalty),
                })
            for target_name in info.get("wrong_target_held_entry_targets_this_step", []):
                events.append({
                    "event": "wrong_target_entered_while_holding_block",
                    "target_area": target_name,
                    "block_color": color,
                    "time_s": now,
                    "penalty": float(env.wrong_target_held_entry_penalty),
                })
            if info.get("stable_grasp_event"):
                events.append({"event": "stable_bilateral_grasp", "time_s": now})
            if info["lifted"] and not prev_lift:
                events.append({"event": "block_lifted", "time_s": now, "height_m": info["lift_height_m"]})
                prev_lift = True
            if info["left_black_area"] and not prev_left:
                events.append({"event": "left_black_area", "time_s": now})
                prev_left = True
            if info["entered_target"] and not prev_target:
                events.append({"event": f"entered_{color}_target", "time_s": now})
                prev_target = True
            if info["success"]:
                events.append({"event": "success", "time_s": now})
            if terminated or truncated:
                break
        if writer is not None:
            env._capture_act_images()
            _append_stitched_frame(writer, env.last_camera_images)
    finally:
        if writer is not None:
            writer.close()
    terminal = info.get("episode_metrics", info)
    return {
        **terminal,
        "start_xy": reset_info["start_xy"],
        "events": events,
        "video_file": str(video_path) if video_path is not None else "",
        "action_diagnostics": action_diagnostics,
    }


def evaluate_paired(
    *,
    residual_policy,
    act_checkpoint: Path,
    output_dir: Path,
    episode_steps: int,
    position_noise_m: float,
    seed: int,
    episodes_per_color: int = 5,
    act_device: str = "auto",
    grasp_rewards: bool = False,
    pregrasp_rewards: bool = False,
    retry_alignment_rewards: bool | None = None,
    residual_joint_scale_rad: float = 0.015,
    residual_joint_multiplier: float = 1.0,
    gripper_override_threshold: float = 0.85,
    gripper_override_steps: int = 2,
    joint_residual_penalty: float = 0.02,
    gripper_residual_penalty: float = 0.015,
    pregrasp_hover_m: float = 0.05,
    pregrasp_far_radius_m: float = 1.2,
    pregrasp_near_radius_m: float = 0.05,
    pregrasp_far_weight: float = 0.5,
    pregrasp_near_weight: float = 4.0,
    pregrasp_approach_weight: float = 2.0,
    pregrasp_xy_progress_weight: float = 10.0,
    pregrasp_xy_10cm_bonus_per_m: float = 10.0,
    pregrasp_xy_5cm_bonus_per_m: float = 10.0,
    pregrasp_xy_reward_mode: str = "piecewise",
    pregrasp_xy_exp_extra_weight_per_m: float = 170.0,
    pregrasp_xy_exp_decay_m: float = 0.05,
    near_block_toggle_penalty: float = 0.25,
    grasp_loss_penalty: float = 5.0,
    grasp_retention_reward_per_step: float = 0.02,
    regrasp_bonus_per_event: float = 0.5,
    regrasp_bonus_cap: float = 3.0,
    grasp_far_radius_m: float = 0.8,
    grasp_near_radius_m: float = 0.04,
    grasp_far_weight: float = 0.25,
    grasp_near_weight: float = 0.75,
    alignment_shaping_discount: float = 0.99,
    alignment_reward_enabled: bool = True,
    stable_grasp_bonus: float = 2.0,
    grasp_attempt_radius_m: float = 0.10,
    grasp_attempt_timeout_s: float = 0.60,
    empty_target_entry_penalty: float = 100.0,
    wrong_target_held_entry_penalty: float = 100.0,
) -> dict:
    """Evaluate both controllers on the same red and blue randomized starts."""
    if episodes_per_color < 1:
        raise ValueError("episodes_per_color must be positive")
    if act_device == "auto":
        act_device = "cuda" if torch.cuda.is_available() else "cpu"
    env = ResidualACTPPOEnv(
        checkpoint=act_checkpoint,
        grasp_rewards=grasp_rewards,
        pregrasp_rewards=(pregrasp_rewards if retry_alignment_rewards is None else retry_alignment_rewards),
        seed=seed,
        max_episode_steps=episode_steps,
        position_noise_m=position_noise_m,
        colors=COLORS[:2],
        act_device=act_device,
        residual_joint_scale_rad=residual_joint_scale_rad,
        residual_joint_multiplier=residual_joint_multiplier,
        gripper_override_threshold=gripper_override_threshold,
        gripper_override_steps=gripper_override_steps,
        joint_residual_penalty=joint_residual_penalty,
        gripper_residual_penalty=gripper_residual_penalty,
        pregrasp_hover_m=pregrasp_hover_m,
        pregrasp_far_radius_m=pregrasp_far_radius_m,
        pregrasp_near_radius_m=pregrasp_near_radius_m,
        pregrasp_far_weight=pregrasp_far_weight,
        pregrasp_near_weight=pregrasp_near_weight,
        pregrasp_approach_weight=pregrasp_approach_weight,
        pregrasp_xy_progress_weight=pregrasp_xy_progress_weight,
        pregrasp_xy_10cm_bonus_per_m=pregrasp_xy_10cm_bonus_per_m,
        pregrasp_xy_5cm_bonus_per_m=pregrasp_xy_5cm_bonus_per_m,
        pregrasp_xy_reward_mode=pregrasp_xy_reward_mode,
        pregrasp_xy_exp_extra_weight_per_m=pregrasp_xy_exp_extra_weight_per_m,
        pregrasp_xy_exp_decay_m=pregrasp_xy_exp_decay_m,
        near_block_toggle_penalty=near_block_toggle_penalty,
        grasp_loss_penalty=grasp_loss_penalty,
        grasp_retention_reward_per_step=grasp_retention_reward_per_step,
        regrasp_bonus_per_event=regrasp_bonus_per_event,
        regrasp_bonus_cap=regrasp_bonus_cap,
        grasp_far_radius_m=grasp_far_radius_m,
        grasp_near_radius_m=grasp_near_radius_m,
        grasp_far_weight=grasp_far_weight,
        grasp_near_weight=grasp_near_weight,
        alignment_shaping_discount=alignment_shaping_discount,
        alignment_reward_enabled=alignment_reward_enabled,
        stable_grasp_bonus=stable_grasp_bonus,
        grasp_attempt_radius_m=grasp_attempt_radius_m,
        grasp_attempt_timeout_s=grasp_attempt_timeout_s,
        empty_target_entry_penalty=empty_target_entry_penalty,
        wrong_target_held_entry_penalty=wrong_target_held_entry_penalty,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    video_dir = output_dir / "rollout_videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    action_rows: list[dict] = []
    try:
        for color_index, color in enumerate(COLORS[:2]):
            for replicate in range(episodes_per_color):
                case_index = color_index * episodes_per_color + replicate
                case_seed = seed + case_index
                for name, policy in (("residual", residual_policy), ("frozen_act", None)):
                    video_path = video_dir / (
                        f"case_{case_index + 1:02d}_{color}_seed_{case_seed}_{name}.mp4"
                    )
                    metrics = _run_episode(
                        env, policy, color=color, seed=case_seed,
                        video_path=video_path,
                    )
                    diagnostics = metrics.pop("action_diagnostics")
                    row = {
                        "case": case_index + 1,
                        "color": color,
                        "seed": case_seed,
                        "policy": name,
                        **metrics,
                    }
                    rows.append(row)
                    for item in diagnostics:
                        action_rows.append({
                            "case": case_index + 1,
                            "color": color,
                            "seed": case_seed,
                            "policy": name,
                            **item,
                        })
                    print(
                        f"  {color} {replicate + 1}/{episodes_per_color} {name}: "
                        f"success={metrics.get('success')}, lifted={metrics.get('lifted')}, "
                        f"steps={metrics.get('episode_steps')}",
                        flush=True,
                    )
    finally:
        env.close()

    episodes_path = output_dir / "episodes.csv"
    with episodes_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=EPISODE_FIELDS)
        writer.writeheader()
        for row in rows:
            serialized = {key: row.get(key, "") for key in EPISODE_FIELDS}
            serialized["start_xy"] = json.dumps(row.get("start_xy", []))
            serialized["final_xy"] = json.dumps(row.get("final_xy", []))
            serialized["events"] = json.dumps(row.get("events", []))
            writer.writerow(serialized)

    action_path = output_dir / "action_diagnostics.csv"
    action_fields = (
        "case", "color", "seed", "policy", "step",
        "raw_action_0", "raw_action_1", "raw_action_2", "raw_action_3", "raw_action_4", "raw_action_5", "raw_action_gripper",
        "clipped_residual_0", "clipped_residual_1", "clipped_residual_2", "clipped_residual_3", "clipped_residual_4", "clipped_residual_5", "clipped_residual_gripper",
        "requested_delta_rad_0", "requested_delta_rad_1", "requested_delta_rad_2", "requested_delta_rad_3", "requested_delta_rad_4", "requested_delta_rad_5",
        "applied_delta_rad_0", "applied_delta_rad_1", "applied_delta_rad_2", "applied_delta_rad_3", "applied_delta_rad_4", "applied_delta_rad_5",
        "saturated_0", "saturated_1", "saturated_2", "saturated_3", "saturated_4", "saturated_5",
        "step_reward", "base_gripper_closed", "applied_gripper_closed",
        "gripper_override_direction", "gripper_override_streak",
        "grasp_attempt_started", "grasp_attempt_failed", "grasp_attempt_active",
        "failed_grasp_attempts", "stable_grasp_event", "held", "ever_held", "lifted",
        "pregrasp_aligned_event", "alignment_mode", "alignment_distance_m",
        "pregrasp_xy_distance_m",
        "pregrasp_alignment_active", "alignment_potential", "alignment_score",
        "alignment_progress_reward", "pregrasp_xy_progress_reward",
        "pregrasp_xy_base_reward", "pregrasp_xy_10cm_bonus", "pregrasp_xy_5cm_bonus",
        "pregrasp_xy_exponential_bonus",
        "grasp_loss_penalty_step", "grasp_retention_reward_step", "regrasp_bonus_step",
        "near_block_toggle_penalty_step",
        "empty_target_entry_penalty_step", "empty_target_entry_penalty_return",
        "empty_target_entry_penalty_events",
        "wrong_target_held_entry_penalty_step", "wrong_target_held_entry_penalty_return",
        "wrong_target_held_entry_penalty_events",
        "pickup_progress_reward", "target_progress_reward",
        "contact_bonus_step", "lift_bonus_step", "target_entry_bonus_step",
        "success_bonus_step", "joint_residual_cost_step", "gripper_residual_cost_step",
    )
    with action_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=action_fields)
        writer.writeheader()
        for row in action_rows:
            output_row = {key: row.get(key, "") for key in action_fields}
            for key, values in (
                ("raw_action", row["policy_action"]),
                ("clipped_residual", row["clipped_residual_action"]),
                ("requested_delta_rad", row["requested_joint_delta_rad"]),
                ("applied_delta_rad", row["applied_joint_delta_rad"]),
                ("saturated", row["joint_delta_saturated"]),
            ):
                for index, value in enumerate(values):
                    suffix = (
                        "gripper"
                        if key in ("raw_action", "clipped_residual") and index == 6
                        else str(index)
                    )
                    output_row[f"{key}_{suffix}"] = value
            writer.writerow(output_row)

    by_case: dict[int, dict[str, dict]] = {}
    for row in rows:
        by_case.setdefault(int(row["case"]), {})[str(row["policy"])] = row
    paired = list(by_case.values())
    residual_successes = sum(bool(case["residual"].get("success")) for case in paired)
    act_successes = sum(bool(case["frozen_act"].get("success")) for case in paired)
    summary = {
        "episodes_per_color": episodes_per_color,
        "episodes": len(paired),
        "deterministic": True,
        "position_noise_m": position_noise_m,
        "start_square_side_m": 2 * position_noise_m,
        "residual_joint_delta_cap_rad": residual_joint_scale_rad,
        "residual_joint_multiplier": residual_joint_multiplier,
        "empty_target_entry_penalty": empty_target_entry_penalty,
        "wrong_target_held_entry_penalty": wrong_target_held_entry_penalty,
        "joint_delta_rule": "clip(clipped_policy_joint_action * multiplier * cap, -cap, +cap)",
        "seed_base": seed,
        "residual_successes": residual_successes,
        "frozen_act_successes": act_successes,
        "residual_lifts": sum(bool(c["residual"].get("lifted")) for c in paired),
        "frozen_act_lifts": sum(bool(c["frozen_act"].get("lifted")) for c in paired),
        "both_success": sum(bool(c["residual"].get("success") and c["frozen_act"].get("success")) for c in paired),
        "residual_only_success": sum(bool(c["residual"].get("success") and not c["frozen_act"].get("success")) for c in paired),
        "act_only_success": sum(bool(c["frozen_act"].get("success") and not c["residual"].get("success")) for c in paired),
        "both_fail": sum(bool(not c["residual"].get("success") and not c["frozen_act"].get("success")) for c in paired),
        "successes_by_color": {
            color: {
                "residual": sum(bool(c["residual"].get("success")) for c in paired if c["residual"].get("color") == color),
                "frozen_act": sum(bool(c["frozen_act"].get("success")) for c in paired if c["frozen_act"].get("color") == color),
            }
            for color in COLORS[:2]
        },
        "event_counts_by_color": {
            color: {
                policy: {
                    "episodes": sum(1 for row in rows if row["color"] == color and row["policy"] == policy),
                    "contact_picked": sum(bool(row.get("robot_block_contact")) for row in rows if row["color"] == color and row["policy"] == policy),
                    "lifted": sum(bool(row.get("lifted")) for row in rows if row["color"] == color and row["policy"] == policy),
                    "left_black_area": sum(bool(row.get("left_black_area")) for row in rows if row["color"] == color and row["policy"] == policy),
                    "entered_target": sum(bool(row.get("entered_target")) for row in rows if row["color"] == color and row["policy"] == policy),
                    "strict_placement_success": sum(bool(row.get("success")) for row in rows if row["color"] == color and row["policy"] == policy),
                    "robot_table_contact": sum(bool(row.get("robot_table_contact")) for row in rows if row["color"] == color and row["policy"] == policy),
                    "empty_target_entry_penalty_events": sum(int(row.get("empty_target_entry_penalty_events", 0)) for row in rows if row["color"] == color and row["policy"] == policy),
                    "wrong_target_held_entry_penalty_events": sum(int(row.get("wrong_target_held_entry_penalty_events", 0)) for row in rows if row["color"] == color and row["policy"] == policy),
                }
                for policy in ("residual", "frozen_act")
            }
            for color in COLORS[:2]
        },
        "episodes_csv": str(episodes_path),
        "action_diagnostics_csv": str(action_path),
        "rollout_videos": len(rows),
        "rollout_video_dir": str(video_dir),
        "rollout_video_fps": VIDEO_FPS,
        "rollout_video_frame_stride_steps": VIDEO_FRAME_STRIDE,
    }
    (output_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
