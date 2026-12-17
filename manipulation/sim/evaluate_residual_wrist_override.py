"""Compare residual inference with a temporary wrist RGB-D grasp servo.

This is an inference/evaluation-only path. It leaves the normal residual
environment, training script, and paired evaluator untouched. When the policy
begins a descending or close-lookahead motion near a visually detected cube,
the evaluator takes joint-position control, centers the cube between the
gripper pads in XY using wrist RGB-D, lowers to grasp height, and returns
control to the residual policy.
"""

from __future__ import annotations

import argparse
import colorsys
import csv
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw
from stable_baselines3 import PPO

from sim.paired_residual_eval import VIDEO_CAMERAS, VIDEO_FPS, VIDEO_FRAME_STRIDE
from sim.residual_act_ppo_env import CUBE_HALF, COLORS, ResidualACTPPOEnv
from sim.rectangle_waypoint_trajectory import solve_pose_ik
from sim.scene_objects import TABLE_TOP_Z


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESIDUAL = (
    ROOT / "checkpoints" / "residual_ppo_pregrasp_1cm_from400_50ep"
    / "residual_episode_000050.zip"
)
DEFAULT_ACT = (
    ROOT / "checkpoints" / "backups" / "act_ur5e_bs4_100ep_lossfix_ensemble"
    / "policy_epoch_100.pt"
)
GRASP_CLEARANCE_M = 0.010
XY_ALIGN_TOLERANCE_M = 0.008
HANDOFF_TOLERANCE_M = 0.012
MAX_TAKEOVER_STEPS = 70
MAX_LOST_VISION_STEPS = 5
MAX_CARTESIAN_STEP_M = 0.010
MAX_TRACK_JUMP_M = 0.035
MIN_COMPONENT_PIXELS = 8


def _largest_component(mask: np.ndarray) -> np.ndarray | None:
    """Return the largest 8-connected component of a small binary image."""
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    best: list[tuple[int, int]] = []
    active_y, active_x = np.nonzero(mask)
    for start_y, start_x in zip(active_y.tolist(), active_x.tolist()):
        if visited[start_y, start_x]:
            continue
        visited[start_y, start_x] = True
        stack = [(start_y, start_x)]
        component = []
        while stack:
            y, x = stack.pop()
            component.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if (0 <= ny < height and 0 <= nx < width
                            and mask[ny, nx] and not visited[ny, nx]):
                        visited[ny, nx] = True
                        stack.append((ny, nx))
        if len(component) > len(best):
            best = component
    if len(best) < MIN_COMPONENT_PIXELS:
        return None
    return np.asarray(best, dtype=np.int32)


def _cube_color_mask(rgb: np.ndarray, rgb_target: np.ndarray) -> np.ndarray:
    """Segment the saturated cube color in the wrist RGB image."""
    target = np.asarray(rgb_target, dtype=np.float32)
    target_hsv = colorsys.rgb_to_hsv(*np.clip(target, 0.0, 1.0).tolist())
    hsv = np.asarray(Image.fromarray(rgb.astype(np.uint8)).convert("HSV"))
    hue = hsv[..., 0].astype(np.float32) / 255.0
    saturation = hsv[..., 1].astype(np.float32) / 255.0
    value = hsv[..., 2].astype(np.float32) / 255.0
    hue_delta = np.abs(hue - target_hsv[0])
    hue_delta = np.minimum(hue_delta, 1.0 - hue_delta)
    if target_hsv[1] < 0.25:
        rgb_float = rgb.astype(np.float32) / 255.0
        distance = np.linalg.norm(rgb_float - target[None, None, :], axis=2)
        return (distance < 0.18) & (value > 0.18)
    return (hue_delta < 0.075) & (saturation > 0.28) & (value > 0.10)


def _capture_wrist_rgbd(env: ResidualACTPPOEnv) -> tuple[np.ndarray, np.ndarray]:
    camera_id = env.camera_ids["wrist"]
    env.renderer.update_scene(env.data, camera=camera_id)
    env.renderer.enable_depth_rendering()
    depth = env.renderer.render().copy()
    env.renderer.disable_depth_rendering()
    env.renderer.update_scene(env.data, camera=camera_id)
    rgb = env.renderer.render().copy()
    return rgb, depth


def detect_cube_rgbd(
    env: ResidualACTPPOEnv, rgb: np.ndarray | None = None, depth: np.ndarray | None = None
) -> dict | None:
    """Estimate cube center from its color pixels and metric wrist depth."""
    if rgb is None or depth is None:
        rgb, depth = _capture_wrist_rgbd(env)
    component = _largest_component(_cube_color_mask(rgb, env.color_rgb))
    if component is None:
        return None

    rows = component[:, 0]
    cols = component[:, 1]
    valid_depth = depth[rows, cols].astype(np.float64)
    valid = np.isfinite(valid_depth) & (valid_depth > 0.04) & (valid_depth < 2.0)
    if int(np.count_nonzero(valid)) < MIN_COMPONENT_PIXELS:
        return None
    rows = rows[valid].astype(np.float64) + 0.5
    cols = cols[valid].astype(np.float64) + 0.5
    valid_depth = valid_depth[valid]

    height, width = depth.shape
    camera_id = env.camera_ids["wrist"]
    fy = 0.5 * height / np.tan(np.deg2rad(float(env.model.cam_fovy[camera_id])) / 2)
    fx = fy  # square 128x128 wrist image
    local = np.column_stack((
        (cols - width / 2) * valid_depth / fx,
        (height / 2 - rows) * valid_depth / fy,
        -valid_depth,
    ))
    camera_rotation = env.data.cam_xmat[camera_id].reshape(3, 3)
    world = local @ camera_rotation.T + env.data.cam_xpos[camera_id]

    # Use the median projected footprint for robust XY and the calibrated table
    # plane for Z. The color pixels, not simulator object coordinates, locate it.
    block_xyz = np.array([
        np.median(world[:, 0]),
        np.median(world[:, 1]),
        TABLE_TOP_Z + CUBE_HALF,
    ], dtype=np.float64)
    pixel = np.array([np.median(cols) - 0.5, np.median(rows) - 0.5])
    return {
        "center_xyz_m": block_xyz,
        "center_pixel_uv": pixel,
        "pixel_count": int(len(component)),
        "valid_depth_count": int(len(valid_depth)),
        "median_depth_m": float(np.median(valid_depth)),
    }


def _predict_pinch_z(env: ResidualACTPPOEnv, joint_target: np.ndarray) -> float:
    saved = env.data.qpos[env.qpos_adr].copy()
    env.data.qpos[env.qpos_adr] = joint_target
    mujoco.mj_forward(env.model, env.data)
    z = float(env._pickup_point()[2])
    env.data.qpos[env.qpos_adr] = saved
    mujoco.mj_forward(env.model, env.data)
    return z


def _plan_cartesian_path(
    env: ResidualACTPPOEnv,
    pinch_start: np.ndarray,
    pinch_target: np.ndarray,
    target_rotation: np.ndarray,
    pad_offset_local: np.ndarray,
) -> tuple[list[np.ndarray], float, float]:
    """Precompute seeded fixed-orientation IK targets along a short Cartesian path."""
    saved = env.data.qpos[env.qpos_adr].copy()
    distance = float(np.linalg.norm(pinch_target - pinch_start))
    count = max(1, int(np.ceil(distance / MAX_CARTESIAN_STEP_M)))
    targets: list[np.ndarray] = []
    max_position_error = 0.0
    max_rotation_error = 0.0
    seed = saved.copy()
    try:
        for index in range(1, count + 1):
            alpha = index / count
            pinch_waypoint = pinch_start + alpha * (pinch_target - pinch_start)
            site_target = pinch_waypoint - target_rotation @ pad_offset_local
            solution, position_error, rotation_error = solve_pose_ik(
                env.model,
                env.data,
                env.ee_site_id,
                site_target,
                target_rotation,
                seed,
                max_iterations=100,
                position_tolerance=0.0005,
                orientation_tolerance=0.005,
            )
            if position_error > 0.006 or rotation_error > 0.03:
                raise RuntimeError(
                    f"IK waypoint residuals are too large: {position_error:.4f} m, "
                    f"{rotation_error:.4f} rad"
                )
            targets.append(solution.copy())
            seed = solution
            max_position_error = max(max_position_error, float(position_error))
            max_rotation_error = max(max_rotation_error, float(rotation_error))
    finally:
        env.data.qpos[env.qpos_adr] = saved
        mujoco.mj_forward(env.model, env.data)
    return targets, max_position_error, max_rotation_error


def _append_frame(writer, images: dict[str, np.ndarray], state: dict) -> None:
    height, width = images["front"].shape[:2]
    canvas = Image.new("RGB", (3 * width, height + 34), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    mode = state.get("stage", "policy")
    detect = state.get("detection")
    summary = f"CONTROL: {mode.upper()}"
    if detect is not None:
        err = state.get("visual_xy_error_m")
        summary += f"   cube px=({detect['center_pixel_uv'][0]:.0f},{detect['center_pixel_uv'][1]:.0f})"
        if err is not None:
            summary += f"   XY err={err * 100:.1f} cm"
    draw.text((5, 4), summary, fill=(245, 245, 245))
    for panel, (camera, label) in enumerate(VIDEO_CAMERAS):
        draw.text((panel * width + 5, 18), label, fill=(255, 255, 255))
        image = Image.fromarray(images[camera])
        canvas.paste(image, (panel * width, 34))
        if camera == "wrist" and detect is not None:
            u, v = detect["center_pixel_uv"]
            x0, y0 = panel * width + u, v + 34
            draw.ellipse((x0 - 5, y0 - 5, x0 + 5, y0 + 5), outline=(40, 255, 70), width=2)
    writer.append_data(np.asarray(canvas))


def _run_episode(
    env: ResidualACTPPOEnv,
    residual_policy,
    *,
    color: str,
    seed: int,
    output_video: Path,
    wrist_override: bool,
    episode_steps: int,
    trigger_center_radius_m: float,
    policy_name: str = "residual",
    start_xy: tuple[float, float] | None = None,
) -> tuple[dict, list[dict], list[dict]]:
    options = {"color": color}
    if start_xy is not None:
        options["start_xy"] = start_xy
    obs, reset_info = env.reset(seed=seed, options=options)
    state = {
        "stage": "policy",
        "override_attempted": False,
        "takeover_step": None,
        "takeover_count": 0,
        "lost_vision_count": 0,
        "xy_aligned_streak": 0,
        "joint_waypoints": [],
        "waypoint_index": 0,
        "block_xyz": None,
        "detection": None,
        "target_rotation": None,
        "pad_offset_local": None,
        "hold_z": None,
        "target_grasp_z": None,
        "events": [],
        "last_visual_xy_error_m": None,
    }
    events: list[dict] = []
    action_rows: list[dict] = []
    video = imageio.get_writer(
        output_video,
        fps=VIDEO_FPS,
        codec="libx264",
        quality=7,
        macro_block_size=1,
    )
    if env.last_camera_images:
        _append_frame(video, env.last_camera_images, state)

    try:
        for step_index in range(episode_steps):
            original_base_action, gripper_scores = env._base_action()
            if residual_policy is None:
                policy_action = np.zeros(7, dtype=np.float32)
            else:
                policy_action, _ = residual_policy.predict(obs, deterministic=True)
                policy_action = np.asarray(policy_action, dtype=np.float32)

            detection = None
            current_pinch = env._pickup_point().copy()
            joint_delta = np.clip(
                np.clip(policy_action[:6], -1.0, 1.0)
                * env.residual_joint_multiplier * env.residual_joint_scale_rad,
                -env.residual_joint_scale_rad,
                env.residual_joint_scale_rad,
            )
            candidate_q = original_base_action[:6] + joint_delta
            candidate_pinch_z = _predict_pinch_z(env, candidate_q)
            predicted_descend = candidate_pinch_z < current_pinch[2] - 0.0025
            close_lookahead = bool(original_base_action[6] >= 0.5)

            if (wrist_override and state["stage"] == "policy"
                    and not state["override_attempted"]
                    and not env.ever_held and not env.lifted
                    and env.gripper_state < 0.5 and (
                predicted_descend or close_lookahead
            )):
                detection = detect_cube_rgbd(env)
                if detection is not None:
                    state["detection"] = detection
                    state["block_xyz"] = detection["center_xyz_m"].copy()
                    block_xy_error = float(np.linalg.norm(
                        current_pinch[:2] - state["block_xyz"][:2]
                    ))
                    target_z = float(state["block_xyz"][2] + GRASP_CLEARANCE_M)
                    if (block_xy_error <= trigger_center_radius_m
                            and current_pinch[2] > target_z + 0.012):
                        state["stage"] = "align_xy"
                        state["override_attempted"] = True
                        state["takeover_step"] = step_index
                        state["takeover_count"] = 0
                        state["xy_aligned_streak"] = 0
                        state["hold_z"] = float(current_pinch[2])
                        state["target_grasp_z"] = target_z
                        state["target_rotation"] = env.data.site_xmat[
                            env.ee_site_id
                        ].reshape(3, 3).copy()
                        state["pad_offset_local"] = state["target_rotation"].T @ (
                            env._pickup_point()
                            - env.data.site_xpos[env.ee_site_id]
                        )
                        xy_target = np.array([
                            state["block_xyz"][0],
                            state["block_xyz"][1],
                            state["hold_z"],
                        ])
                        state["joint_waypoints"], ik_position_error, ik_rotation_error = _plan_cartesian_path(
                            env, current_pinch, xy_target,
                            state["target_rotation"], state["pad_offset_local"],
                        )
                        state["waypoint_index"] = 0
                        events.append({
                            "event": "wrist_takeover_started",
                            "step": step_index,
                            "time_s": float(env.data.time),
                            "reason": "predicted_descent" if predicted_descend else "close_lookahead",
                            "block_estimate_xyz_m": state["block_xyz"].tolist(),
                            "visual_xy_error_m": block_xy_error,
                            "pixel": detection["center_pixel_uv"].tolist(),
                        })

            manual_target = None
            ik_position_error = None
            ik_rotation_error = None
            if wrist_override and state["stage"] in ("align_xy", "lower_z"):
                state["takeover_count"] += 1
                if state["stage"] == "align_xy":
                    if detection is None:
                        detection = detect_cube_rgbd(env)
                    if detection is not None:
                        proposed_xyz = detection["center_xyz_m"].copy()
                        if (state["block_xyz"] is None or np.linalg.norm(
                                proposed_xyz[:2] - state["block_xyz"][:2]
                        ) <= MAX_TRACK_JUMP_M):
                            state["detection"] = detection
                            state["block_xyz"] = proposed_xyz
                            state["lost_vision_count"] = 0
                        else:
                            detection = None
                            state["lost_vision_count"] += 1
                    else:
                        state["lost_vision_count"] += 1

                block_xyz = state["block_xyz"]
                if block_xyz is None or state["lost_vision_count"] > MAX_LOST_VISION_STEPS:
                    events.append({
                        "event": "wrist_takeover_aborted_vision_lost",
                        "step": step_index,
                        "time_s": float(env.data.time),
                    })
                    state["stage"] = "policy"
                elif state["takeover_count"] > MAX_TAKEOVER_STEPS:
                    events.append({
                        "event": "wrist_takeover_aborted_timeout",
                        "step": step_index,
                        "time_s": float(env.data.time),
                    })
                    state["stage"] = "policy"
                else:
                    visual_xy_error = float(np.linalg.norm(
                        env._pickup_point()[:2] - block_xyz[:2]
                    ))
                    state["visual_xy_error_m"] = visual_xy_error
                    if state["stage"] == "align_xy":
                        if visual_xy_error <= XY_ALIGN_TOLERANCE_M:
                            state["xy_aligned_streak"] += 1
                        else:
                            state["xy_aligned_streak"] = 0
                        if state["xy_aligned_streak"] >= 2:
                            state["stage"] = "lower_z"
                            state["locked_block_xyz"] = block_xyz.copy()
                            state["detection"] = None
                            lower_target = np.array([
                                block_xyz[0],
                                block_xyz[1],
                                max(block_xyz[2] + GRASP_CLEARANCE_M,
                                    TABLE_TOP_Z + CUBE_HALF + GRASP_CLEARANCE_M),
                            ])
                            state["joint_waypoints"], ik_position_error, ik_rotation_error = _plan_cartesian_path(
                                env, env._pickup_point().copy(), lower_target,
                                state["target_rotation"], state["pad_offset_local"],
                            )
                            state["waypoint_index"] = 0
                            events.append({
                                "event": "wrist_xy_alignment_reached",
                                "step": step_index,
                                "time_s": float(env.data.time),
                                "visual_xy_error_m": visual_xy_error,
                                "pixel": detection["center_pixel_uv"].tolist() if detection else None,
                            })

                        elif state["stage"] == "align_xy" and state["waypoint_index"] >= len(state["joint_waypoints"]):
                            xy_target = np.array([
                                block_xyz[0], block_xyz[1], state["hold_z"]
                            ])
                            state["joint_waypoints"], ik_position_error, ik_rotation_error = _plan_cartesian_path(
                                env, env._pickup_point().copy(), xy_target,
                                state["target_rotation"], state["pad_offset_local"],
                            )
                            state["waypoint_index"] = 0

                    if state["stage"] == "lower_z":
                        block_xyz = state["locked_block_xyz"]
                        target = np.array([
                            block_xyz[0],
                            block_xyz[1],
                            max(block_xyz[2] + GRASP_CLEARANCE_M,
                                TABLE_TOP_Z + CUBE_HALF + GRASP_CLEARANCE_M),
                        ])
                        full_error = float(np.linalg.norm(env._pickup_point() - target))
                        if full_error <= HANDOFF_TOLERANCE_M:
                            state["stage"] = "policy"
                            events.append({
                                "event": "wrist_handoff_to_policy",
                                "step": step_index,
                                "time_s": float(env.data.time),
                                "visual_xy_error_m": visual_xy_error,
                                "pinch_to_target_error_m": full_error,
                                "block_estimate_xyz_m": block_xyz.tolist(),
                            })
                        elif state["waypoint_index"] >= len(state["joint_waypoints"]):
                            state["joint_waypoints"], ik_position_error, ik_rotation_error = _plan_cartesian_path(
                                env, env._pickup_point().copy(), target,
                                state["target_rotation"], state["pad_offset_local"],
                            )
                            state["waypoint_index"] = 0

                    if state["stage"] in ("align_xy", "lower_z"):
                        if state["waypoint_index"] < len(state["joint_waypoints"]):
                            manual_target = state["joint_waypoints"][state["waypoint_index"]]
                            state["waypoint_index"] += 1
                        else:
                            manual_target = env.data.qpos[env.qpos_adr].copy()

            # Every environment step still runs through its normal episode and
            # contact accounting. During takeover its ACT base target is
            # replaced with our absolute IK target and PPO residuals are zero.
            takeover = (wrist_override and state["stage"] in ("align_xy", "lower_z")
                        and manual_target is not None)
            if takeover:
                control_base = np.concatenate((manual_target, np.array([0.0], dtype=np.float32)))
                env_action = np.zeros(7, dtype=np.float32)
            else:
                control_base = original_base_action
                env_action = policy_action

            env._base_action = lambda base=control_base, scores=gripper_scores: (
                base.astype(np.float32, copy=True), scores.copy()
            )
            try:
                obs, reward, terminated, truncated, info = env.step(env_action)
            finally:
                del env._base_action

            action_rows.append({
                "step": step_index,
                "time_s": float(env.data.time),
                "control_mode": state["stage"],
                "takeover_active": bool(takeover),
                "takeover_step_count": int(state["takeover_count"]),
                "policy_action": policy_action.tolist(),
                "base_close_lookahead": close_lookahead,
                "predicted_pinch_z_m": candidate_pinch_z,
                "current_pinch_xyz_m": current_pinch.tolist(),
                "block_estimate_xyz_m": state["block_xyz"].tolist() if state["block_xyz"] is not None else None,
                "block_pixel_uv": state["detection"]["center_pixel_uv"].tolist() if state["detection"] is not None else None,
                "block_mask_pixel_count": state["detection"]["pixel_count"] if state["detection"] is not None else 0,
                "visual_xy_error_m": state.get("visual_xy_error_m"),
                "ik_position_error_m": float(ik_position_error) if takeover and ik_position_error is not None else None,
                "ik_rotation_error_rad": float(ik_rotation_error) if takeover and ik_rotation_error is not None else None,
                "applied_joint_target_rad": control_base[:6].tolist(),
                "gripper_closed": bool(env.gripper_state >= 0.5),
                "robot_table_contact": bool(info.get("robot_table_contact", False)),
                "robot_block_contact": bool(info.get("robot_block_contact", False)),
                "lifted": bool(info.get("lifted", False)),
                "success": bool(info.get("success", False)),
                "reward": float(reward),
            })

            if step_index % VIDEO_FRAME_STRIDE == 0:
                _append_frame(video, env.last_camera_images, state)
            now = float(env.data.time)
            for key, event in (
                ("robot_block_contact", "block_contact"),
                ("lifted", "block_lifted"),
                ("left_black_area", "left_black_area"),
                ("entered_target", "entered_target"),
                ("success", "success"),
            ):
                if info.get(key) and not any(item.get("event") == event for item in events):
                    events.append({"event": event, "step": step_index, "time_s": now})
            if terminated or truncated:
                break
        terminal = info.get("episode_metrics", info)
    finally:
        video.close()

    result = {
        **terminal,
        "color": color,
        "seed": seed,
        "start_xy": reset_info["start_xy"],
        "policy_mode": (
            f"{policy_name}_wrist_override" if wrist_override
            else f"{policy_name}_unmodified"
        ),
        "wrist_override_events": events,
        "video_file": str(output_video),
    }
    return result, events, action_rows


def _serialize_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value) if isinstance(value, (list, dict)) else value
                for key, value in row.items()
            })


def run_evaluation(args: argparse.Namespace) -> dict:
    if args.act_device == "auto":
        act_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        act_device = args.act_device
    env = ResidualACTPPOEnv(
        checkpoint=args.act_checkpoint,
        grasp_rewards=True,
        pregrasp_rewards=True,
        seed=args.seed,
        max_episode_steps=args.episode_steps,
        position_noise_m=args.position_noise,
        colors=COLORS[:2],
        act_device=act_device,
        residual_joint_scale_rad=0.03,
        residual_joint_multiplier=1.3,
        gripper_override_threshold=0.55,
        gripper_override_steps=2,
        joint_residual_penalty=0.02,
        gripper_residual_penalty=0.015,
        pregrasp_hover_m=0.05,
        pregrasp_far_radius_m=1.2,
        pregrasp_near_radius_m=0.01,
        pregrasp_far_weight=0.5,
        pregrasp_near_weight=4.0,
        grasp_far_radius_m=0.8,
        grasp_near_radius_m=0.04,
        grasp_far_weight=0.25,
        grasp_near_weight=0.75,
        stable_grasp_bonus=2.0,
        grasp_attempt_radius_m=0.10,
        grasp_attempt_timeout_s=0.60,
    )
    residual_policy = PPO.load(str(args.residual_checkpoint), device="cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    video_dir = args.output / "rollout_videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    episodes: list[dict] = []
    event_rows: list[dict] = []
    action_rows: list[dict] = []
    try:
        case_index = 0
        for color in COLORS[:2]:
            for replicate in range(args.episodes_per_color):
                seed = args.seed + case_index
                case_index += 1
                for use_override in (False, True):
                    label = "wrist_override" if use_override else "raw_residual"
                    video_path = video_dir / f"case_{case_index:02d}_{color}_seed_{seed}_{label}.mp4"
                    print(f"Starting {color} case {replicate + 1}/{args.episodes_per_color}: {label}", flush=True)
                    result, events, diagnostics = _run_episode(
                        env,
                        residual_policy,
                        color=color,
                        seed=seed,
                        output_video=video_path,
                        wrist_override=use_override,
                        episode_steps=args.episode_steps,
                        trigger_center_radius_m=args.trigger_center_radius_m,
                        policy_name="residual",
                    )
                    result["case"] = case_index
                    episodes.append(result)
                    event_rows.extend({
                        "case": case_index, "color": color, "seed": seed,
                        "policy_mode": result["policy_mode"], **event,
                    } for event in events)
                    action_rows.extend({
                        "case": case_index, "color": color, "seed": seed,
                        "policy_mode": result["policy_mode"], **row,
                    } for row in diagnostics)
                    print(
                        f"  {label}: success={result.get('success')}, "
                        f"lifted={result.get('lifted')}, "
                        f"takeovers={sum(event.get('event') == 'wrist_takeover_started' for event in events)}, "
                        f"video={video_path.name}",
                        flush=True,
                    )
    finally:
        env.close()

    _serialize_csv(args.output / "episodes.csv", episodes)
    _serialize_csv(args.output / "events.csv", event_rows)
    _serialize_csv(args.output / "action_diagnostics.csv", action_rows)
    summary = {
        "episodes_per_color": args.episodes_per_color,
        "seed_base": args.seed,
        "position_noise_m": args.position_noise,
        "residual_checkpoint": str(args.residual_checkpoint.resolve()),
        "frozen_act_checkpoint": str(args.act_checkpoint.resolve()),
        "control": {
            "trigger": f"predicted pinch descent >=2.5 mm or ACT 4-step close lookahead, with a visible cube within {args.trigger_center_radius_m:.3f} m XY and pinch above grasp height",
            "trigger_center_radius_m": args.trigger_center_radius_m,
            "visual_servo": "segment cube color in wrist RGB, back-project metric depth, track and align the cube center to the pad midpoint in XY, lock the aligned XY target, lower in bounded Cartesian increments while holding wrist orientation, then hand back",
            "handoff_tolerance_m": HANDOFF_TOLERANCE_M,
            "xy_alignment_tolerance_m": XY_ALIGN_TOLERANCE_M,
            "grasp_clearance_m": GRASP_CLEARANCE_M,
            "cartesian_step_limit_m": MAX_CARTESIAN_STEP_M,
            "object_track_jump_limit_m": MAX_TRACK_JUMP_M,
            "max_takeover_steps": MAX_TAKEOVER_STEPS,
        },
        "policy_modes": {
            mode: {
                "episodes": sum(row["policy_mode"] == mode for row in episodes),
                "successes": sum(bool(row.get("success")) for row in episodes if row["policy_mode"] == mode),
                "lifts": sum(bool(row.get("lifted")) for row in episodes if row["policy_mode"] == mode),
                "left_black_area": sum(bool(row.get("left_black_area")) for row in episodes if row["policy_mode"] == mode),
                "entered_target": sum(bool(row.get("entered_target")) for row in episodes if row["policy_mode"] == mode),
                "robot_table_contact": sum(bool(row.get("robot_table_contact")) for row in episodes if row["policy_mode"] == mode),
            }
            for mode in ("residual_unmodified", "residual_wrist_override")
        },
        "episodes_csv": str((args.output / "episodes.csv").resolve()),
        "events_csv": str((args.output / "events.csv").resolve()),
        "action_diagnostics_csv": str((args.output / "action_diagnostics.csv").resolve()),
        "rollout_video_dir": str(video_dir.resolve()),
        "rollout_videos": len(episodes),
        "episodes": episodes,
    }
    (args.output / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(
    *, default_trigger_center_radius_m: float = 0.24,
    default_episodes_per_color: int = 1,
    default_output: Path | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--residual-checkpoint", type=Path, default=DEFAULT_RESIDUAL)
    parser.add_argument("--act-checkpoint", type=Path, default=DEFAULT_ACT)
    parser.add_argument(
        "--output", type=Path,
        default=default_output or (
            ROOT / "checkpoints" / "residual_ppo_pregrasp_1cm_from400_50ep"
            / "wrist_override_eval"
        ),
    )
    parser.add_argument("--episodes-per-color", type=int, default=default_episodes_per_color)
    parser.add_argument("--episode-steps", type=int, default=375)
    parser.add_argument("--position-noise", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261400)
    parser.add_argument(
        "--trigger-center-radius-m", type=float,
        default=default_trigger_center_radius_m,
        help="Only take over when wrist-RGBD block center is this close to the pad midpoint in XY",
    )
    parser.add_argument("--act-device", choices=("cpu", "cuda", "auto"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if (args.episodes_per_color < 1 or args.episode_steps < 1
            or args.trigger_center_radius_m <= 0):
        raise SystemExit("episodes-per-color, episode-steps, and trigger-center-radius-m must be positive")
    if not args.residual_checkpoint.is_file():
        raise SystemExit(f"Residual checkpoint not found: {args.residual_checkpoint}")
    if not args.act_checkpoint.is_file():
        raise SystemExit(f"Frozen ACT checkpoint not found: {args.act_checkpoint}")
    summary = run_evaluation(args)
    for mode, values in summary["policy_modes"].items():
        print(
            f"{mode}: {values['successes']}/{values['episodes']} placed, "
            f"{values['lifts']} lifted, {values['robot_table_contact']} robot-table contacts"
        )
    print(f"Results saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
