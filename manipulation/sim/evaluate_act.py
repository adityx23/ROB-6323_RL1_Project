"""Evaluate a trained ACT position policy on repeated red-cube episodes."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import mujoco
import numpy as np
import torch
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.act_adapter import CAMERA_NAMES, TemporalActionEnsembler, load_adapter
from sim.collect_pick_place_dataset import DEMOS
from sim.position_controller import GripperCommand, PositionCommand, UR5ePositionController
from sim.run_mujoco import build_model
from sim.scene_objects import ColoredCube


TABLE_TOP_Z = 0.735
CUBE_HALF = 0.025
CUBE_START_XY = np.array([0.0, 0.0])
BLACK_CENTER = np.array([0.0, 0.0])
BLACK_SIZE = np.array([0.43, 0.68])
RED_CENTER = np.array([-0.63, -0.48])
RED_SIZE = np.array([0.22, 0.27])
BLUE_CENTER = np.array([-0.63, 0.48])
BLUE_SIZE = np.array([0.26, 0.27])


def aabb_overlaps(center: np.ndarray, half_extent: np.ndarray,
                  area_center: np.ndarray, area_size: np.ndarray) -> bool:
    low = center[:2] - half_extent[:2]
    high = center[:2] + half_extent[:2]
    area_low = area_center - area_size / 2
    area_high = area_center + area_size / 2
    return bool(np.all(high >= area_low) and np.all(low <= area_high))


def cube_world_aabb(model: mujoco.MjModel, data: mujoco.MjData,
                    body_id: int) -> tuple[np.ndarray, np.ndarray]:
    rotation = data.xmat[body_id].reshape(3, 3)
    half_extent = np.abs(rotation) @ np.full(3, CUBE_HALF)
    return data.xpos[body_id].copy(), half_extent


def parse_start_positions(value: str) -> list[tuple[float, float]]:
    """Parse semicolon-delimited world offsets such as ``0,0;-0.05,0.05``."""
    try:
        positions = []
        for item in value.split(";"):
            x_text, y_text = item.split(",")
            positions.append((float(x_text), float(y_text)))
        if not positions:
            raise ValueError
        return positions
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "start positions must be semicolon-delimited x,y pairs"
        ) from exc


def checkpoint_reference_action_shift(checkpoint: Path) -> int:
    """Read the source dataset timing convention stored with an ACT checkpoint."""
    package = torch.load(checkpoint, map_location="cpu", weights_only=False)
    dataset_dir = Path(package.get("training_config", {}).get("dataset_dir", ""))
    metadata_paths = (dataset_dir / "act_dataset.json", dataset_dir / "metadata.json") if str(dataset_dir) else ()
    metadata_path = next((path for path in metadata_paths if path.is_file()), None)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path else {}
    aligned = (
        metadata.get("action_timing") == "source row t+1 drives interval after observation t"
        or metadata.get("action_alignment")
        == "action[t] is measured joint position and gripper state from observation t+1"
    )
    return 1 if aligned else 0


def choose_gripper_command(
    strategy: str,
    chunk_scores: np.ndarray,
    previous_command: int,
    lookahead_steps: int,
    state: dict,
) -> tuple[int, int | None, int]:
    """Apply an inference-only gripper rule to one ACT chunk.

    ``state`` is episode-local and tracks only debounce/hysteresis state.
    The returned offset is the first selected close prediction, if any.
    """
    scores = np.asarray(chunk_scores, dtype=np.float32).reshape(-1)
    horizon = min(lookahead_steps + 1, len(scores))
    window = scores[:horizon]
    raw = int(scores[0] >= 0.5)
    selected_close = np.flatnonzero(window >= 0.5)
    selected_offset = int(selected_close[0]) if selected_close.size else None

    if strategy == "raw_current":
        command = raw
    elif strategy in ("lookahead_any_3", "lookahead_any_7"):
        command = int(selected_offset is not None)
    elif strategy == "lookahead_consecutive_2":
        close_pairs = np.flatnonzero((window[:-1] >= 0.5) & (window[1:] >= 0.5))
        open_pairs = np.flatnonzero((window[:-1] < 0.5) & (window[1:] < 0.5))
        if close_pairs.size:
            selected_offset = int(close_pairs[0])
            command = 1
        elif open_pairs.size:
            command = 0
            selected_offset = None
        else:
            command = previous_command
            selected_offset = None
    elif strategy == "lookahead_majority_4":
        command = int(np.count_nonzero(window >= 0.5) * 2 >= len(window))
    elif strategy == "hysteresis_current":
        if previous_command == 0 and scores[0] >= 0.60:
            command = 1
        elif previous_command == 1 and scores[0] <= 0.40:
            command = 0
        else:
            command = previous_command
    elif strategy == "temporal_ensemble_current":
        command = int(state["temporal_ensemble_score"] >= 0.5)
    elif strategy == "debounce_2_current":
        if raw == previous_command:
            state["candidate"] = raw
            state["candidate_steps"] = 0
            command = previous_command
        else:
            if state.get("candidate") == raw:
                state["candidate_steps"] = state.get("candidate_steps", 0) + 1
            else:
                state["candidate"] = raw
                state["candidate_steps"] = 1
            command = raw if state["candidate_steps"] >= 2 else previous_command
    elif strategy == "close_latch_open_2_current":
        if previous_command == 0:
            command = int(selected_offset is not None)
            state["open_steps"] = 0
        elif raw == 0:
            state["open_steps"] = state.get("open_steps", 0) + 1
            command = 0 if state["open_steps"] >= 2 else 1
        else:
            state["open_steps"] = 0
            command = 1
    else:
        raise ValueError(f"unknown gripper strategy: {strategy}")

    return int(command), selected_offset, raw


def run_episode(
    episode_index: int,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    policy,
    controller: UR5ePositionController,
    camera_ids: dict[str, int],
    joint_qpos_addresses: np.ndarray,
    cube_body_id: int,
    cube_qpos_address: int,
    cube_dof_address: int,
    cube_start_xy: np.ndarray,
    case_name: str,
    max_seconds: float,
    steps_per_action: int,
    control_rate: float,
    gripper_lookahead_steps: int,
    gripper_strategy: str,
    reference_episode: dict[str, np.ndarray] | None,
    step_log_rows: list[dict],
    target_area: str,
    target_center: np.ndarray,
    target_size: np.ndarray,
    video_writer=None,
) -> dict:
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qpos[cube_qpos_address:cube_qpos_address + 3] = [
        float(cube_start_xy[0]), float(cube_start_xy[1]), TABLE_TOP_Z + CUBE_HALF
    ]
    data.qpos[cube_qpos_address + 3:cube_qpos_address + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[cube_dof_address:cube_dof_address + 6] = 0.0
    mujoco.mj_forward(model, data)
    initial_q = data.qpos[joint_qpos_addresses].copy()
    gripper_state = 0.0
    last_gripper_command = 0
    gripper_rule_state: dict = {}
    controller.apply(data, PositionCommand(initial_q, GripperCommand.OPEN))
    ensemble = TemporalActionEnsembler(policy.model.num_queries, decay=0.01)

    lifted = False
    left_black = False
    entered_blue = False
    entered_red = False
    entered_target = False
    success_placed_area = None
    lift_time = None
    left_black_time = None
    blue_time = None
    red_time = None
    target_entry_time = None
    success = False
    success_time = None
    steps = 0
    table_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table")
    pinch_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper_pinch")
    initial_cube_center, _ = cube_world_aabb(model, data, cube_body_id)
    previous_cube_xy = initial_cube_center[:2].copy()
    block_path_m = 0.0
    max_block_displacement_m = 0.0
    first_block_motion_time = None
    contact_instance_counts = {"robot_block": 0, "robot_table": 0, "block_table": 0}
    contact_pairs_seen: set[tuple[str, str, str]] = set()
    events: list[dict] = []

    def log_event(event_type: str, event_time: float, **details) -> None:
        events.append({"event": event_type, "time_s": float(event_time), **details})

    while data.time < max_seconds and not success:
        image_observations = {}
        for camera_name in CAMERA_NAMES:
            renderer.update_scene(data, camera=camera_ids[camera_name])
            image_observations[camera_name] = renderer.render().copy()
        if video_writer is not None:
            panel_width = image_observations["front"].shape[1]
            panel_height = image_observations["front"].shape[0]
            header_height = 22
            composite = Image.new(
                "RGB", (panel_width * 3, panel_height + header_height), (20, 20, 20)
            )
            draw = ImageDraw.Draw(composite)
            for panel_index, (camera_name, label) in enumerate(
                (("front", "FRONT"), ("side", "SIDE"), ("wrist", "WRIST"))
            ):
                x = panel_index * panel_width
                draw.text((x + 5, 4), label, fill=(255, 255, 255), font=ImageFont.load_default())
                composite.paste(Image.fromarray(image_observations[camera_name]), (x, header_height))
            video_writer.append_data(np.asarray(composite))
        joint_angles = data.qpos[joint_qpos_addresses].copy()
        predicted_chunk = policy.predict_chunk_continuous(
            image_observations, joint_angles, gripper_state
        )
        ensembled_action, ensemble_stats = ensemble.aggregate(predicted_chunk)
        temporal_gripper_score = ensemble.aggregate_gripper_score()
        gripper_rule_state["temporal_ensemble_score"] = temporal_gripper_score
        lookahead_end = min(gripper_lookahead_steps + 1, len(predicted_chunk))
        lookahead_scores = predicted_chunk[:lookahead_end, 6]
        gripper_command, selected_close_offset, raw_gripper_command = choose_gripper_command(
            gripper_strategy, predicted_chunk[:, 6], last_gripper_command,
            gripper_lookahead_steps, gripper_rule_state,
        )
        ensembled_action[6] = float(gripper_command)
        command = policy.to_position_command(ensembled_action)
        if int(command.gripper) != last_gripper_command:
            log_event(
                "gripper_close_commanded" if int(command.gripper) else "gripper_open_commanded",
                float(data.time),
                selected_chunk_offset=selected_close_offset,
                strategy=gripper_strategy,
                selected_gripper_score=(
                    float(predicted_chunk[selected_close_offset, 6])
                    if selected_close_offset is not None else float(predicted_chunk[0, 6])
                ),
            )
            last_gripper_command = int(command.gripper)
        ref_index = ""
        reference_valid = False
        reference_phase = "no_reference"
        reference_action = None
        reference_qpos = None
        raw_rmse = ensemble_rmse = measured_rmse = ""
        if reference_episode is not None:
            ref_index = int(np.searchsorted(
                reference_episode["timestamps"], float(data.time), side="right"
            ) - 1)
            ref_index = min(max(ref_index, 0), len(reference_episode["action"]) - 1)
            reference_action = reference_episode["action"][ref_index]
            reference_qpos = reference_episode["qpos"][ref_index, :6]
            reference_valid = float(data.time) <= reference_episode["duration_s"] + 1e-6
            if reference_valid:
                reference_phase = str(reference_episode["phase"][ref_index])
                raw_residual = predicted_chunk[0, :6] - reference_action[:6]
                ensemble_residual = ensembled_action[:6] - reference_action[:6]
                measured_residual = joint_angles - reference_qpos
                raw_rmse = float(np.sqrt(np.mean(raw_residual ** 2)))
                ensemble_rmse = float(np.sqrt(np.mean(ensemble_residual ** 2)))
                measured_rmse = float(np.sqrt(np.mean(measured_residual ** 2)))
            else:
                raw_rmse = ensemble_rmse = measured_rmse = ""
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
        site_position = data.site_xpos[site_id].copy()
        pinch_position = data.site_xpos[pinch_site_id].copy()
        pinch_rotation = data.site_xmat[pinch_site_id].reshape(3, 3)
        cube_center, _ = cube_world_aabb(model, data, cube_body_id)
        cube_minus_pinch_world = cube_center - pinch_position
        cube_minus_pinch_local = pinch_rotation.T @ cube_minus_pinch_world
        step_log_rows.append({
            "episode": episode_index,
            "case": case_name,
            "block_start_x_m": float(cube_start_xy[0]),
            "block_start_y_m": float(cube_start_xy[1]),
            "step": steps // steps_per_action,
            "time_s": float(data.time),
            "reference_step": ref_index if reference_valid else "",
            "reference_valid": reference_valid,
            "reference_phase": reference_phase if reference_valid else ("after_demo" if reference_episode is not None else "no_reference"),
            "raw_action_vs_demo_rmse_rad": raw_rmse,
            "ensembled_action_vs_demo_rmse_rad": ensemble_rmse,
            "measured_qpos_vs_demo_rmse_rad": measured_rmse,
            "ensemble_candidate_count": int(ensemble_stats["candidate_count"]),
            "ensemble_candidate_spread_rad": ensemble_stats["joint_candidate_spread_rad"],
            "fresh_vs_ensemble_delta_rad": ensemble_stats["fresh_vs_ensemble_delta_rad"],
            "gripper_command": int(command.gripper),
            "gripper_strategy": gripper_strategy,
            "gripper_raw_current_command": raw_gripper_command,
            "gripper_temporal_ensemble_score": temporal_gripper_score,
            "demo_gripper_observation": float(reference_episode["qpos"][ref_index, 6]) if reference_valid else "",
            "demo_gripper_action": float(reference_action[6]) if reference_valid else "",
            "gripper_current_error_vs_demo": int(raw_gripper_command != int(reference_action[6])) if reference_valid else "",
            "gripper_lookahead_steps": gripper_lookahead_steps,
            "gripper_selected_close_offset": selected_close_offset if selected_close_offset is not None else "",
            "gripper_current_score": float(lookahead_scores[0]),
            "gripper_max_lookahead_score": float(np.max(lookahead_scores)),
            **{f"gripper_score_offset_{i}": float(predicted_chunk[i, 6]) for i in range(len(predicted_chunk))},
            **{f"demo_gripper_action_offset_{i}": float(reference_episode["action"][min(ref_index + i, len(reference_episode["action"]) - 1), 6]) if reference_valid else "" for i in range(len(predicted_chunk))},
            **{f"raw_action_offset_{i}_j{j+1}_rad": float(predicted_chunk[i, j]) for i in range(len(predicted_chunk)) for j in range(6)},
            **{f"demo_action_offset_{i}_j{j+1}_rad": float(reference_episode["action"][min(ref_index + i, len(reference_episode["action"]) - 1), j]) if reference_valid else "" for i in range(len(predicted_chunk)) for j in range(6)},
            **{f"action_offset_{i}_vs_demo_rmse_rad": float(np.sqrt(np.mean((predicted_chunk[i, :6] - reference_episode["action"][min(ref_index + i, len(reference_episode["action"]) - 1), :6]) ** 2))) if reference_valid else "" for i in range(len(predicted_chunk))},
            "cube_x_m": float(cube_center[0]),
            "cube_y_m": float(cube_center[1]),
            "cube_z_m": float(cube_center[2]),
            "ee_x_m": float(site_position[0]),
            "ee_y_m": float(site_position[1]),
            "ee_z_m": float(site_position[2]),
            "pinch_x_m": float(pinch_position[0]),
            "pinch_y_m": float(pinch_position[1]),
            "pinch_z_m": float(pinch_position[2]),
            "cube_minus_pinch_world_x_m": float(cube_minus_pinch_world[0]),
            "cube_minus_pinch_world_y_m": float(cube_minus_pinch_world[1]),
            "cube_minus_pinch_world_z_m": float(cube_minus_pinch_world[2]),
            "cube_minus_pinch_local_x_m": float(cube_minus_pinch_local[0]),
            "cube_minus_pinch_local_y_m": float(cube_minus_pinch_local[1]),
            "cube_minus_pinch_local_z_m": float(cube_minus_pinch_local[2]),
            "block_planar_displacement_m": float(np.linalg.norm(cube_center[:2] - initial_cube_center[:2])),
            "block_path_length_m": float(block_path_m),
            "robot_block_contact_instances": contact_instance_counts["robot_block"],
            "robot_table_contact_instances": contact_instance_counts["robot_table"],
            "block_table_contact_instances": contact_instance_counts["block_table"],
            **{f"measured_j{i+1}_rad": float(joint_angles[i]) for i in range(6)},
            **{f"demo_qpos_j{i+1}_rad": float(reference_qpos[i]) if reference_valid else "" for i in range(6)},
            **{f"demo_action_j{i+1}_rad": float(reference_action[i]) if reference_valid else "" for i in range(6)},
            **{f"raw_action_j{i+1}_rad": float(predicted_chunk[0, i]) for i in range(6)},
            **{f"ensemble_action_j{i+1}_rad": float(ensembled_action[i]) for i in range(6)},
        })
        controller.apply(data, command)
        gripper_state = float(command.gripper)

        interval_contact_counts = {"robot_block": 0, "robot_table": 0, "block_table": 0}
        interval_pad_force_peak = {"left": 0.0, "right": 0.0}
        for _ in range(steps_per_action):
            pad_force_this_sim_step = {"left": 0.0, "right": 0.0}
            mujoco.mj_step(model, data)
            steps += 1
            center, half_extent = cube_world_aabb(model, data, cube_body_id)
            bottom_z = center[2] - half_extent[2]
            now = float(data.time)

            planar_step = float(np.linalg.norm(center[:2] - previous_cube_xy))
            block_path_m += planar_step
            previous_cube_xy = center[:2].copy()
            displacement = float(np.linalg.norm(center[:2] - initial_cube_center[:2]))
            max_block_displacement_m = max(max_block_displacement_m, displacement)
            if first_block_motion_time is None and displacement >= 0.005:
                first_block_motion_time = now
                log_event("block_moved_5mm", now, planar_displacement_m=displacement)
            if displacement >= 0.10 and not any(e["event"] == "block_traveled_10cm" for e in events):
                log_event("block_traveled_10cm", now, planar_displacement_m=displacement)

            # MuJoCo contact pairs, grouped by the robot, table, and task block.
            pair_names_this_step: set[tuple[str, str, str]] = set()
            for contact_index in range(data.ncon):
                contact = data.contact[contact_index]
                geom_a, geom_b = int(contact.geom1), int(contact.geom2)
                body_a, body_b = int(model.geom_bodyid[geom_a]), int(model.geom_bodyid[geom_b])
                if body_a == cube_body_id or body_b == cube_body_id:
                    other_body = body_b if body_a == cube_body_id else body_a
                    category = "block_table" if other_body == table_body_id else (
                        "robot_block" if other_body not in (0, table_body_id) else None
                    )
                elif (body_a == table_body_id and body_b not in (0, table_body_id)) or (
                    body_b == table_body_id and body_a not in (0, table_body_id)
                ):
                    category = "robot_table"
                else:
                    category = None
                if category is None:
                    continue
                interval_contact_counts[category] += 1
                geom_a_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_a) or str(geom_a)
                geom_b_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_b) or str(geom_b)
                if body_a == cube_body_id or body_b == cube_body_id:
                    contact_geom = geom_b if body_a == cube_body_id else geom_a
                    contact_geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact_geom) or ""
                    side = "left" if "gripper_left_pad" in contact_geom_name else (
                        "right" if "gripper_right_pad" in contact_geom_name else None
                    )
                    if side is not None:
                        wrench = np.zeros(6, dtype=np.float64)
                        mujoco.mj_contactForce(model, data, contact_index, wrench)
                        pad_force_this_sim_step[side] += abs(float(wrench[0]))
                pair_names_this_step.add((category, geom_a_name, geom_b_name))
            for side in interval_pad_force_peak:
                interval_pad_force_peak[side] = max(
                    interval_pad_force_peak[side], pad_force_this_sim_step[side]
                )
            for category, geom_a_name, geom_b_name in pair_names_this_step:
                pair = (category, geom_a_name, geom_b_name)
                if pair not in contact_pairs_seen:
                    contact_pairs_seen.add(pair)
                    log_event(
                        f"first_{category}_contact_pair", now,
                        geom_a=geom_a_name, geom_b=geom_b_name,
                    )

            if not lifted and bottom_z > TABLE_TOP_Z + 0.012:
                lifted = True
                lift_time = now
                log_event("block_lifted_12mm", now, cube_bottom_z_m=float(bottom_z))
            if not left_black and not aabb_overlaps(center, half_extent, BLACK_CENTER, BLACK_SIZE):
                left_black = True
                left_black_time = now
            if not entered_red and aabb_overlaps(center, half_extent, RED_CENTER, RED_SIZE):
                entered_red = True
                red_time = now
                log_event("block_entered_red_area", now, cube_x_m=float(center[0]), cube_y_m=float(center[1]))
            if not entered_blue and aabb_overlaps(center, half_extent, BLUE_CENTER, BLUE_SIZE):
                entered_blue = True
                blue_time = now
                log_event("block_entered_blue_area", now, cube_x_m=float(center[0]), cube_y_m=float(center[1]))

            target_candidates = (
                (("red", RED_CENTER, RED_SIZE), ("blue", BLUE_CENTER, BLUE_SIZE))
                if target_area == "either"
                else ((target_area, target_center, target_size),)
            )
            target_hit = next((
                name for name, area_center, area_size in target_candidates
                if aabb_overlaps(center, half_extent, area_center, area_size)
            ), None)
            if not entered_target and target_hit is not None:
                entered_target = True
                target_entry_time = now
                log_event(f"block_entered_{target_hit}_target_area", now, cube_x_m=float(center[0]), cube_y_m=float(center[1]))

            # Success means the cube physically reaches tabletop height while
            # its footprint overlaps the red outlined placement area.
            touching_table = bottom_z <= TABLE_TOP_Z + 0.010
            in_target_area = target_hit is not None
            if touching_table and in_target_area:
                success = True
                success_time = now
                success_placed_area = target_hit
                log_event(f"block_successfully_placed_in_{target_hit}_area", now, cube_x_m=float(center[0]), cube_y_m=float(center[1]))
                break

        for category, count in interval_contact_counts.items():
            contact_instance_counts[category] += count
        if step_log_rows:
            step_log_rows[-1].update({
                f"{category}_contact_instances_this_control": count
                for category, count in interval_contact_counts.items()
            })
            step_log_rows[-1].update({
                "left_pad_normal_force_peak_N": interval_pad_force_peak["left"],
                "right_pad_normal_force_peak_N": interval_pad_force_peak["right"],
                "bilateral_pad_contact_this_control": (
                    interval_pad_force_peak["left"] > 0.01
                    and interval_pad_force_peak["right"] > 0.01
                ),
            })
            step_log_rows[-1].update({
                f"{category}_contact_instances_total": contact_instance_counts[category]
                for category in contact_instance_counts
            })
            step_log_rows[-1]["block_planar_displacement_m"] = float(np.linalg.norm(previous_cube_xy - initial_cube_center[:2]))
            step_log_rows[-1]["block_path_length_m"] = float(block_path_m)

    final_center, final_half_extent = cube_world_aabb(model, data, cube_body_id)
    result = {
        "episode": episode_index,
        "case": target_area,
        "success": success,
        "success_placed_area": success_placed_area,
        "duration_s": float(data.time),
        "failure_timeout": not success and data.time >= max_seconds,
        "block_lifted_from_table": lifted,
        "first_block_motion_time_s": first_block_motion_time,
        "max_block_planar_displacement_m": max_block_displacement_m,
        "block_planar_path_length_m": block_path_m,
        "robot_block_contact_instance_count": contact_instance_counts["robot_block"],
        "robot_table_contact_instance_count": contact_instance_counts["robot_table"],
        "block_table_contact_instance_count": contact_instance_counts["block_table"],
        "contact_pairs_seen": [
            {"category": category, "geom_a": geom_a, "geom_b": geom_b}
            for category, geom_a, geom_b in sorted(contact_pairs_seen)
        ],
        "events": events,
        "block_left_black_area": left_black,
        "block_entered_blue_area": entered_blue,
        "block_entered_red_area": entered_red,
        "block_entered_target_area": entered_target,
        "lift_time_s": lift_time,
        "left_black_area_time_s": left_black_time,
        "blue_area_entry_time_s": blue_time,
        "red_area_entry_time_s": red_time,
        "target_area_entry_time_s": target_entry_time,
        "success_time_s": success_time,
        "final_cube_x_m": float(final_center[0]),
        "final_cube_y_m": float(final_center[1]),
        "final_cube_z_m": float(final_center[2]),
        "final_cube_bottom_z_m": float(final_center[2] - final_half_extent[2]),
        "control_steps": steps,
        "video_file": None,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path,
        default=ROOT / "checkpoints" / "act_ur5e_bs4_100ep" / "policy_epoch_100.pt",
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--case", choices=tuple(item[0] for item in DEMOS) + ("green_ood",), default="red_center_to_red", help="One of the six scripted cases or a green-block OOD case.")
    parser.add_argument("--start-y-range", nargs=2, type=float, metavar=("START_M", "END_M"), default=None, help="Linearly sweep red-block start Y from START_M to END_M across the requested episodes.")
    parser.add_argument("--start-x-range", nargs=2, type=float, metavar=("START_M", "END_M"), default=None, help="Linearly sweep block start X from START_M to END_M across the requested episodes.")
    parser.add_argument("--start-positions", type=parse_start_positions, default=None, help="Explicit semicolon-delimited world XY offsets, e.g. '0,0;-0.05,-0.05;0.05,0.05'.")
    parser.add_argument("--random-start-square-half-width", type=float, default=None, help="Sample X and Y independently and uniformly from [-HALF_WIDTH, +HALF_WIDTH] m around the black-area center.")
    parser.add_argument("--seed", type=int, default=20261206, help="Seed for randomized block starts.")
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--control-rate", type=float, default=12.5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gripper-lookahead-steps", type=int, default=None, help="Use the earliest closed prediction among this many future chunk steps plus the current step.")
    parser.add_argument("--gripper-strategy", choices=("raw_current", "lookahead_any_3", "lookahead_any_7", "lookahead_consecutive_2", "lookahead_majority_4", "hysteresis_current", "temporal_ensemble_current", "debounce_2_current", "close_latch_open_2_current"), default="lookahead_any_3")
    parser.add_argument("--reference-demo", type=Path, default=None, help="Scripted reference; defaults to the selected case's demonstration.")
    parser.add_argument("--reference-action-shift", choices=("auto", "same", "next"), default="auto", help="Demo command row paired with each observation. auto reads the checkpoint's source dataset timing metadata.")
    parser.add_argument("--save-rollouts", type=int, default=0, help="Save this many episodes as synchronized FRONT|SIDE|WRIST videos.")
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "outputs" / "evaluations" / "act_ur5e_bs4_100ep_red_center",
    )
    args = parser.parse_args()
    if args.episodes < 1 or args.max_seconds <= 0 or args.control_rate <= 0 or args.save_rollouts < 0 or (args.gripper_lookahead_steps is not None and args.gripper_lookahead_steps < 0):
        parser.error("episodes, max-seconds, and control-rate must be positive; save-rollouts and gripper-lookahead-steps cannot be negative")
    if args.random_start_square_half_width is not None:
        if not 0 < args.random_start_square_half_width <= 0.18:
            parser.error("random-start-square-half-width must be in (0, 0.18] m")
        if args.start_x_range is not None or args.start_y_range is not None:
            parser.error("random start sampling cannot be combined with linear X/Y sweeps")
    if args.start_positions is not None:
        if len(args.start_positions) != args.episodes:
            parser.error("the number of explicit start positions must match --episodes")
        if (args.start_x_range is not None or args.start_y_range is not None
                or args.random_start_square_half_width is not None):
            parser.error("explicit start positions cannot be combined with random starts or linear sweeps")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {args.checkpoint}")

    if args.case == "green_ood":
        case_name, cube_color, target_area, pick_y = "green_ood", "green", "either", 0.0
    else:
        case_name, cube_color, target_area, pick_y = next(item for item in DEMOS if item[0] == args.case)
    target_center, target_size = (
        (RED_CENTER, RED_SIZE) if target_area in ("red", "either") else (BLUE_CENTER, BLUE_SIZE)
    )
    has_position_sweep = args.start_x_range is not None or args.start_y_range is not None
    has_random_start = args.random_start_square_half_width is not None
    has_explicit_starts = args.start_positions is not None
    if (args.reference_demo is None and case_name != "green_ood"
            and not has_position_sweep and not has_random_start):
        args.reference_demo = ROOT / "datasets" / "pick_place_v1" / f"{case_name}.npz"

    policy = load_adapter(args.checkpoint, args.device)
    reference_action_shift = (
        checkpoint_reference_action_shift(args.checkpoint)
        if args.reference_action_shift == "auto"
        else 1 if args.reference_action_shift == "next" else 0
    )
    if args.gripper_lookahead_steps is None:
        args.gripper_lookahead_steps = policy.gripper_lookahead_steps
    reference_episode = None
    if args.reference_demo is not None and args.reference_demo.is_file():
        with np.load(args.reference_demo) as ref:
            source_action = np.concatenate((
                ref["action_joint_position_rad"].astype(np.float32),
                ref["gripper_state"].astype(np.float32).reshape(-1, 1),
            ), axis=1)
            source_qpos = np.concatenate((
                ref["joint_position_rad"].astype(np.float32),
                ref["gripper_state"].astype(np.float32).reshape(-1, 1),
            ), axis=1)
            action_slice = slice(reference_action_shift, None)
            observation_slice = slice(None, -reference_action_shift or None)
            reference_episode = {
                # Preserve the checkpoint's exact source observation/action
                # pairing, whether same-row or next-row.
                "action": source_action[action_slice],
                "qpos": source_qpos[observation_slice],
                "phase": ref["phase"].astype("U24")[observation_slice],
                "timestamps": ref["timestamp_s"].astype(np.float64)[observation_slice],
                "duration_s": float(ref["timestamp_s"][-1]),
            }
    if has_explicit_starts:
        explicit_starts = np.asarray(args.start_positions, dtype=float)
        start_x_values, start_y_values = explicit_starts[:, 0], explicit_starts[:, 1]
    elif has_random_start:
        random_starts = np.random.default_rng(args.seed).uniform(
            -args.random_start_square_half_width,
            args.random_start_square_half_width,
            size=(args.episodes, 2),
        )
        start_x_values, start_y_values = random_starts[:, 0], random_starts[:, 1]
    else:
        start_y_values = (
            np.linspace(args.start_y_range[0], args.start_y_range[1], args.episodes).astype(float)
            if args.start_y_range is not None else np.full(args.episodes, pick_y, dtype=float)
        )
        start_x_values = (
            np.linspace(args.start_x_range[0], args.start_x_range[1], args.episodes).astype(float)
            if args.start_x_range is not None else np.zeros(args.episodes, dtype=float)
        )
    if np.any(np.abs(start_y_values) > 0.305):
        parser.error("start Y positions must keep the cube inside the black outline (absolute value <= 0.305 m)")
    if np.any(np.abs(start_x_values) > 0.18):
        parser.error("start X positions must keep the cube inside the black outline (absolute value <= 0.18 m)")
    model = build_model((ColoredCube(0.0, 0.0, cube_color, name="eval_cube"),))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    controller = UR5ePositionController(model)
    renderer = mujoco.Renderer(model, height=128, width=128)
    steps_per_action = max(1, round(1.0 / (args.control_rate * model.opt.timestep)))
    joint_ids = np.asarray([model.actuator_trnid[i, 0] for i in range(6)], dtype=int)
    joint_qpos_addresses = model.jnt_qposadr[joint_ids].astype(int)
    cube_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "eval_cube")
    if cube_body_id < 0:
        raise RuntimeError("Evaluation cube body was not found")
    cube_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "eval_cube_free")
    cube_qpos_address = int(model.jnt_qposadr[cube_joint_id])
    cube_dof_address = int(model.jnt_dofadr[cube_joint_id])
    camera_model_names = {
        "front": "observer_overview",
        "side": "observer_side",
        "wrist": "gripper_robot_rgbd",
    }
    camera_ids = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, model_name)
        for name, model_name in camera_model_names.items()
    }
    missing_cameras = [name for name, camera_id in camera_ids.items() if camera_id < 0]
    if missing_cameras:
        raise RuntimeError(f"Missing policy camera(s): {missing_cameras}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    video_dir = args.output_dir / "rollout_videos"
    if args.save_rollouts:
        video_dir.mkdir(parents=True, exist_ok=True)
    results = []
    step_log_rows: list[dict] = []
    wall_start = time.perf_counter()
    try:
        for episode_index in range(1, args.episodes + 1):
            episode_start_xy = np.array([
                start_x_values[episode_index - 1], start_y_values[episode_index - 1]
            ], dtype=float)
            video_path = None
            writer = None
            if episode_index <= args.save_rollouts:
                video_path = video_dir / f"rollout_{episode_index:03d}_three_views.mp4"
                writer = imageio.get_writer(
                    video_path,
                    fps=args.control_rate,
                    codec="libx264",
                    quality=8,
                    macro_block_size=1,
                )
            try:
                result = run_episode(
                    episode_index, model, data, renderer, policy, controller,
                    camera_ids, joint_qpos_addresses, cube_body_id,
                    cube_qpos_address, cube_dof_address, episode_start_xy, case_name,
                    args.max_seconds, steps_per_action, args.control_rate,
                    args.gripper_lookahead_steps, args.gripper_strategy, reference_episode, step_log_rows,
                    target_area, target_center, target_size, writer,
                )
                result.update({
                    "case_name": case_name,
                    "cube_color": cube_color,
                    "block_start_world_xy_m": episode_start_xy.tolist(),
                    "target_area": target_area,
                })
            finally:
                if writer is not None:
                    writer.close()
            if video_path is not None:
                result["video_file"] = str(video_path.resolve())
            results.append(result)
            print(
                f"Episode {episode_index:03d}/{args.episodes}: "
                f"{'SUCCESS' if result['success'] else 'FAIL'} at {result['duration_s']:.2f}s; "
                f"lifted={result['block_lifted_from_table']}, "
                f"left_black={result['block_left_black_area']}, "
                f"entered_blue={result['block_entered_blue_area']}",
                flush=True,
            )
    finally:
        renderer.close()

    wall_seconds = time.perf_counter() - wall_start
    success_count = sum(row["success"] for row in results)
    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "case": case_name,
        "cube_color": cube_color,
        "block_start_world_xy_m": [0.0, pick_y] if not has_position_sweep and not has_random_start and not has_explicit_starts else None,
        "block_start_explicit_positions_m": args.start_positions,
        "block_start_x_sweep_m": start_x_values.tolist() if args.start_x_range is not None else None,
        "block_start_y_sweep_m": start_y_values.tolist() if args.start_y_range is not None else None,
        "block_start_random_uniform_square_half_width_m": args.random_start_square_half_width,
        "random_seed": args.seed if has_random_start else None,
        "target_area": target_area,
        "target_center_world_xy_m": target_center.tolist(),
        "target_size_m": target_size.tolist(),
        "target_centers_world_xy_m": {
            "red": RED_CENTER.tolist(), "blue": BLUE_CENTER.tolist()
        } if target_area == "either" else {target_area: target_center.tolist()},
        "episodes_requested": args.episodes,
        "episodes_completed": len(results),
        "initial_block_world_xy_m": [0.0, pick_y] if not has_position_sweep and not has_random_start and not has_explicit_starts else None,
        "success_definition": (
            "green cube footprint overlaps either red or blue area while its bottom is within 1 cm of tabletop"
            if target_area == "either" else
            f"cube footprint overlaps {target_area} area while cube bottom is within 1 cm of tabletop"
        ),
        "success_placed_red_count": sum(e["success_placed_area"] == "red" for e in results),
        "success_placed_blue_count": sum(e["success_placed_area"] == "blue" for e in results),
        "max_simulation_seconds": args.max_seconds,
        "control_rate_hz": args.control_rate,
        "temporal_ensemble_decay": 0.01,
        "gripper_lookahead_steps": args.gripper_lookahead_steps,
        "gripper_strategy": args.gripper_strategy,
        "reference_demo": str(args.reference_demo.resolve()) if reference_episode is not None else None,
        "reference_action_shift": reference_action_shift,
        "successes": int(success_count),
        "success_rate": float(success_count / len(results)) if results else 0.0,
        "lifted_count": int(sum(row["block_lifted_from_table"] for row in results)),
        "left_black_area_count": int(sum(row["block_left_black_area"] for row in results)),
        "entered_blue_area_count": int(sum(row["block_entered_blue_area"] for row in results)),
        "entered_red_area_count": int(sum(row["block_entered_red_area"] for row in results)),
        "entered_target_area_count": int(sum(row["block_entered_target_area"] for row in results)),
        "wall_time_s": wall_seconds,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "episodes": results,
    }
    json_path = args.output_dir / "results.json"
    csv_path = args.output_dir / "episodes.csv"
    step_csv_path = args.output_dir / "step_diagnostics.csv"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    if step_log_rows:
        with step_csv_path.open("w", newline="", encoding="utf-8") as step_file:
            step_writer = csv.DictWriter(step_file, fieldnames=list(step_log_rows[0].keys()))
            step_writer.writeheader()
            step_writer.writerows(step_log_rows)

    print(
        f"Completed {len(results)} episodes: {success_count}/{len(results)} successes; "
        f"lifted={summary['lifted_count']}, left_black={summary['left_black_area_count']}, "
        f"entered_target={summary['entered_target_area_count']}; wall time {wall_seconds:.1f}s."
    )
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")
    if step_log_rows:
        print(f"Step diagnostics: {step_csv_path}")


if __name__ == "__main__":
    main()
