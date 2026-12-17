"""Convert the project's NPZ demonstrations to the original ACT HDF5 layout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "datasets" / "pick_place_v1"
DEFAULT_OUTPUT = ROOT / "datasets" / "act_hdf5_aligned"
CAMERAS = {
    "front": "image_observer_overview",
    "side": "image_observer_side",
    "wrist": "image_gripper_robot_rgbd",
}


def convert_episode(source_path: Path, output_path: Path) -> None:
    with np.load(source_path) as episode:
        joint_position = episode["joint_position_rad"].astype(np.float32)
        joint_velocity = np.gradient(
            joint_position, episode["timestamp_s"].astype(np.float64), axis=0
        ).astype(np.float32)
        gripper = episode["gripper_state"].astype(np.float32).reshape(-1, 1)
        qpos = np.concatenate((joint_position, gripper), axis=1)[:-1]
        qvel = np.concatenate((joint_velocity, np.zeros_like(gripper)), axis=1)
        action = np.concatenate(
            (episode["action_joint_position_rad"].astype(np.float32), gripper), axis=1
        )

        with h5py.File(output_path, "w") as root:
            root.attrs["sim"] = True
            root.attrs["source_episode"] = str(episode["demo_name"])
            root.attrs["source_format"] = "project_npz_v1"
            root.attrs["qvel_note"] = "finite-difference estimate from measured qpos; ACT baseline loader does not consume qvel"
            root.attrs["action_note"] = "six UR5e position targets in radians plus binary gripper command (0 open, 1 closed)"
            root.attrs["gripper_observation_note"] = "previous commanded gripper state; open at episode reset; action is current command"
            observations = root.create_group("observations")
            observations.create_dataset("qpos", data=qpos)
            observations.create_dataset("qvel", data=qvel[:-1])
            observations.create_dataset("timestamp_s", data=episode["timestamp_s"][:-1])
            observations.create_dataset("joint_torque_nm", data=episode["joint_torque_nm"][:-1])
            observations.create_dataset("cube_position_world_m", data=episode["cube_position_world_m"][:-1])
            observations.create_dataset("phase", data=episode["phase"][:-1].astype("S24"))
            images = observations.create_group("images")
            for camera_name, source_key in CAMERAS.items():
                images.create_dataset(
                    camera_name,
                    data=episode[source_key][:-1],
                    chunks=(1, 128, 128, 3),
                    compression="gzip",
                    compression_opts=1,
                    shuffle=True,
                )
            root.create_dataset("action_duration_s", data=np.diff(episode["timestamp_s"].astype(np.float64)))
            root.create_dataset("action", data=action[1:])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--combined-v3", action="store_true", help="Combine pick_place_v1 and pick_place_corners_v2 in canonical order")
    args = parser.parse_args()
    if args.combined_v3:
        sources = ((ROOT / "datasets" / "pick_place_v1", "v1"),
                   (ROOT / "datasets" / "pick_place_corners_v2", "corners_v2"))
    else:
        sources = ((args.input_dir, "single"),)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    converted = []
    for source_dir, source_label in sources:
        manifest_path = source_dir / "manifest.json"
        if not manifest_path.is_file():
            parser.error(f"dataset manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for episode in manifest["episodes"]:
            index = len(converted)
            source_path = source_dir / episode["file"]
            target_path = args.output_dir / f"episode_{index}.hdf5"
            convert_episode(source_path, target_path)
            converted.append({"source": episode["name"], "file": target_path.name,
                              "sample_count": episode["sample_count"] - 1, "source_dataset": source_label})
            print(f"{episode['name']} -> {target_path}")

    (args.output_dir / "act_dataset.json").write_text(
        json.dumps({
            "format": "original_ACT_HDF5",
            "episode_count": len(converted),
            "dataset_dir": str(args.output_dir.resolve()),
            "episode_order": converted,
            "gripper_observation": "previous command, open at episode reset",
            "action_timing": "source row t+1 drives interval after observation t",
            "camera_names": list(CAMERAS),
            "image_shape": [128, 128, 3],
            "state_dim": 7,
            "action_dim": 7,
            "episode_len_max": max(item["sample_count"] for item in converted),
        }, indent=2),
        encoding="utf-8",
    )
    print(f"Converted {len(converted)} episodes to {args.output_dir}")


if __name__ == "__main__":
    main()
