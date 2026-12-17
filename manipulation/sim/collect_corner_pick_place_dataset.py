"""Collect eight fresh corner-start UR5e pick-and-place demonstrations.

Each demonstration is generated from a new MuJoCo scene by the scripted IK
expert in ``collect_pick_place_dataset``. No existing dataset episode is read.
"""

from __future__ import annotations

import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from sim.collect_pick_place_dataset import CAMERAS, collect_episode


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "datasets" / "pick_place_corners_v2"
VIDEO_DIR = ROOT / "outputs" / "videos" / "pick_place_corners_v2"
VIDEO_FPS = 12.5
HEADER_HEIGHT = 22
CAMERA_LABELS = (
    ("image_observer_overview", "FRONT"),
    ("image_observer_side", "SIDE"),
    ("image_gripper_robot_rgbd", "WRIST"),
)

# Offsets from black-outline center, in meters: the four corners of a 10 cm
# square. The blue cube is the saturated blue, distinct from the light-blue
# component used on the robot.
CORNER_STARTS = (
    ("minus_x_minus_y", -0.05, -0.05),
    ("minus_x_plus_y", -0.05, 0.05),
    ("plus_x_minus_y", 0.05, -0.05),
    ("plus_x_plus_y", 0.05, 0.05),
)
DEMOS = tuple(
    (f"{color}_{corner}_to_{color}", color, color, x, y)
    for color in ("red", "blue")
    for corner, x, y in CORNER_STARTS
)


def stitch_episode(episode_path: Path, per_demo_path: Path, combined_writer) -> int:
    with np.load(episode_path) as archive:
        frames = [archive[key] for key, _ in CAMERA_LABELS]
        lengths = {len(array) for array in frames}
        if len(lengths) != 1:
            raise ValueError(f"Camera frames are not synchronized in {episode_path.name}")
        height, width = frames[0].shape[1:3]
        frame_count = len(frames[0])
        with imageio.get_writer(
            per_demo_path, fps=VIDEO_FPS, codec="libx264", quality=8,
            macro_block_size=1,
        ) as writer:
            for index in range(frame_count):
                canvas = Image.new("RGB", (3 * width, height + HEADER_HEIGHT), (20, 20, 20))
                draw = ImageDraw.Draw(canvas)
                for panel, ((_, label), camera_frames) in enumerate(zip(CAMERA_LABELS, frames)):
                    draw.text((panel * width + 5, 4), label, fill=(255, 255, 255))
                    canvas.paste(Image.fromarray(camera_frames[index]), (panel * width, HEADER_HEIGHT))
                rgb = np.asarray(canvas)
                writer.append_data(rgb)
                combined_writer.append_data(rgb)
    return frame_count


def main() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=False)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []

    for name, color, place_area, pick_x, pick_y in DEMOS:
        print(f"Collecting fresh demo {name} at ({pick_x:+.2f}, {pick_y:+.2f}) m...")
        episode = collect_episode(name, color, place_area, pick_y, pick_x=pick_x)
        output_path = DATASET_DIR / f"{name}.npz"
        np.savez_compressed(output_path, **episode)
        manifest.append({
            "name": name,
            "file": output_path.name,
            "cube_color": color,
            "pick_offset_from_black_center_xy_m": [pick_x, pick_y],
            "place_area": place_area,
            "sample_count": int(episode["timestamp_s"].shape[0]),
            "placement_error_m": float(episode["placement_error_m"]),
            "duration_s": float(episode["timestamp_s"][-1]),
            "size_bytes": output_path.stat().st_size,
        })

    (DATASET_DIR / "manifest.json").write_text(json.dumps({
        "dataset": "MuJoCo UR5e fresh scripted corner-start demonstrations",
        "version": 2,
        "start_square_side_m": 0.10,
        "start_offsets_from_black_center_m": [list(point[1:]) for point in CORNER_STARTS],
        "colors_and_targets": {"red": "red", "blue": "blue"},
        "source": "Collected from fresh MuJoCo scenes; no episodes imported from pick_place_v1.",
        "camera_names": list(CAMERAS),
        "episodes": manifest,
    }, indent=2), encoding="utf-8")

    combined_path = VIDEO_DIR / "all_eight_demos_three_views.mp4"
    with imageio.get_writer(
        combined_path, fps=VIDEO_FPS, codec="libx264", quality=8,
        macro_block_size=1,
    ) as combined_writer:
        for entry in manifest:
            episode_path = DATASET_DIR / str(entry["file"])
            video_path = VIDEO_DIR / f"{entry['name']}_three_views.mp4"
            count = stitch_episode(episode_path, video_path, combined_writer)
            print(f"Recorded {video_path.name}: {count} synchronized frames")

    print(f"Saved {len(manifest)} new demos to {DATASET_DIR}")
    print(f"Combined video: {combined_path}")


if __name__ == "__main__":
    main()
