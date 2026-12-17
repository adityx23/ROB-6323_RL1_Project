"""Stitch synchronized dataset cameras into a horizontal MP4."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "datasets" / "pick_place_v1"
VIDEO_DIR = ROOT / "outputs" / "videos"
CAMERA_LABELS = (
    ("image_observer_overview", "FRONT"),
    ("image_observer_side", "SIDE"),
    ("image_gripper_robot_rgbd", "WRIST"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", default="red_center_to_red", help="Episode name without the .npz suffix.")
    parser.add_argument("--fps", type=float, default=12.5, help="Output video frame rate.")
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("fps must be positive")

    episode_path = DATASET_DIR / f"{args.episode}.npz"
    if not episode_path.is_file():
        parser.error(f"episode not found: {episode_path}")
    archive = np.load(episode_path)
    arrays = [archive[key] for key, _ in CAMERA_LABELS]
    sample_counts = {array.shape[0] for array in arrays}
    if len(sample_counts) != 1:
        raise ValueError(f"camera arrays are not synchronized: frame counts={sample_counts}")

    height, width = arrays[0].shape[1:3]
    header_height = 22
    output = VIDEO_DIR / f"{args.episode}_three_views.mp4"
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    font = None
    try:
        from PIL import ImageFont
        font = ImageFont.load_default()
    except Exception:
        font = None

    with imageio.get_writer(output, fps=args.fps, codec="libx264", quality=8, macro_block_size=1) as writer:
        for frame_index in range(arrays[0].shape[0]):
            canvas = Image.new("RGB", (3 * width, height + header_height), (20, 20, 20))
            draw = ImageDraw.Draw(canvas)
            for panel, ((_, label), frames) in enumerate(zip(CAMERA_LABELS, arrays)):
                x = panel * width
                draw.text((x + 5, 4), label, fill=(255, 255, 255), font=font)
                canvas.paste(Image.fromarray(frames[frame_index]), (x, header_height))
            writer.append_data(np.asarray(canvas))

    print(f"Saved {arrays[0].shape[0]} synchronized frames to {output}")


if __name__ == "__main__":
    main()
