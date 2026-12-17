"""Create a seamless, horizontally grained oak texture for the MuJoCo table."""

from pathlib import Path

import numpy as np
from PIL import Image


OUT = Path(__file__).resolve().parents[1] / "assets" / "table_oak.png"
SIZE = 512


def main() -> None:
    rng = np.random.default_rng(17)
    x = np.linspace(0, 2 * np.pi, SIZE, endpoint=False)[None, :]
    y = np.linspace(0, 2 * np.pi, SIZE, endpoint=False)[:, None]

    # A smoothly varying warp keeps the grain organic while making the tile
    # repeat seamlessly in the horizontal direction.
    warp = (np.sin(x * 2) * 0.16 + np.sin(x * 5 + 0.8) * 0.07)
    grain = (np.sin(y * 31 + warp * 20) * 0.17
             + np.sin(y * 73 + warp * 31 + 1.1) * 0.06
             + np.sin(y * 9 + warp * 8) * 0.12)
    fine = rng.normal(0, 0.025, (SIZE, SIZE))
    bands = np.sin(y * 5 + np.sin(x * 3) * 0.45) * 0.08
    tone = np.clip(0.50 + grain + bands + fine, 0.22, 0.82)

    # Warm oak palette with subtle golden highlights and darker grain.
    rgb = np.stack((tone * 1.00, tone * 0.67, tone * 0.39), axis=-1)
    rgb = np.clip(rgb, 0, 1)
    image = Image.fromarray((rgb * 255).astype(np.uint8), mode="RGB")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
