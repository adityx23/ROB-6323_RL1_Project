"""Helpers for adding movable objects to the MuJoCo tabletop scene."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import mujoco


TABLE_TOP_Z = 0.735
TABLE_CENTER_XY = (-0.05, 0.0)
BLACK_OUTLINE_CENTER_XY = (0.05, 0.0)
BLACK_OUTLINE_SIZE_XY = (0.43, 0.68)
BLACK_OUTLINE_LINE_WIDTH = 0.010

COLOR_NAMES = {
    "red": (0.90, 0.08, 0.08, 1.0),
    "green": (0.10, 0.72, 0.20, 1.0),
    "blue": (0.08, 0.20, 0.92, 1.0),
    "light_blue": (0.08, 0.55, 1.0, 1.0),
    "yellow": (0.96, 0.78, 0.08, 1.0),
    "orange": (0.96, 0.35, 0.06, 1.0),
    "purple": (0.58, 0.18, 0.78, 1.0),
    "cyan": (0.04, 0.78, 0.84, 1.0),
    "magenta": (0.88, 0.10, 0.58, 1.0),
    "white": (0.95, 0.95, 0.95, 1.0),
}


@dataclass(frozen=True)
class ColoredCube:
    """Cube center offset from the black outline center, in meters."""

    x: float
    y: float
    color: str | Sequence[float] = "red"
    name: str | None = None


def resolve_color(color: str | Sequence[float]) -> tuple[float, float, float, float]:
    """Accept a common color name or RGB/RGBA values in the range [0, 1]."""
    if isinstance(color, str):
        try:
            return COLOR_NAMES[color.lower()]
        except KeyError as exc:
            choices = ", ".join(sorted(COLOR_NAMES))
            raise ValueError(f"Unknown color {color!r}; choose from {choices}") from exc
    rgba = tuple(float(value) for value in color)
    if len(rgba) == 3:
        rgba += (1.0,)
    if len(rgba) != 4 or any(value < 0 or value > 1 for value in rgba):
        raise ValueError("color must be RGB or RGBA values between 0 and 1")
    return rgba


def add_colored_cube(
    worldbody: mujoco.MjsBody,
    cube: ColoredCube,
    *,
    size: float = 0.05,
    mass: float = 0.08,
) -> str:
    """Add a free-moving cube resting inside the black outline.

    ``cube.x`` and ``cube.y`` are offsets from the center of the black outline
    on the tabletop. ``size`` is the cube edge length in meters. The cube is
    placed so its bottom initially touches the tabletop and has a free joint
    so it can later be manipulated by the robot.
    """
    if size <= 0 or mass <= 0:
        raise ValueError("cube size and mass must be positive")
    half = size / 2
    usable_x = BLACK_OUTLINE_SIZE_XY[0] / 2 - BLACK_OUTLINE_LINE_WIDTH - half
    usable_y = BLACK_OUTLINE_SIZE_XY[1] / 2 - BLACK_OUTLINE_LINE_WIDTH - half
    if abs(cube.x) > usable_x or abs(cube.y) > usable_y:
        raise ValueError(
            f"Cube center ({cube.x:.3f}, {cube.y:.3f}) m is outside the black "
            f"outline's usable interior for a {size:.3f} m cube; "
            f"allowed center offsets are ±{usable_x:.3f} m x ±{usable_y:.3f} m"
        )

    color = resolve_color(cube.color)
    name = cube.name or f"cube_{cube.x:+.3f}_{cube.y:+.3f}".replace("-", "m").replace("+", "p").replace(".", "_")
    outline_x, outline_y = BLACK_OUTLINE_CENTER_XY
    world_x = TABLE_CENTER_XY[0] + outline_x + cube.x
    world_y = TABLE_CENTER_XY[1] + outline_y + cube.y
    body = worldbody.add_body(
        name=name,
        pos=[world_x, world_y, TABLE_TOP_Z + half],
    )
    body.add_freejoint(name=f"{name}_free")
    body.add_geom(
        name=f"{name}_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[half, half, half],
        mass=mass,
        rgba=color,
        friction=[1.0, 0.01, 0.001],
    )
    return name
