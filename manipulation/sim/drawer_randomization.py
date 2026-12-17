"""Sampling and bounds for drawer-handle position randomization."""

from __future__ import annotations

import numpy as np


# Offsets are relative to the centered handle pose at Y=0, Z=0.085 m in the
# drawer body frame. Keep the capsule on the front panel with a small margin.
MAX_HANDLE_Y_OFFSET_M = 0.13
MAX_HANDLE_Z_OFFSET_M = 0.044


def validate_handle_offsets(y_offset: float, z_offset: float) -> tuple[float, float]:
    """Validate explicit offsets against the front panel's safe bounds."""
    if abs(y_offset) > MAX_HANDLE_Y_OFFSET_M:
        raise ValueError(f"handle Y offset must be within ±{MAX_HANDLE_Y_OFFSET_M:.3f} m")
    if abs(z_offset) > MAX_HANDLE_Z_OFFSET_M:
        raise ValueError(f"handle Z offset must be within ±{MAX_HANDLE_Z_OFFSET_M:.3f} m")
    return float(y_offset), float(z_offset)


def sample_handle_offsets(
    rng: np.random.Generator,
    max_y_offset: float = 0.12,
    max_z_offset: float = 0.04,
) -> tuple[float, float]:
    """Sample independent symmetric Y/Z offsets that keep the handle on-front."""
    if not 0.0 <= max_y_offset <= MAX_HANDLE_Y_OFFSET_M:
        raise ValueError(f"max Y offset must be in [0, {MAX_HANDLE_Y_OFFSET_M:.3f}] m")
    if not 0.0 <= max_z_offset <= MAX_HANDLE_Z_OFFSET_M:
        raise ValueError(f"max Z offset must be in [0, {MAX_HANDLE_Z_OFFSET_M:.3f}] m")
    return (
        float(rng.uniform(-max_y_offset, max_y_offset)),
        float(rng.uniform(-max_z_offset, max_z_offset)),
    )
