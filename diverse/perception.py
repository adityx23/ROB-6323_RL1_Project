"""Single-view cube localization for the OCBench colored stacking scene."""
import json
from pathlib import Path

import cv2
import numpy as np


_PALETTE = {
    **json.loads(Path(__file__).with_name("color_rules.json").read_text())["colors"],
    "orange": [1.00, 0.50, 0.05],
    "cyan": [0.05, 0.80, 0.85],
    "pink": [1.00, 0.50, 0.75],
    "brown": [0.55, 0.33, 0.14],
}


def locate_block(env, front_rgb, color, *, side_rgb=None, center_z=None):
    """Estimate cube-center XYZ in meters in the ur5e/base body frame.

    Pass the reset MJWarp env (adapter.env) and its uncropped front RGB image.
    An optional side RGB image adds a second camera ray for triangulation when
    the block is lifted. Uniform resizing is supported. center_z is an optional
    known world height in meters, defaulting to the table resting height.
    Returns None if the requested training color cannot be localized.
    """
    if color not in _PALETTE:
        raise ValueError(f"Choose a color from {list(_PALETTE)}")
    image = np.asarray(front_rgb)
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an H x W x 3 uint8 RGB frame")
    palette = np.array(list(_PALETTE.values()), dtype=np.float32).reshape(1, -1, 3)
    hues = cv2.cvtColor(palette, cv2.COLOR_RGB2HSV)[0, :, 0]
    hsv = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2HSV)
    diff = abs(hsv[:, :, 0, None] - hues)
    diff = np.minimum(diff, 360 - diff)
    index = list(_PALETTE).index(color)
    mask = ((diff.argmin(axis=2) == index) & (diff[:, :, index] < 22)
            & (hsv[:, :, 1] > 0.35) & (hsv[:, :, 2] > 0.12))
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if count < 2:
        return None
    cpu = env.cpu_env
    camera = cpu.data.camera("front")
    height, width = image.shape[:2]
    focal = height / (2 * np.tan(np.deg2rad(cpu.model.camera("front").fovy.item()) / 2))
    rotation = camera.xmat.reshape(3, 3)
    side_image = None if side_rgb is None else np.asarray(side_rgb)
    if side_image is not None and (side_image.ndim != 3 or side_image.shape[-1] != 3 or side_image.dtype != np.uint8):
        raise ValueError("Expected an H x W x 3 uint8 side RGB frame")
    side_camera = cpu.data.camera("side") if side_image is not None else None
    side_h, side_w = side_image.shape[:2] if side_image is not None else (0, 0)
    side_focal = (side_h / (2 * np.tan(np.deg2rad(cpu.model.camera("side").fovy.item()) / 2))
                  if side_image is not None else 0.0)
    # A supplied height remains a plane constraint. Otherwise intersect the
    # two camera rays, which recovers X/Y/Z without assuming the cube is down.
    plane = cpu._cube_size if center_z is None else float(center_z)
    lower, upper = cpu._workspace_bounds
    best_score = np.inf
    best_world = None
    for label in range(1, count):
        _, _, w, h, area = stats[label]
        if area < 5:
            continue
        u, v = centers[label]
        # MuJoCo cameras look along local -Z with +Y up.
        direction = rotation @ np.array([
            (u - (width - 1) / 2) / focal, ((height - 1) / 2 - v) / focal, -1.0])
        if abs(direction[2]) < 1e-8:
            continue
        front_ray = direction / np.linalg.norm(direction)
        if side_image is None or center_z is not None:
            depth = (plane - camera.xpos[2]) / direction[2]
            if depth <= 0:
                continue
            world = camera.xpos + depth * direction
        else:
            # Select the side-camera component matching the same color, then
            # compute the closest point between its ray and the front ray.
            side_hsv = cv2.cvtColor(side_image.astype(np.float32) / 255, cv2.COLOR_RGB2HSV)
            side_diff = abs(side_hsv[:, :, 0] - hues[index])
            side_diff = np.minimum(side_diff, 360 - side_diff)
            side_mask = ((side_diff < 22) & (side_hsv[:, :, 1] > 0.35) & (side_hsv[:, :, 2] > 0.12))
            side_count, _, side_stats, side_centers = cv2.connectedComponentsWithStats(side_mask.astype(np.uint8))
            if side_count < 2:
                continue
            sfov = side_focal
            side_rot = side_camera.xmat.reshape(3, 3)
            side_candidates = []
            for slabel in range(1, side_count):
                _, _, sw, sh, sarea = side_stats[slabel]
                if sarea < 5:
                    continue
                su, sv = side_centers[slabel]
                sr = side_rot @ np.array([(su - (side_w - 1) / 2) / sfov,
                                          ((side_h - 1) / 2 - sv) / sfov, -1.0])
                sr /= np.linalg.norm(sr)
                # Closest points on two rays: c1+s*d1 and c2+t*d2.
                delta = camera.xpos - side_camera.xpos
                dot = np.dot(front_ray, sr)
                denom = 1 - dot * dot
                if denom < 1e-8:
                    continue
                # Solve c_front + s*d_front ~= c_side + q*d_side, where
                # delta = c_front - c_side. Both ray parameters point forward.
                front_dot = np.dot(delta, front_ray)
                side_dot = np.dot(delta, sr)
                s = (-front_dot + dot * side_dot) / denom
                q = (side_dot - dot * front_dot) / denom
                if s <= 0 or q <= 0:
                    continue
                p1, p2 = camera.xpos + s * front_ray, side_camera.xpos + q * sr
                midpoint = (p1 + p2) / 2
                separation = np.linalg.norm(p1 - p2)
                side_candidates.append((separation, midpoint))
            if not side_candidates:
                continue
            _, world = min(side_candidates, key=lambda item: item[0])
            # Triangulation produces a 3D point. The apparent cube size uses
            # its optical-axis depth, not the (undefined here) plane parameter.
            depth = np.dot(world - camera.xpos, -rotation[:, 2])
            if depth <= 0:
                continue
        if np.any(world < lower - cpu._cube_size) or np.any(world > upper + cpu._cube_size):
            continue
        # Project one cube edge at this optical depth. Allow for yaw,
        # partial occlusion, and pixel rounding in small images.
        edge = focal * (2 * cpu._cube_size) / depth
        if min(w, h) < 0.45 * edge or max(w, h) > 2.0 * edge + 1:
            continue
        score = abs(np.log(area / (edge * edge)))
        if score < best_score:
            best_world, best_score = world, score
    if best_world is None:
        return None
    base = cpu.data.body("ur5e/base")
    return base.xmat.reshape(3, 3).T @ (best_world - base.xpos)
