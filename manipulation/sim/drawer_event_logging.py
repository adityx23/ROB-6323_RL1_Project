"""Shared physical event definitions for drawer demonstrations and evals."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


DEFAULT_DRAWER_TRAVEL_M = 0.18
DEFAULT_DRAWER_SUCCESS_FRACTION = 0.75
DEFAULT_DRAWER_TIME_LIMIT_S = 25.0
HOME_DEPARTURE_TOLERANCE_RAD = 0.08
HOME_RETURN_TOLERANCE_RAD = 0.05
HANDLE_RELEASE_DEBOUNCE_S = 0.05


@dataclass
class DrawerEventTracker:
    """Detect handle contact/release, return-home, and drawer-open success."""

    model: mujoco.MjModel
    data: mujoco.MjData
    home_joint_positions: np.ndarray
    drawer_travel_m: float = DEFAULT_DRAWER_TRAVEL_M
    success_fraction: float = DEFAULT_DRAWER_SUCCESS_FRACTION
    release_debounce_s: float = HANDLE_RELEASE_DEBOUNCE_S

    def __post_init__(self) -> None:
        self.handle_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "drawer_handle"
        )
        self.drawer_joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide"
        )
        self.arm_joint_ids = np.asarray([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
        ], dtype=int)
        if self.handle_geom_id < 0 or self.drawer_joint_id < 0 or np.any(self.arm_joint_ids < 0):
            raise ValueError("drawer event tracker needs the handle, slide joint, and UR5e joints")
        self.arm_qpos_addresses = self.model.jnt_qposadr[self.arm_joint_ids].astype(int)
        self.drawer_qpos_address = int(self.model.jnt_qposadr[self.drawer_joint_id])
        self.events: list[dict] = []
        self.handle_contact_seen = False
        self.handle_released = False
        self.handle_contact_active = False
        self.no_contact_since: float | None = None
        self.arm_departed_home = False
        self.returned_home = False
        self.success = False

    def _log(self, name: str, **details: float | str | bool) -> None:
        self.events.append({"event": name, "time_s": float(self.data.time), **details})

    def _gripper_handle_geoms(self) -> list[str]:
        names: list[str] = []
        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            if self.handle_geom_id not in (contact.geom1, contact.geom2):
                continue
            other_id = contact.geom2 if contact.geom1 == self.handle_geom_id else contact.geom1
            body_id = int(self.model.geom_bodyid[other_id])
            body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
            if body_name.startswith("gripper_"):
                geom_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other_id) or str(other_id)
                names.append(geom_name)
        return names

    def update(self) -> None:
        """Call after each physics step so short contact/release events are kept."""
        now = float(self.data.time)
        drawer_open_m = float(self.data.qpos[self.drawer_qpos_address])
        drawer_open_fraction = drawer_open_m / self.drawer_travel_m

        contact_geoms = self._gripper_handle_geoms()
        self.handle_contact_active = bool(contact_geoms)
        if self.handle_contact_active:
            self.no_contact_since = None
            if not self.handle_contact_seen:
                self.handle_contact_seen = True
                self._log(
                    "handle_contact", drawer_open_m=drawer_open_m,
                    drawer_open_fraction=drawer_open_fraction,
                    gripper_geoms=";".join(sorted(set(contact_geoms))),
                )
        elif self.handle_contact_seen and not self.handle_released:
            if self.no_contact_since is None:
                self.no_contact_since = now
            elif now - self.no_contact_since >= self.release_debounce_s:
                self.handle_released = True
                self._log(
                    "handle_release", drawer_open_m=drawer_open_m,
                    drawer_open_fraction=drawer_open_fraction,
                    no_contact_duration_s=now - self.no_contact_since,
                )

        arm_error = float(np.linalg.norm(
            self.data.qpos[self.arm_qpos_addresses] - self.home_joint_positions
        ))
        if arm_error >= HOME_DEPARTURE_TOLERANCE_RAD:
            self.arm_departed_home = True
        elif self.arm_departed_home and not self.returned_home and arm_error <= HOME_RETURN_TOLERANCE_RAD:
            self.returned_home = True
            self._log(
                "return_to_home", joint_error_rad=arm_error,
                drawer_open_m=drawer_open_m,
                drawer_open_fraction=drawer_open_fraction,
            )

        if not self.success and drawer_open_fraction >= self.success_fraction:
            self.success = True
            self._log(
                "drawer_75_percent_open", drawer_open_m=drawer_open_m,
                drawer_open_fraction=drawer_open_fraction,
            )

    def finish(self, time_limit_s: float = DEFAULT_DRAWER_TIME_LIMIT_S) -> None:
        """Log a final release or time-limit event when the rollout ends."""
        if self.handle_contact_seen and not self.handle_released and not self.handle_contact_active:
            self.handle_released = True
            self._log(
                "handle_release", drawer_open_m=float(self.data.qpos[self.drawer_qpos_address]),
                drawer_open_fraction=float(self.data.qpos[self.drawer_qpos_address]) / self.drawer_travel_m,
                no_contact_duration_s=(
                    float(self.data.time) - self.no_contact_since if self.no_contact_since is not None else 0.0
                ),
            )
        if not self.success and self.data.time >= time_limit_s - self.data.model.opt.timestep:
            self._log(
                "time_limit", drawer_open_m=float(self.data.qpos[self.drawer_qpos_address]),
                drawer_open_fraction=float(self.data.qpos[self.drawer_qpos_address]) / self.drawer_travel_m,
            )

    def summary(self) -> dict:
        """Return stable event flags/times, including explicit missing values."""
        event_map = {row["event"]: row for row in self.events}
        drawer_open_m = float(self.data.qpos[self.drawer_qpos_address])
        return {
            "handle_contact": self.handle_contact_seen,
            "handle_contact_time_s": event_map.get("handle_contact", {}).get("time_s"),
            "handle_release": self.handle_released,
            "handle_release_time_s": event_map.get("handle_release", {}).get("time_s"),
            "return_to_home": self.returned_home,
            "return_to_home_time_s": event_map.get("return_to_home", {}).get("time_s"),
            "success": self.success,
            "success_time_s": event_map.get("drawer_75_percent_open", {}).get("time_s"),
            "drawer_open_m": drawer_open_m,
            "drawer_open_fraction": drawer_open_m / self.drawer_travel_m,
        }
