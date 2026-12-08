"""Conservative continuous swept-volume checks against the surveyed stationary lab rig."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from ml_collections import ConfigDict
    from numpy.typing import ArrayLike


def vector(value: ArrayLike, n: int = 3) -> np.ndarray:
    """Make an owned finite position, dimension or quaternion."""
    value = np.array(value, dtype=float, copy=True)
    if value.shape != (n,) or not np.isfinite(value).all():
        raise ValueError(f"Expected {n} finite coordinates, got {value}")
    return value


@dataclass
class Box:
    """A closed oriented survey volume with an optional gate aperture ID."""

    name: str
    center: np.ndarray
    axes: np.ndarray
    half: np.ndarray
    aperture: int | None = None


class Clearance:
    """Closed gate frames, filled apertures, support/foot and pole/base survey envelopes."""

    def __init__(
        self,
        config: ConfigDict,
        pad: ArrayLike,
        gates_pos: ArrayLike,
        gates_quat: ArrayLike,
        obstacles_pos: ArrayLike,
        measured: bool = True,
    ):
        """Check layout completeness and build the stationary survey volumes."""
        self.lab = lab = config.lab
        self.gate_count = len(config.env.track.gates)
        self.measured = measured
        if measured and lab.survey_verified is not True:
            raise ValueError("Measured plans require lab.survey_verified and a current rig survey")
        self.pad = vector(pad)
        self.low = vector(config.env.track.safety_limits.pos_limit_low)
        self.high = vector(config.env.track.safety_limits.pos_limit_high)
        if not np.isfinite([lab.floor_z, lab.physical_ceiling]).all():
            raise ValueError("Floor and ceiling survey must be finite")
        self.low[2] = max(self.low[2], lab.floor_z)
        self.high[2] = min(self.high[2], lab.physical_ceiling)
        if (
            not np.all(self.low < self.high)
            or not lab.floor_z - lab.mocap_error
            <= self.pad[2]
            <= lab.floor_z + lab.aircraft_half_height + lab.mocap_error
        ):
            raise ValueError("Invalid measured room limits or launch pad height")
        positive = (
            "pad_radius",
            "gate_half_depth",
            "gate_half_width",
            "gate_open_half_width",
            "gate_foot_radius",
            "gate_foot_height",
            "gate_support_radius",
            "pole_radius",
            "pole_base_radius",
            "pole_base_height",
            "aircraft_radius",
            "aircraft_half_height",
            "tracking_error",
            "mocap_error",
            "max_lag_s",
            "min_braking_accel",
            "max_speed",
            "max_tracking_age_s",
        )
        if any(not np.isfinite(lab[k]) or lab[k] <= 0 for k in positive):
            raise ValueError("Survey, motion limits and margins must be finite and positive")
        if (
            len(gates_pos) != len(config.env.track.gates)
            or len(gates_quat) != len(gates_pos)
            or len(obstacles_pos) != len(config.env.track.obstacles)
        ):
            raise ValueError("Incomplete measured gate or pole layout")
        self.margin = np.array([lab.aircraft_radius, lab.aircraft_radius, lab.aircraft_half_height])
        self.margin += lab.tracking_error + lab.mocap_error
        self.boxes = []
        identity = np.eye(3)
        w, h, depth = lab.gate_half_width, lab.gate_open_half_width, lab.gate_half_depth
        if h >= w:
            raise ValueError("Gate opening must fit inside the measured frame")
        for i, (pos, quat) in enumerate(zip(gates_pos, gates_quat, strict=True)):
            pos = vector(pos)
            rot = Rotation.from_quat(vector(quat, 4)).as_matrix()
            for axis, other in ((1, 2), (2, 1)):
                for sign in (-1, 1):
                    offset = np.zeros(3)
                    offset[axis] = sign * (w + h) / 2
                    half = np.array([depth, w, w])
                    half[axis] = (w - h) / 2
                    half[other] = w
                    self.boxes.append(Box(f"gate{i + 1} frame", pos + rot @ offset, rot, half))
            self.boxes.append(Box(f"gate{i + 1} aperture", pos, rot, np.array([depth, h, h]), i))
            # The survey radius encloses the *entire* mounting hardware about this
            # tilted centerline, including positional offset of the physical stand.
            stem = pos - rot[:, 2] * w
            if rot[2, 2] <= 0 or stem[2] < lab.floor_z:
                raise ValueError("Gate support does not project down to the floor")
            length = (stem[2] - lab.floor_z) / rot[2, 2]
            base = stem - length * rot[:, 2]
            r = lab.gate_support_radius
            self.boxes.append(
                Box(f"gate{i + 1} support", (stem + base) / 2, rot, np.array([r, r, length / 2]))
            )
            self._foot(f"gate{i + 1} foot", base, lab.gate_foot_radius, lab.gate_foot_height)
        for i, point in enumerate(obstacles_pos):
            top = vector(point)
            height = top[2] - lab.floor_z
            if height <= 0:
                raise ValueError("Invalid pole tip height")
            base = top.copy()
            base[2] = lab.floor_z
            r = lab.pole_radius
            self.boxes.append(
                Box(f"pole{i + 1}", (top + base) / 2, identity, np.array([r, r, height / 2]))
            )
            self._foot(f"pole{i + 1} base", base, lab.pole_base_radius, lab.pole_base_height)
        self.centers = np.array([b.center for b in self.boxes]).reshape(-1, 3)
        self.axes = np.array([b.axes for b in self.boxes]).reshape(-1, 3, 3)
        self.projected_margin = self.margin[0] * np.linalg.norm(
            self.axes[:, :2, :], axis=1
        ) + self.margin[2] * np.abs(self.axes[:, 2, :])
        self.half = np.array([b.half for b in self.boxes]).reshape(-1, 3)
        self.apertures = np.array(
            [b.aperture if b.aperture is not None else -1 for b in self.boxes]
        )

    def _foot(self, name: str, base: np.ndarray, radius: float, height: float) -> None:
        self.boxes.append(
            Box(name, base + [0, 0, height / 2], np.eye(3), np.array([radius, radius, height / 2]))
        )

    def stop_distance(self, speed: float) -> float:
        """Upper bound on lag travel plus verified braking distance."""
        if not np.isfinite(speed) or speed < 0:
            raise ValueError("Invalid braking speed")
        return self.lab.max_lag_s * speed + speed**2 / (2 * self.lab.min_braking_accel)

    def segment(
        self,
        start: ArrayLike,
        end: ArrayLike,
        *,
        extra: ArrayLike = 0.0,
        pad_column: bool = False,
        allowed_gate: int | None = None,
    ) -> tuple[float, str]:
        """Lower bound on continuous clearance. Nonpositive results reject the segment.

        Project the entire segment plus world-aligned swept envelope onto each
        obstacle's three local axes. A positive separating gap suffices for safety.
        Oblique segments without a separating face projection are conservatively
        rejected. An optional extra world-axis half-box also encloses curved
        interpolants or the fan of possible straight routes back to the pad.
        """
        a, b = vector(start), vector(end)
        if allowed_gate is not None and (
            not isinstance(allowed_gate, (int, np.integer))
            or not 0 <= allowed_gate < self.gate_count
        ):
            raise ValueError(f"Unknown scheduled gate {allowed_gate}")
        spherical_extra = np.ndim(extra) == 0
        extra = np.broadcast_to(np.asarray(extra, dtype=float), (3,))
        if not np.isfinite(extra).all() or np.any(extra < 0):
            raise ValueError("Invalid swept envelope")
        margin = self.margin + extra
        lo, hi = np.minimum(a, b) - margin, np.maximum(a, b) + margin
        lower = lo - self.low
        floor_name = "arena floor boundary"
        if pad_column:
            pad_offset = max(np.linalg.norm(p[:2] - self.pad[:2]) for p in (a, b))
            pad_gap = (
                self.lab.pad_radius
                - pad_offset
                - self.margin[0]
                - (extra[0] if spherical_extra else np.linalg.norm(extra[:2]))
            )
            if pad_gap > 0 and min(a[2], b[2]) >= self.low[2] - self.lab.mocap_error:
                if pad_gap > lower[2]:
                    lower[2] = pad_gap
                    floor_name = "launch pad boundary"
        boundary_gaps = np.r_[lower, self.high - hi]
        closest_face = int(np.argmin(boundary_gaps))
        name = (
            "arena low x boundary",
            "arena low y boundary",
            floor_name,
            "arena high x boundary",
            "arena high y boundary",
            "arena ceiling boundary",
        )[closest_face]
        gap = float(boundary_gaps[closest_face])
        if len(self.boxes):
            mid = (a + b) / 2 - self.centers
            center = np.einsum("ni,nij->nj", mid, self.axes)
            delta = np.einsum("i,nij->nj", (b - a) / 2, self.axes)
            inflate = self.projected_margin + (
                extra[0] if spherical_extra else np.einsum("i,nij->nj", extra, np.abs(self.axes))
            )
            separations = (abs(center) - abs(delta) - self.half - inflate).max(axis=1)
            if allowed_gate is not None:
                separations[self.apertures == allowed_gate] = np.inf
            closest = int(np.argmin(separations))
            if separations[closest] < gap:
                gap, name = float(separations[closest]), self.boxes[closest].name
        return gap, name
