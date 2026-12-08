"""Measured-course admission and recovery around a frozen single-lap controller."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ml_collections import ConfigDict

    from lsy_drone_racing.control.lab_maneuver import ManeuverController

import numpy as np
from scipy.spatial.transform import Rotation

from lsy_drone_racing.control.lab_clearance import Clearance


class RaceRoute:
    """Check a prior paced rollout and its escape routes against this layout.

    A route tape supplies physical positions, velocities, times and gate progression. Flight
    needs the lab's demonstrated controller identity and envelope. No action is replayed.
    """

    def __init__(
        self, config: ConfigDict, tape_path: str | Path, layout: dict, measured: bool
    ) -> None:
        """Validate every taped position, crossing and escape route against the current survey."""
        self.config = config
        self.geometry = Clearance(config, **layout, measured=measured)
        self.settings = settings = config.race
        if measured and (
            not settings.qualification_id.strip()
            or settings.qualified_controller != config.controller.file
        ):
            raise ValueError("Identify the demonstrated run and its frozen controller in [race]")
        self.pad = layout["pad"]
        self.gates = np.asarray(layout["gates_pos"])
        self.axes = Rotation.from_quat(layout["gates_quat"]).as_matrix()
        self.normals = self.axes[:, :, 0]
        self.order = np.array(config.env.track.gate_order)
        with np.load(tape_path, allow_pickle=False) as tape:
            self.source = str(tape["source"])
            if self.source not in ("flight", "simulation"):
                raise ValueError("Race tape source must identify a flight or simulation")
            if str(tape["controller"]) != config.controller.file:
                raise ValueError("Race tape and selected controller differ")
            self.pos, self.vel, self.passed, self.t = (
                tape[k] for k in ("pos", "vel", "n_gates_passed", "t")
            )
        n = len(self.t)
        if (
            n < 2
            or self.pos.shape != (n, 3)
            or self.vel.shape != (n, 3)
            or self.passed.shape != (n,)
            or not np.isfinite(self.pos).all()
            or not np.isfinite(self.vel).all()
            or not np.isfinite(self.t).all()
            or not np.isin(np.diff(self.passed), [0, 1]).all()
            or self.passed[0] != 0
            or self.passed[-1] != len(self.order)
            or min(np.diff(self.t)) <= 0
            or max(np.diff(self.t)) > 1.5 / config.env.freq
        ):
            raise ValueError("Race preflight requires a complete, contiguous decision-rate lap")
        if not np.linalg.norm(self.pos[0] - self.pad) <= config.lab.tracking_error:
            raise ValueError("Race tape launch is outside the surveyed pad tolerance")
        if not all(
            np.isfinite(v) and v > 0
            for v in (settings.max_speed, settings.max_acceleration, settings.crossing_window_m)
        ):
            raise ValueError("Invalid qualified race limits")
        self.crossings = np.flatnonzero(np.diff(self.passed)) + 1
        self.distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.pos, axis=0), axis=1))]
        for i, k in enumerate(self.crossings):
            gate = abs(self.order[i]) - 1
            normal = self.normals[gate] * np.sign(self.order[i])
            sides = (self.pos[k - 1 : k + 1] - self.gates[gate]) @ normal
            if not (sides[0] <= 0 < sides[1]):
                raise ValueError(f"Tape crossing {i + 1} does not cross the measured gate plane")
            intersection = self.pos[k - 1] + (self.pos[k] - self.pos[k - 1]) * (
                -sides[0] / (sides[1] - sides[0])
            )
            lateral = (intersection - self.gates[gate]) @ self.axes[gate, :, 1:]
            if np.any(np.abs(lateral) >= config.lab.gate_open_half_width):
                raise ValueError(f"Tape crossing {i + 1} misses the measured gate aperture")
        self.minimum = (float("inf"), "", "")
        self.previous = None
        self.index = 0
        self.checked_routes = []
        self.stops = []
        for i, (p, v) in enumerate(zip(self.pos, self.vel, strict=True)):
            gate = self.allowed_gate(i)
            j = min(i + 1, n - 1)
            dt = self.t[j] - self.t[i]
            # With bounded acceleration the chord interpolation error is <= a*dt²/8.
            self.check(p, self.pos[j], gate, "course", extra=settings.max_acceleration * dt**2 / 8)
            if gate is not None:
                normal = self.normals[gate] * np.sign(self.order[self.crossing_index(i)])
                sides = (self.pos[[i, j]] - self.gates[gate]) @ normal
                if sides[0] > 0 >= sides[1]:
                    raise ValueError(f"Tape reverses across scheduled gate {gate + 1}")
            stop, route = self.escape(p, v, gate, i)
            self.stops.append(stop)
            self.checked_routes.append(route)
            if dt > 0:
                uncertainty = 2 * config.lab.mocap_error
                if np.linalg.norm(self.pos[j] - p) > settings.max_speed * dt + uncertainty:
                    raise ValueError("Race tape exceeds the qualified translational speed")
                if (
                    np.linalg.norm(self.pos[j] - p - v * dt)
                    > 0.5 * settings.max_acceleration * dt**2 + uncertainty
                ):
                    raise ValueError(
                        "Race tape displacement and velocity exceed the interpolation bound"
                    )

    def crossing_index(self, i: int) -> int:
        """Find the scheduled crossing closest in course distance to a tape sample."""
        return int(np.argmin(abs(self.distance[self.crossings] - self.distance[i])))

    def allowed_gate(self, i: int) -> int | None:
        """Return the permitted aperture inside a scheduled crossing window."""
        distances = abs(self.distance[self.crossings] - self.distance[i])
        j = self.crossing_index(i)
        return (
            int(abs(self.order[j]) - 1) if distances[j] <= self.settings.crossing_window_m else None
        )

    def check(
        self, a: np.ndarray, b: np.ndarray, gate: int | None, phase: str, extra: float = 0.0
    ) -> None:
        """Reject an obstructed segment and retain the limiting clearance."""
        gap, name = self.geometry.segment(a, b, allowed_gate=gate, pad_column=True, extra=extra)
        if gap <= 0:
            raise ValueError(f"Race {phase} clearance {gap:.3f} m at {name}")
        if gap < self.minimum[0]:
            self.minimum = gap, name, phase

    def escape(
        self, p: np.ndarray, v: np.ndarray, gate: int | None, index: int
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Check the projected braking segment and the waypoints leading back to the pad."""
        speed = float(np.linalg.norm(v))
        if not np.isfinite(speed) or speed > self.settings.max_speed:
            raise ValueError(f"Race speed exceeds the qualified envelope ({speed:.2f} m/s)")
        stop = p + self.geometry.stop_distance(speed) * v / max(speed, 1e-9)
        self.check(p, stop, gate, "braking")
        # Clear the scheduled opening along its departure normal before climbing.
        route = []
        if gate is not None:
            normal = self.normals[gate] * np.sign(self.order[self.crossing_index(index)])
            distance = (stop - self.gates[gate]) @ normal
            radius = self.settings.crossing_window_m
            if distance < radius:
                route.append(stop + (radius - distance) * normal)
        last = route[-1] if route else stop
        z = self.settings.recovery_z
        route.extend((np.array([*last[:2], z]), np.array([*self.pad[:2], z]), self.pad.copy()))
        last = stop
        for i, target in enumerate(route):
            self.check(
                last,
                target,
                gate if i == 0 else None,
                "recovery",
                extra=self.geometry.stop_distance(self.config.lab.travel_speed),
            )
            last = target
        return stop, route

    def monitor(self, obs: dict) -> None:
        """Check observed progress, swept clearance and stopping route for one decision."""
        p, v = obs["pos"], obs["vel"]
        passed = int(obs["n_gates_passed"])
        ids = np.flatnonzero((self.passed == passed) & (np.arange(len(self.pos)) >= self.index))
        if not len(ids):
            raise ValueError("Unexpected race gate progression")
        next_index = int(ids[np.argmin(np.linalg.norm(self.pos[ids] - p, axis=1))])
        if self.previous is not None and self.distance[next_index] - self.distance[self.index] > (
            self.settings.max_speed * self.config.lab.max_lag_s + 2 * self.config.lab.tracking_error
        ):
            raise ValueError("Race tape progress jumped outside the qualified corridor")
        self.index = next_index
        if np.linalg.norm(self.pos[self.index] - p) > self.config.lab.tracking_error:
            raise ValueError("Left the measured race corridor")
        gate = self.allowed_gate(self.index)
        if self.previous is not None:
            self.check(self.previous, p, gate, "flight")
            if gate is not None:
                normal = self.normals[gate] * np.sign(self.order[self.crossing_index(self.index)])
                if (
                    (self.previous - self.gates[gate]) @ normal
                    > 0
                    >= (p - self.gates[gate]) @ normal
                ):
                    raise ValueError("Reverse crossing of the scheduled gate")
        self.previous = p.copy()
        self.escape(p, v, gate, self.index)

    def recovery(self, obs: dict, reason: str) -> ManeuverController:
        """Create a feedback controller for the checked escape and landing."""
        from lsy_drone_racing.control.lab_maneuver import ManeuverController

        gate = self.allowed_gate(self.index)
        _, route = self.escape(obs["pos"], obs["vel"], gate, self.index)
        return ManeuverController.for_recovery(
            self.config, self.geometry, obs, route, reason, allowed_gate=gate
        )

    def save(self, directory: str | Path) -> None:
        """Save the clearance measurements and course projections with the run."""
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.patches import Rectangle

        path = Path(directory)
        (path / "race_clearance.json").write_text(
            json.dumps(
                {
                    "min_clearance_m": self.minimum[0],
                    "closest_object": self.minimum[1],
                    "phase": self.minimum[2],
                    "qualification_id": self.settings.qualification_id,
                    "tape_source": self.source,
                    "course": self.pos.tolist(),
                    "crossings": self.crossings.tolist(),
                    "recovery_routes": [
                        [p.tolist() for p in route] for route in self.checked_routes
                    ],
                }
            )
        )
        fig = Figure(figsize=(10, 5), layout="constrained")
        FigureCanvasAgg(fig)
        for ax, axis in zip(fig.subplots(1, 2), (1, 2), strict=True):
            for box in self.geometry.boxes:
                if box.aperture is not None:
                    continue
                half = np.abs(box.axes) @ box.half
                ax.add_patch(
                    Rectangle(
                        (box.center[0] - half[0], box.center[axis] - half[axis]),
                        2 * half[0],
                        2 * half[axis],
                        color="0.5",
                        alpha=0.3,
                    )
                )
            ax.plot(self.pos[:, 0], self.pos[:, axis], color="black", label="Paced lap")
            for i in np.linspace(0, len(self.t) - 1, min(30, len(self.t)), dtype=int):
                brake = np.stack((self.pos[i], self.stops[i]))
                ret = np.stack([self.stops[i], *self.checked_routes[i]])
                ax.plot(
                    brake[:, 0], brake[:, axis], color="orange", label="Braking" if i == 0 else None
                )
                ax.plot(
                    ret[:, 0],
                    ret[:, axis],
                    color="tab:blue",
                    alpha=0.35,
                    label="Checked returns" if i == 0 else None,
                )
            ax.scatter(self.pad[0], self.pad[axis], marker="x", color="red", label="Pad")
            ax.set(xlabel="x (m)", ylabel="y (m)" if axis == 1 else "z (m)", aspect="equal")
            ax.legend(fontsize=8)
        fig.savefig(path / "clearance.png")
