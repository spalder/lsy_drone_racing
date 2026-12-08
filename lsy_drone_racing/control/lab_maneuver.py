"""Checked maneuver plans, feedback, and recovery for the lab timing experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control.attitude_tracking import AttitudeTracking
from lsy_drone_racing.control.lab_clearance import Clearance, vector

if TYPE_CHECKING:
    from ml_collections import ConfigDict
    from numpy.typing import ArrayLike


class TrackingLost(RuntimeError):
    """No current state supports a checked recovery. Hand over to rig emergency handling."""


class RecoveryUnavailable(RuntimeError):
    """The measured state has left its checked corridor or recovery failed to settle."""


@dataclass
class Phase:
    """One smooth reference segment followed by a measured settling dwell."""

    name: str
    start: np.ndarray
    end: np.ndarray
    duration: float
    repetition: int = 0
    radii: np.ndarray | None = None
    allowed_gate: int | None = None

    def reference(self, elapsed: float) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the eased reference and its derivative."""
        u = np.clip(elapsed / self.duration, 0, 1)
        s, ds = u * u * (3 - 2 * u), 6 * u * (1 - u) / self.duration
        if self.radii is None:
            return self.start + (self.end - self.start) * s, (self.end - self.start) * ds
        angle = 2 * np.pi * s
        r, q = self.radii
        pos = self.start + [r * np.sin(angle), q * np.sin(2 * angle), 0]
        vel = 2 * np.pi * ds * np.array([r * np.cos(angle), 2 * q * np.cos(2 * angle), 0])
        return pos, vel

    def chords(self) -> tuple[np.ndarray, float]:
        """Return reference chords and a bound on the curve-to-chord deviation."""
        if self.radii is None:
            return np.stack((self.start, self.end)), 0.0
        # Linear interpolation error <= max|d²p/dtheta²| * delta_theta² / 8.
        angle = np.linspace(0, 2 * np.pi, 65)
        r, q = self.radii
        points = self.start + np.column_stack((r * np.sin(angle), q * np.sin(2 * angle), 0 * angle))
        return points, np.hypot(r, 4 * q) * (angle[1] - angle[0]) ** 2 / 8


class Plan:
    """Maneuver reference, measured rig and preflight clearance result."""

    def __init__(self, geometry: Clearance, settings: ConfigDict):
        """Start the reference at the surveyed pad."""
        self.geometry = geometry
        self.settings = settings
        self.pad = geometry.pad
        self.phases = []
        self.minimum = (float("inf"), "", "")
        self.height_band = None
        self.stop_margin = geometry.stop_distance(settings.max_speed)

    def move(
        self,
        name: str,
        end: ArrayLike,
        rep: int = 0,
        duration: float | None = None,
        radii: ArrayLike | None = None,
        allowed_gate: int | None = None,
    ) -> None:
        """Append a smooth translation, hold or figure-eight cycle."""
        start = self.phases[-1].end if self.phases else self.pad
        end = vector(end)
        distance = np.linalg.norm(end - start)
        duration = (
            max(0.02, 1.5 * distance / self.settings.travel_speed)
            if duration is None
            else float(duration)
        )
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError(f"Invalid phase duration for {name}")
        peak = 1.5 * distance / duration
        if radii is not None:
            radii = vector(radii, 2)
            if np.any(radii <= 0):
                raise ValueError("Figure-eight radii must be positive")
            peak = 1.5 * 2 * np.pi * np.hypot(radii[0], 2 * radii[1]) / duration
        if peak > self.settings.max_speed:
            raise ValueError(f"{name} reference exceeds measured speed limit")
        self.phases.append(Phase(name, start, end, duration, rep, radii, allowed_gate))

    def check(self) -> Plan:
        """Check every phase, including its braking and return corridor."""
        for phase in self.phases:
            points, sagitta = phase.chords()
            for a, b in zip(points[:-1], points[1:], strict=True):
                # Include every straight horizontal return to pad XY at flight
                # altitude, after a stop in any direction about this chord.
                lo, hi = np.minimum(a, b), np.maximum(a, b)
                lo[:2] = np.minimum(lo[:2], self.pad[:2])
                hi[:2] = np.maximum(hi[:2], self.pad[:2])
                mid = (lo + hi) / 2
                column = np.array_equal(lo[:2], self.pad[:2]) and np.array_equal(
                    hi[:2], self.pad[:2]
                )
                # Keep the z extent as the tested segment to preserve the pad
                # ground exception on the vertical launch and landing segments.
                a0, b0 = mid.copy(), mid.copy()
                a0[2], b0[2] = lo[2], hi[2]
                extra = np.r_[(hi - lo)[:2] / 2, 0.0] + self.stop_margin + sagitta
                gap, name = self.geometry.segment(
                    a0, b0, extra=self.stop_margin + sagitta if column else extra, pad_column=column
                )
                self.minimum = min(self.minimum, (gap, name, phase.name))
                if gap <= 0:
                    raise ValueError(
                        f"{phase.name} including stop/return intersects {name} ({gap:.3f} m)"
                    )
        return self

    def save(self, directory: str | Path) -> None:
        """Write resolved plan and both survey projections beside the raw capture."""
        from itertools import product

        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.patches import Polygon, Rectangle
        from scipy.spatial import ConvexHull

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        detail = {
            "min_clearance_m": self.minimum[0],
            "closest_object": self.minimum[1],
            "phase": self.minimum[2],
            "stop_distance_m": self.stop_margin,
            "pad_m": self.pad.tolist(),
            "lab": self.settings.to_dict(),
            "measured": self.geometry.measured,
            "figure_height_band_m": self.height_band,
            "geometry": [
                {
                    "name": b.name,
                    "center_m": b.center.tolist(),
                    "axes": b.axes.tolist(),
                    "half_extents_m": b.half.tolist(),
                }
                for b in self.geometry.boxes
            ],
            "phases": [
                {
                    "name": p.name,
                    "repetition": p.repetition,
                    "duration_s": p.duration,
                    "points_m": p.chords()[0].tolist(),
                }
                for p in self.phases
            ],
        }
        (directory / "clearance.json").write_text(json.dumps(detail, indent=2, allow_nan=False))
        fig = Figure(figsize=(10, 5), layout="constrained")
        FigureCanvasAgg(fig)
        for ax, y in zip(fig.subplots(1, 2), (1, 2), strict=True):
            for box in self.geometry.boxes:
                corners = np.array(list(product((-1, 1), repeat=3))) * box.half
                projection = (corners @ box.axes.T + box.center)[:, [0, y]]
                if np.linalg.matrix_rank(projection - projection[0]) == 2:
                    outline = projection[ConvexHull(projection).vertices]
                    ax.add_patch(Polygon(outline, color="0.5", alpha=0.22))
            for phase in self.phases:
                points = phase.chords()[0]
                lower, upper = points.min(axis=0), points.max(axis=0)
                lower[:2] = np.minimum(lower[:2], self.pad[:2])
                upper[:2] = np.maximum(upper[:2], self.pad[:2])
                for pad, color, label in (
                    (self.geometry.margin + self.stop_margin, "orange", "Stopping reserve"),
                    (self.geometry.margin, "tab:blue", "Flight and return envelope"),
                ):
                    lo, hi = lower - pad, upper + pad
                    ax.add_patch(
                        Rectangle(
                            (lo[0], lo[y]),
                            hi[0] - lo[0],
                            hi[y] - lo[y],
                            fill=False,
                            edgecolor=color,
                            label=label,
                        )
                    )
                ax.plot(points[:, 0], points[:, y], c="black", label="Planned reference")
                # Show the checked horizontal return and pad descent from this phase.
                endpoint = points[np.argmax(np.linalg.norm(points[:, :2] - self.pad[:2], axis=1))]
                escape = np.array([endpoint, [*self.pad[:2], endpoint[2]], self.pad])
                ax.plot(escape[:, 0], escape[:, y], c="tab:green", ls="--", label="Return to pad")
            ax.scatter(self.pad[0], self.pad[y], marker="x", c="red", label="Launch/landing pad")
            ax.set(
                xlabel="x (m)",
                ylabel=("y (m)" if y == 1 else "z (m)"),
                aspect="equal",
                xlim=[self.geometry.low[0], self.geometry.high[0]],
                ylim=[self.geometry.low[y], self.geometry.high[y]],
            )
            handles, labels = ax.get_legend_handles_labels()
            unique = dict(zip(labels, handles))
            ax.legend(unique.values(), unique.keys(), fontsize=7)
        fig.savefig(directory / "clearance.png")


class ManeuverController(AttitudeTracking, Controller):
    """Execute the accepted plan at one tick per completed decision."""

    @classmethod
    def prepare(
        cls,
        config: ConfigDict,
        pad: ArrayLike,
        gates_pos: ArrayLike,
        gates_quat: ArrayLike,
        obstacles_pos: ArrayLike,
        measured: bool = True,
    ) -> Plan:
        """Create the accepted plan that will be passed to the flight controller."""
        if config.env.control_mode != "attitude" or config.env.freq != 50:
            raise ValueError("Lab maneuvers require 50 Hz attitude commands")
        geometry = Clearance(config, pad, gates_pos, gates_quat, obstacles_pos, measured)
        lab = config.lab
        positive = (
            "travel_speed",
            "settle_speed",
            "settle_distance",
            "settle_dwell_s",
            "settle_timeout_s",
            "landing_z_tolerance",
            "hover_hold_s",
            "shuttle_distance",
            "step_height",
            "step_rise_s",
            "figure_period_s",
        )
        if (
            any(not np.isfinite(lab[k]) or lab[k] <= 0 for k in positive)
            or type(lab.repeats) is not int
            or lab.repeats <= 0
        ):
            raise ValueError("Maneuver settings and repetitions must be positive")
        if (
            lab.settle_timeout_s <= lab.settle_dwell_s
            or lab.settle_speed >= lab.max_speed
            or lab.settle_distance >= lab.tracking_error
        ):
            raise ValueError("Settling limits must fit the measured tracking bounds")
        plan = Plan(geometry, lab)
        cls.build(plan)
        if plan.phases[-1].name != "landing" or not np.array_equal(plan.phases[-1].end, plan.pad):
            raise ValueError("Maneuver must finish by descending to the launch pad")
        return plan.check()

    def __init__(self, obs: dict, info: dict, config: ConfigDict):
        """Use the accepted preflight plan and reset the integrator."""
        self.plan = info["lab_plan"]
        self.config = config
        self.init_tracking(config)
        self._start()

    def _start(self) -> None:
        self.phases = self.plan.phases
        self.index = self.ticks = self.dwell = 0
        self.reason = ""
        self.finished = self.landed = self.recovering = False
        self.reference = {}
        self.min_flown_clearance = float("inf")
        self.last_pos = None
        self.i_error[:] = 0

    @property
    def phase(self) -> Phase:
        """The currently issued phase."""
        return self.phases[self.index]

    def _column(self, start: np.ndarray, end: np.ndarray) -> bool:
        # segment() independently checks full swept footprint before granting
        # any ground exception. Allow it only during pad takeoff or descent.
        return (
            self.phase.name in ("takeoff", "landing", "brake", "recovery_return")
            and max(np.linalg.norm(p[:2] - self.plan.pad[:2]) for p in (start, end))
            < self.config.lab.pad_radius
        )

    def _check(
        self,
        a: ArrayLike,
        b: ArrayLike,
        allowed_gate: int | None = None,
        pad_column: bool = False,
        extra: float = 0.0,
    ) -> float:
        gap, name = self.plan.geometry.segment(
            a, b, allowed_gate=allowed_gate, pad_column=pad_column, extra=extra
        )
        if gap <= 0:
            raise RecoveryUnavailable(f"Recovery intersects {name} ({gap:.3f} m)")
        return gap

    def _stop(self, obs: dict) -> np.ndarray:
        pos, vel = vector(obs["pos"]), vector(obs["vel"])
        speed = np.linalg.norm(vel)
        target = pos + vel * (
            self.config.lab.max_lag_s + speed / (2 * self.config.lab.min_braking_accel)
        )
        if self._column(pos, target):
            target[2] = max(target[2], self.plan.pad[2])
        return target

    def abort(self, obs: dict, reason: str) -> None:
        """Brake, settle, return at stopping altitude and descend in the pad column."""
        if self.recovering or self.finished:
            return
        stop = self._stop(obs)
        above = np.r_[self.plan.pad[:2], stop[2]]
        self._recover(obs, [above, self.plan.pad], reason)

    @classmethod
    def for_recovery(
        cls,
        config: ConfigDict,
        geometry: Clearance,
        obs: dict,
        waypoints: list,
        reason: str,
        allowed_gate: int | None = None,
    ) -> ManeuverController:
        """Start a checked race return via supplied waypoints ending on the pad."""
        plan = Plan(geometry, config.lab)
        # Temporary phase for the initial braking projection.
        plan.move("brake", geometry.pad)
        ctl = cls(obs, {"lab_plan": plan}, config)
        ctl._recover(obs, waypoints, reason, allowed_gate)
        return ctl

    def _recover(
        self, obs: dict, waypoints: list, reason: str, allowed_gate: int | None = None
    ) -> None:
        start, stop = vector(obs["pos"]), self._stop(obs)
        waypoints = [vector(p) for p in waypoints]
        if not waypoints or not np.allclose(waypoints[-1], self.plan.pad):
            raise RecoveryUnavailable("Recovery path must end on the pad")
        if len(waypoints) > 1 and not np.allclose(waypoints[-2][:2], self.plan.pad[:2]):
            raise RecoveryUnavailable("Final descent must be in the pad column")
        phases = []
        points = [start, stop, *waypoints]
        for i, (a, b) in enumerate(zip(points[:-1], points[1:], strict=True)):
            name = "brake" if i == 0 else ("landing" if i == len(points) - 2 else "recovery_return")
            gate = allowed_gate if i <= 1 else None
            if (
                name == "landing"
                and np.linalg.norm(a[:2] - self.plan.pad[:2]) > self.config.lab.settle_distance
            ):
                raise RecoveryUnavailable("Final descent must be in the pad column")
            # At the brake target the aircraft settles before its return starts.
            # Reserve another stop on each moving return segment.
            reserve = (
                0 if i == 0 else self.plan.geometry.stop_distance(self.config.lab.travel_speed)
            )
            self._check(a, b, gate, pad_column=True, extra=reserve)
            duration = max(0.02, 1.5 * np.linalg.norm(b - a) / self.config.lab.travel_speed)
            phases.append(Phase(name, a, b, duration, allowed_gate=gate))
        self.phases = phases
        self.index = self.ticks = self.dwell = 0
        self.reason = reason
        self.recovering = True

    def compute_control(self, obs: dict, info: dict | None = None) -> np.ndarray:
        """Check measured state and track the reference for the current tick."""
        if self.plan.geometry.measured:
            age = (info or {}).get("tracking_age_s")
            if (
                age is None
                or not np.isfinite(age)
                or not 0 <= age <= self.config.lab.max_tracking_age_s
            ):
                raise TrackingLost(f"Unknown or stale tracking age {age}")
        pos, vel = vector(obs["pos"]), vector(obs["vel"])
        if self.last_pos is not None:
            flown = self._check(
                self.last_pos, pos, self.phase.allowed_gate, self._column(self.last_pos, pos)
            )
            self.min_flown_clearance = min(self.min_flown_clearance, flown)
        self.last_pos = pos
        phase = self.phase
        des_pos, des_vel = phase.reference(self.ticks / self._freq)
        stop = self._stop(obs)
        remaining = self._check(pos, stop, phase.allowed_gate, self._column(pos, stop))
        if not self.recovering:
            # Start recovery while a one-decision travel reserve is still clear.
            if remaining <= self.config.lab.max_speed / self._freq:
                self.abort(obs, "remaining stopping clearance")
                return self.compute_control(obs, info)
            if (
                np.linalg.norm(pos - des_pos) > self.config.lab.tracking_error
                or np.linalg.norm(vel) > self.config.lab.max_speed
            ):
                self.abort(
                    obs,
                    f"{phase.name} tracking or speed limit: "
                    f"error={np.linalg.norm(pos - des_pos):.3f} m, "
                    f"speed={np.linalg.norm(vel):.3f} m/s",
                )
                return self.compute_control(obs, info)
        else:
            # At every recovery decision the measured vehicle must still be able to
            # reach the checked phase endpoint and stop inside the reserved corridor.
            segment = phase.end - phase.start
            fraction = np.clip(
                np.dot(pos - phase.start, segment) / max(np.dot(segment, segment), 1e-12), 0.0, 1.0
            )
            deviation = np.linalg.norm(pos - (phase.start + fraction * segment))
            if deviation > self.config.lab.tracking_error:
                raise RecoveryUnavailable(f"Left the {phase.name} corridor ({deviation:.3f} m)")
            if phase.name != "brake" and np.linalg.norm(vel) > self.config.lab.max_speed:
                raise RecoveryUnavailable("Recovery exceeded the surveyed speed limit")
            self._check(pos, phase.end, phase.allowed_gate, self._column(pos, phase.end))
        # Command a stationary projected braking point immediately.
        if phase.name == "brake":
            des_pos, des_vel = phase.end, np.zeros(3)
        self.reference = {
            "phase": phase.name,
            "repetition": phase.repetition,
            "pos": des_pos.tolist(),
            "vel": des_vel.tolist(),
            "remaining_stopping_clearance_m": remaining,
            "reason": self.reason,
        }
        return self.track(obs, des_pos, des_vel)

    def step_callback(
        self,
        action: np.ndarray,
        obs: dict,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> bool:
        """Validate flown clearance and advance after a completed decision."""
        callback_pos = vector(obs["pos"])
        if self.last_pos is not None:
            flown = self._check(
                self.last_pos,
                callback_pos,
                self.phase.allowed_gate,
                self._column(self.last_pos, callback_pos),
            )
            self.min_flown_clearance = min(self.min_flown_clearance, flown)
        self.last_pos = callback_pos
        self.ticks += 1
        lab, phase = self.config.lab, self.phase
        if self.ticks / self._freq >= phase.duration:
            delta = vector(obs["pos"]) - phase.end
            quiet = (
                np.linalg.norm(delta) <= lab.settle_distance
                and np.linalg.norm(obs["vel"]) <= lab.settle_speed
            )
            if phase.name == "landing":
                quiet &= abs(delta[2]) <= lab.landing_z_tolerance
            self.dwell = self.dwell + 1 if quiet else 0
            if self.dwell / self._freq >= lab.settle_dwell_s:
                if self.index == len(self.phases) - 1:
                    self.finished = self.landed = True
                    self.reason = self.reason or "completed"
                else:
                    self.index += 1
                    self.ticks = self.dwell = 0
            elif self.ticks / self._freq >= phase.duration + lab.settle_timeout_s:
                if self.recovering:
                    raise RecoveryUnavailable(f"Recovery failed to settle in {phase.name}")
                self.abort(obs, f"settle timeout: {phase.name}")
        return self.finished

    def episode_reset(self) -> None:
        """Rewind for a fresh episode on the same accepted layout."""
        self._start()
