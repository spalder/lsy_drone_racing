"""In-process synthetic motion and cflib2 transport for recorder rehearsals."""

from __future__ import annotations

import asyncio
import math
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from ml_collections import ConfigDict

    from lsy_drone_racing.hardware_timing.capture import TraceRecorder

import numpy as np
from crazyflow.control import load_params as controls
from crazyflow.dynamics import load_params
from scipy.spatial.transform import Rotation

from lsy_drone_racing.utils.crazyflie import Crazyflie


class FakeLogBlock:
    """Sample selected synthetic firmware variables at the requested interval."""

    def __init__(self, link: FakeRadio) -> None:
        """Bind a periodic sample block to the synthetic radio."""
        self.link = link
        self.names = []

    async def add_variable(self, name: str) -> None:
        """Select a table-of-contents variable for this block."""
        self.names.append(name)

    async def start(self, period_ms: int) -> FakeLogBlock:
        """Set the periodic sampling interval."""
        self.period_ms = period_ms
        return self

    async def next(self) -> SimpleNamespace:
        """Read the selected variables and a wrapping device timestamp."""
        await asyncio.sleep(self.period_ms / 1000)
        tick = (time.monotonic_ns() - self.link.start_ns) // 1_000_000
        # Cross the 24-bit millisecond rollover early in every rehearsal.
        tick = (tick + (1 << 24) - 500) % (1 << 24)
        values = {k: self.link.values[k] for k in self.names}
        return SimpleNamespace(timestamp=tick, data=values)

    async def stop(self) -> None:
        """Finish sampling the synthetic block."""
        pass


class FakeRadio:
    """Only methods used by the real wrapper and telemetry collector."""

    def __init__(self, bench: bool, fail_at: int | None = None) -> None:
        """Initialize command counters and the synthetic firmware table of contents."""
        self.bench = bench
        self.fail_at = fail_at
        self.settings = {}
        self.start_ns = time.monotonic_ns()
        self.sends = self.arms = self.external_poses = 0
        self.values = {
            "pm.vbatMV": 3950,
            "controller.roll": 0.0,
            "controller.pitch": 0.0,
            "controller.thrust": 0.0,
            "gyro.x": 0.0,
            "gyro.y": 0.0,
            "gyro.z": 0.0,
            "ctrltarget.roll": 0.0,
            "ctrltarget.pitch": 0.0,
            "ctrltarget.thrust": 0.0,
        }
        self.values.update({f"motor.m{i}": 0 for i in range(1, 5)})

    def log(self) -> FakeRadio:
        """Expose the log interface on this link."""
        return self

    def names(self) -> list[str]:
        """List available log variables."""
        return list(self.values)

    def get_type(self, name: str) -> str:
        """Return the simulated firmware type for a log variable."""
        return "u16" if name.startswith(("pm.", "motor.")) else "f32"

    async def create_block(self) -> FakeLogBlock:
        """Create an asynchronous device logging block."""
        return FakeLogBlock(self)

    def commander(self) -> FakeRadio:
        """Expose the commander interface on this link."""
        return self

    def localization(self) -> FakeRadio:
        """Expose the localization interface on this link."""
        return self

    def external_pose(self) -> FakeRadio:
        """Expose the external pose interface on this link."""
        return self

    def emergency(self) -> FakeRadio:
        """Expose the emergency interface on this link."""
        return self

    def platform(self) -> FakeRadio:
        """Expose the platform interface on this link."""
        return self

    def param(self) -> FakeRadio:
        """Expose the param interface on this link."""
        return self

    async def set(self, name: str, value: str | float | int) -> None:
        """Store the firmware parameter value."""
        self.settings[name] = value

    async def get(self, name: str) -> str | float | int:
        """Read a stored firmware parameter."""
        return self.settings[name]

    async def send_external_pose(self, **kwargs: float) -> None:
        """Count one external-pose update."""
        self.external_poses += 1

    async def send_setpoint_rpyt(self, roll: float, pitch: float, yaw: float, thrust: int) -> None:
        """Record the issued attitude command and enforce bench motor inhibition."""
        self.sends += 1
        if self.sends == self.fail_at:
            raise OSError("injected fake-radio failure")
        if self.bench and thrust == 0:
            raise AssertionError("bench attempted thrust unlock")
        self.values.update(
            {
                "ctrltarget.roll": roll,
                "ctrltarget.pitch": pitch,
                "controller.roll": roll,
                "controller.pitch": pitch,
                "ctrltarget.thrust": thrust,
                "controller.thrust": thrust,
            }
        )

    async def send_arming_request(self, do_arm: bool) -> None:
        """Count arming requests and reject every bench request."""
        self.arms += 1
        if self.bench:
            raise AssertionError("bench attempted arming")

    async def send_emergency_stop(self) -> None:
        """Acknowledge the simulated motor stop."""
        pass

    async def disconnect(self) -> None:
        """Acknowledge synthetic link shutdown."""
        pass


class FakeMotion:
    """Generate tracked-body data with correction reuse and delayed twist samples."""

    def __init__(self, config: ConfigDict, name: str) -> None:
        """Initialize rigid bodies from the configured course."""
        track = config.env.track
        self.start_ns = time.monotonic_ns()
        self.name = name
        self.tf_pos = {name: np.array(track.drones[0]["pos"])}
        self.tf_quat = {name: np.array([0.0, 0.0, 0.0, 1.0])}
        for prefix, rows in (("gate", track.gates), ("obstacle", track.obstacles)):
            for i, row in enumerate(rows, 1):
                key = f"{prefix}{i}"
                self.tf_pos[key] = np.array(row["pos"])
                self.tf_quat[key] = Rotation.from_euler("xyz", row.get("rpy", [0] * 3)).as_quat()
        self.vel = np.zeros(3)
        self.hand_motion = False

    def layout(self, names: list[str]) -> dict[str, dict]:
        """Return rigid-body snapshots on the simulated 100 Hz frame clock."""
        now = time.monotonic_ns()
        arrival = now - (now - self.start_ns) % 10_000_000
        return {
            k: {"pos": self.tf_pos[k], "quat": self.tf_quat[k], "arrival_ns": arrival}
            for k in names
        }

    def snapshot(self, name: str) -> tuple[dict, dict]:
        """Return motion and distinct pose/twist generations for one drone."""
        now = time.monotonic_ns()
        gen = (now - self.start_ns) // 10_000_000
        # Every fifth publication predicts without incorporating a new correction.
        frame = gen - int(gen % 5 == 0 and gen > 0)

        def metadata(g: int, f: int) -> dict[str, int]:
            return dict(
                generation=g,
                arrival_ns=self.start_ns + g * 10_000_000,
                estimate_id=g,
                last_corrected_frame=f,
                bridge_arrival_ns=self.start_ns + f * 10_000_000,
            )

        angular_velocity = np.zeros(3)
        if self.hand_motion:
            t = (gen / 100) - 20
            if t > 0:
                angular_velocity[2] = 0.51 * math.cos(1.7 * t)
                self.tf_quat[name] = Rotation.from_euler("z", 0.3 * math.sin(1.7 * t)).as_quat()
        twist = max(0, gen - int(gen % 4 == 0))
        motion = dict(
            pos=self.tf_pos[name], quat=self.tf_quat[name], vel=self.vel, ang_vel=angular_velocity
        )
        return motion, {"pose": metadata(gen, frame), "twist": metadata(twist, min(frame, twist))}

    def publish_cmd(self, command: np.ndarray) -> None:
        """Accept the command echo on the synthetic ROS connector."""
        pass

    def close(self) -> None:
        """Finish this motion stream."""
        pass


class FakeEnv:
    """The real asynchronous radio wrapper fed by synthetic motion and a fake link."""

    def __init__(
        self,
        config: ConfigDict,
        recorder: TraceRecorder,
        bench: bool = True,
        fail_at: int | None = None,
    ) -> None:
        """Attach a fake transport and synthetic motion to the production radio wrapper."""
        self.unwrapped = self
        self.drone_name = f"cf{config.deploy.drones[0]['id']}"
        self.track_names = [f"gate{i + 1}" for i in range(len(config.env.track.gates))] + [
            f"obstacle{i + 1}" for i in range(len(config.env.track.obstacles))
        ]
        self._ros_connector = FakeMotion(config, self.drone_name)
        self.radio = FakeRadio(bench, fail_at)
        # Bypass construction of LinkContext, file cache and ROS processes. Exercise connect,
        # reset, send, logging, external pose and close through the normal wrapper methods.
        d = self.drone = Crazyflie.__new__(Crazyflie)
        d.uri = "synthetic://cf"
        d.drone_name = self.drone_name
        d._cf = self.radio
        d.recorder = recorder
        d._ros_connector = self._ros_connector
        d._loop = asyncio.new_event_loop()
        d._loop_thread = d._estimator_future = d._estimator_stop_event = None
        d._commander_level = None
        d.update_freq = 30
        self.params = load_params(config.sim.dynamics, config.sim.drone).copy()
        pwm = controls("mellinger", config.sim.drone)["core"]
        self.params.update(pwm_min=pwm["pwm_min"], pwm_max=pwm["pwm_max"])
        self.order = np.array(config.env.track.gate_order)
        self.controller = None
        self.last_motion = {}

    def use_sim_layout(self, tape_path: str | Path) -> None:
        """Rehearse clearance against exactly the world that produced this simulation tape."""
        with np.load(tape_path, allow_pickle=False) as tape:
            if str(tape["source"]) != "simulation":
                return
            motion = self._ros_connector
            motion.tf_pos[self.drone_name] = np.array(tape["pos"][0])
            for i, (p, q) in enumerate(zip(tape["gates_pos"], tape["gates_quat"], strict=True), 1):
                motion.tf_pos[f"gate{i}"], motion.tf_quat[f"gate{i}"] = p, q
            for i, p in enumerate(tape["obstacles_pos"], 1):
                motion.tf_pos[f"obstacle{i}"] = p

    def measured_layout(self, max_age_s: float) -> dict[str, dict]:
        """Return current synthetic measurements for every tracked body."""
        return self._ros_connector.layout(self.track_names + [self.drone_name])

    def obs(self) -> dict[str, np.ndarray]:
        """Assemble one batched environment observation."""
        obs, self.last_motion = self._ros_connector.snapshot(self.drone_name)
        rows = self.measured_layout(1.0)
        gates = [rows[k] for k in self.track_names if k.startswith("gate")]
        poles = [rows[k] for k in self.track_names if k.startswith("obstacle")]
        obs.update(
            n_gates_passed=0,
            gate_sequence=abs(self.order) - 1,
            gate_sequence_direction=np.sign(self.order),
            gates_pos=[v["pos"] for v in gates],
            gates_quat=[v["quat"] for v in gates],
            gates_visited=np.zeros(len(gates), bool),
            obstacles_pos=[v["pos"] for v in poles],
            obstacles_visited=np.zeros(len(poles), bool),
        )
        return {k: np.asarray(v)[None] for k, v in obs.items()}

    def info(self) -> dict:
        """Return the auxiliary flags for this step."""
        return {}

    def reset(self, **kwargs: object) -> tuple[dict, dict]:
        """Read the starting observation without an arming operation."""
        return {k: v[0] for k, v in self.obs().items()}, {}

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        """Send the command and advance synthetic motion to the current reference."""
        self.drone.send_action_attitude(action[:3], action[3], self.params)
        if self.controller is not None:
            ref = self.controller.reference
            if ref.get("pos") is not None:
                self._ros_connector.tf_pos[self.drone_name] = np.array(ref["pos"])
                self._ros_connector.vel = np.array(ref["vel"])
        obs, info = self.reset()
        return obs, 0.0, False, False, info

    def close(self) -> None:
        """Close the production wrapper and its background tasks."""
        self.drone.close()
