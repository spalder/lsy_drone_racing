"""RL racer controller: runs the actor trained by train_racer.py with numpy (no torch needed).

Loads the actor.npz given by the RACER_ACTOR environment variable, else the bundled racer_rl_actor.npz
next to this file, else the newest one under runs/racer/. Observations and the action mapping come
from racer_core, shared with training.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from crazyflow.sim.visualize import draw_line, draw_points

from lsy_drone_racing.control import Controller
from lsy_drone_racing.control.racer_core import (
    ActionMap,
    actor_forward,
    build_obs,
    frame_yaw,
    heading_yaw,
    last_action_input,
    waypoint_pos,
)

if TYPE_CHECKING:
    from crazyflow.sim import Sim
    from numpy.typing import NDArray

# Axis colors of the drawn input frame: x red, y green, z blue
_AXIS_RGBA = np.array([[1.0, 0.0, 0.0, 1.0], [0.0, 0.8, 0.0, 1.0], [0.0, 0.3, 1.0, 1.0]])


def draw_input_frame(sim: Sim, pos: NDArray, yaw: float, length: float = 0.3):
    """Draw the network's input frame at the drone: x (red), y (green), z (blue).

    With the target-gate frame, x points through the target gate in its pass direction, or at the
    frame waypoint behind it. Actors in world axes have yaw 0, so the frame shows the world axes.
    """
    c, s = np.cos(yaw), np.sin(yaw)
    axes = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    for axis, rgba in zip(axes, _AXIS_RGBA):
        draw_line(sim, np.stack([pos, pos + length * axis]), rgba=rgba, start_size=4.0, end_size=4.0)


def find_actor() -> Path:
    """Path of the actor export to load."""
    if path := os.environ.get("RACER_ACTOR"):
        return Path(path)
    if (bundled := Path(__file__).with_name("racer_rl_actor.npz")).exists():
        return bundled
    runs = sorted((Path(__file__).parents[2] / "runs" / "racer").glob("*/actor.npz"))
    if not runs:
        raise FileNotFoundError("No actor.npz under runs/racer/ and RACER_ACTOR is not set")
    return runs[-1]


class RacerRL(Controller):
    """Deterministic (mean) action of the trained actor."""

    def __init__(self, obs: dict[str, NDArray[np.floating]], info: dict, config: dict):
        """Load the actor weights and the frozen observation statistics."""
        super().__init__(obs, info, config)
        path = find_actor()
        print(f"RacerRL: loading {path}")
        actor = np.load(path)
        self.params = dict(actor)  # Layers (and shared encoders) for racer_core.actor_forward
        self.obs_mean, self.obs_std = actor["obs_mean"], actor["obs_std"]
        self.obs_clip = float(actor["obs_clip"])
        # Thrust mapping the actor was trained with; exports without it used 10.19 / 8.6
        c_offset = float(actor["c_offset"]) if "c_offset" in actor else 10.19
        c_scale = float(actor["c_scale"]) if "c_scale" in actor else 8.6
        # Pole inputs the actor was trained with (racer_core.build_obs); older exports use all poles
        self.nearest_poles = int(actor["nearest_poles"]) if "nearest_poles" in actor else 0
        self.gate_frame = bool(actor["gate_frame"]) if "gate_frame" in actor else False
        self.nearest_gates = int(actor["nearest_gates"]) if "nearest_gates" in actor else 0
        self.frame_waypoint = float(actor["frame_waypoint"]) if "frame_waypoint" in actor else 0.0
        # Previous command as input (racer_core.last_action_input); 0 at the start of an episode
        has_last = bool(actor["last_action"]) if "last_action" in actor else False
        self.exit_gate = float(actor["exit_gate"]) if "exit_gate" in actor else 0.0
        self.all_gates = bool(actor["all_gates"]) if "all_gates" in actor else False
        self.prev_gate = bool(actor["prev_gate"]) if "prev_gate" in actor else False
        self.body_rates = bool(actor["body_rates"]) if "body_rates" in actor else False
        self.frame_blend = float(actor["frame_blend"]) if "frame_blend" in actor else 0.0
        self.next_rel_target = bool(actor["next_rel_target"]) if "next_rel_target" in actor else False
        self.id_gates = bool(actor["id_gates"]) if "id_gates" in actor else False
        self.pass_onehot = bool(actor["pass_onehot"]) if "pass_onehot" in actor else False
        self._last_act = np.zeros((1, 3), dtype=np.float32) if has_last else None
        # Heading frame and yaw-rate output (run 26): the controller keeps the yaw setpoint
        self.heading_frame = bool(actor["heading_frame"]) if "heading_frame" in actor else False
        self.yaw_rate = bool(actor["yaw_rate"]) if "yaw_rate" in actor else False
        # Target gate's ID slot switched off (run 27); yaw rate in world axes -> world tilts
        self.skip_target_slot = (
            bool(actor["skip_target_slot"]) if "skip_target_slot" in actor else False
        )
        # Run 28's input layout (racer_core.simple_obs_input) and its optional pole field
        self.simple_obs = bool(actor["simple_obs"]) if "simple_obs" in actor else False
        self.pole_field = float(actor["pole_field"]) if "pole_field" in actor else 0.0
        self.world_tilt = self.yaw_rate and not self.heading_frame and not self.gate_frame
        control = str(actor["control"]) if "control" in actor else "attitude"
        if control != "attitude":
            raise ValueError(f"This actor was trained with {control} control; it needs attitude")
        freq = int(actor["freq"]) if "freq" in actor else 0
        if freq and freq != config.env.freq:
            raise ValueError(f"The actor runs at {freq} Hz, the env at {config.env.freq} Hz")
        self.dt = 1.0 / config.env.freq
        self._yaw_sp = None
        # Drone position, input-frame yaw and frame waypoint for rendering
        self._pos, self._yaw, self._waypoint = None, 0.0, None
        self.action_map = ActionMap(config.sim.drone, config.sim.dynamics, c_offset, c_scale)

    def compute_control(
        self, obs: dict[str, NDArray[np.floating]], info: dict | None = None
    ) -> NDArray[np.floating]:
        """Attitude command [roll, pitch, yaw, thrust] from the network's mean action."""
        batch = {k: np.asarray(v)[None] for k, v in obs.items()}
        heading = float(np.asarray(heading_yaw(batch))[0])
        if self.yaw_rate and self._yaw_sp is None:  # First step of an episode: hold the heading
            self._yaw_sp = heading
        x = build_obs(
            batch,
            self.nearest_poles,
            self.gate_frame,
            self.nearest_gates,
            self.frame_waypoint,
            self._last_act,
            self.exit_gate,
            self.all_gates,
            self.prev_gate,
            self.body_rates,
            self.frame_blend,
            self.next_rel_target,
            self.id_gates,
            self.pass_onehot,
            heading_frame=self.heading_frame,
            yaw_sp=np.array([self._yaw_sp], dtype=np.float32) if self.yaw_rate else None,
            skip_target_slot=self.skip_target_slot,
            simple_obs=self.simple_obs,
            pole_field=self.pole_field,
        )
        x = np.asarray(x)[0]
        if self.gate_frame:
            yaw = float(np.asarray(frame_yaw(batch, self.frame_waypoint, self.frame_blend))[0])
        else:
            yaw = None
        self._pos = np.asarray(obs["pos"])
        self._yaw = heading if self.heading_frame else (yaw or 0.0)
        if self.gate_frame and self.frame_waypoint > 0:
            self._waypoint = np.asarray(waypoint_pos(batch, self.frame_waypoint))
        if self.obs_mean.shape[0] > x.shape[0]:  # Run 18's actor: 51st input is the mass, nominal 0.5
            x = np.append(x, 0.5)
        h = np.clip((x - self.obs_mean) / self.obs_std, -self.obs_clip, self.obs_clip)
        h = actor_forward(self.params, h[None])[0]
        if self.yaw_rate:  # [roll, pitch, yaw setpoint, thrust]; the setpoint moves at the rate
            cmd, sp = self.action_map.attitude_yaw_rate(
                h, np.float32(self._yaw_sp), np.float32(heading), self.dt, self.world_tilt
            )
            self._yaw_sp = float(sp)
            return np.asarray(cmd, dtype=np.float32)
        cmd = np.asarray(self.action_map(h, yaw), dtype=np.float32)
        if self._last_act is not None:
            self._last_act = np.asarray(last_action_input(h, cmd), dtype=np.float32)[None]
        return cmd

    def episode_reset(self):
        """A new episode starts without a previous command and holds its initial heading."""
        if self._last_act is not None:
            self._last_act = np.zeros((1, 3), dtype=np.float32)
        self._yaw_sp = None

    def render_callback(self, sim: Sim):
        """Show the network's input frame at the drone and the point its x aims at."""
        if self._pos is not None:
            draw_input_frame(sim, self._pos, self._yaw)
        if self._waypoint is not None:
            draw_points(sim, self._waypoint, rgba=_AXIS_RGBA[0], size=0.03)

    def step_callback(
        self,
        action: NDArray[np.floating],
        obs: dict[str, NDArray[np.floating]],
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> bool:
        """The policy never ends the episode itself; the env ends it on finish, crash or timeout."""
        return False
