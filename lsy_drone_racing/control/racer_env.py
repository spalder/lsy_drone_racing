"""Training environment for the RL racer: race env with network actions, observations and reward.

Reward (Song et al. 2023, eq. 5), computed from the true env state:
    progress = d(t - p_prev) - d(t - p) toward a target point t of the target gate before the step,
               d(v) = sqrt(vx^2 + vy^2 + height_weight * vz^2) (height error counts more).
               t is the true gate center if the drone is in front of the gate (inside a 45 deg cone
               around its pass axis or in front of the opening), otherwise the approach point
               approach_dist in front of the gate on its axis. Both distances use the same t.
               For passes k with via_pass_dist[k] > 0, t is first the via point via_pass_dist[k] in
               front of the gate on its axis, until the drone is within via_radius of it (+via_bonus) or starts its approach
               already in front of the gate (curriculum help, removed in a later phase).
               With unrevealed_speed_cap > 0, progress per step is capped at that speed while the
               target gate is not revealed yet (still at its nominal pose in the observation).
    r = progress_coef * progress - rate_coef * |omega|      normal step
    r = ... + gate_bonus                                    step in which a gate is passed
    r = ... + gate_bonus + finish_bonus                     step in which the last gate is passed
    r = -crash_penalty                      step in which the drone crashes (contact or out of bounds)
                                            or flies backwards through the target gate (if enabled,
                                            ends the episode) or crosses the target gate's plane
                                            from its approach side to its far side without passing
                                            it (invisible gate wall, if enabled, ends the episode)
    r = -stall_penalty                      no gate passed for stall_time s (hover cutoff, ends episode)
    r = 0                                   step after finishing (env disables the drone one step late)

The env auto-resets one step after a termination. That step ignores the action and returns the first
observation of a new episode; info["valid"] is False for it and it must be masked out of training.

Start states: a fraction air_start_frac of the episodes starts mid-air instead of on the ground.
Mid-air starts are of two kinds:
- route (1 - front_start_frac): a random leg of the world's nominal route (its ground start -> its
  nominal gates in order), a uniform point on it plus Gaussian noise (std air_start_sigma per axis),
  clipped to the arena. Each world has its own route, so random layouts (level 3) work too.
- front (front_start_frac): 0.3-1.0 m in front of a random target gate on its axis (actual gate pose,
  pass direction respected) plus 0.05 m noise.
The target gate is set to the end of the leg / the chosen gate. Candidates too close to gate frames
or poles are rejected. The drone starts at rest with rotors at hover speed.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import jax
import jax.numpy as jp
import numpy as np
from gymnasium import spaces
from gymnasium.vector.utils import batch_space

from crazyflow.dynamics import load_params as load_dynamics_params

from lsy_drone_racing.control.racer_core import (
    C_OFFSET,
    C_SCALE,
    GATE_HALF_OPENING,
    ActionMap,
    _yaw_rotation,
    build_obs,
    frame_yaw,
    heading_yaw,
    last_action_input,
    obs_dim,
    object_groups,
    quat2mat,
    simple_layout,
)
from lsy_drone_racing.envs.drone_race import VecDroneRaceEnv
from lsy_drone_racing.envs.race_core import obs as race_obs
from lsy_drone_racing.envs.utils import gate_passed

# Drone center to pole axis (xy) at contact: pole radius 0.015 m + drone reach ~0.07 m
POLE_CONTACT = 0.085

GATE_DIAGONAL = 2 * GATE_HALF_OPENING * np.sqrt(2)  # Inner opening, 0.566 m
# Spawn box: inside the arena safety limits, above the floor and below the pole tops
SPAWN_LOW = np.array([-2.4, -1.4, 0.2])
SPAWN_HIGH = np.array([2.4, 1.4, 1.8])

if TYPE_CHECKING:
    from jax import Array

    from lsy_drone_racing.envs.race_core import EnvData


def target_gate(data: EnvData) -> tuple[Array, Array, Array, Array, Array]:
    """Pass index, center, orientation and pass axis (world frame) of each world's target gate."""
    n_pass = data.gate_sequence.shape[-1]
    n = data.n_gates_passed.shape[0]
    idx = jp.clip(data.n_gates_passed[:, 0], 0, n_pass - 1)
    gate_id = jp.broadcast_to(data.gate_sequence, (n, n_pass))[jp.arange(n), idx]
    direction = jp.broadcast_to(data.gate_sequence_direction, (n, n_pass))[jp.arange(n), idx]
    gate = data.gates_pos[jp.arange(n), gate_id]
    gate_quat = data.gates_quat[jp.arange(n), gate_id]
    axis = quat2mat(gate_quat)[..., 0] * direction[:, None]
    return idx, gate, gate_quat, axis


def in_front_of(p: Array, gate: Array, axis: Array) -> Array:
    """Inside a 45 deg cone around the pass axis on the approach side, or in front of the opening."""
    rel = p - gate
    along = jp.sum(rel * axis, axis=-1)  # Negative on the approach side
    lateral = jp.linalg.norm(rel - along[:, None] * axis, axis=-1)
    return (along < 0.0) & (lateral < jp.maximum(GATE_HALF_OPENING, -along))


def via_pending(data: EnvData, via_pass_dist: tuple[float, ...]) -> Array:
    """Whether the current target pass still requires its via point (not already in front of it)."""
    idx, gate, _, axis = target_gate(data)
    has_via = jp.asarray(via_pass_dist)[idx] > 0 if via_pass_dist else False
    return has_via & ~in_front_of(data.sim_data.states.pos[:, 0], gate, axis)


def exit_phase(data: EnvData, exit_dist: float) -> tuple[Array, Array]:
    """Whether each drone is still leaving the gate it passed last, and that gate's exit point.

    Leaving: less than exit_dist past the passed gate's plane (and within 0.5 m of its center). The
    exit point lies exit_dist behind the gate center along its pass direction.
    """
    n_pass = data.gate_sequence.shape[-1]
    n = data.n_gates_passed.shape[0]
    rows = jp.arange(n)
    k = data.n_gates_passed[:, 0]
    prev_idx = jp.clip(k - 1, 0, n_pass - 1)
    gate_id = jp.broadcast_to(data.gate_sequence, (n, n_pass))[rows, prev_idx]
    direction = jp.broadcast_to(data.gate_sequence_direction, (n, n_pass))[rows, prev_idx]
    center = data.gates_pos[rows, gate_id]
    axis = quat2mat(data.gates_quat[rows, gate_id])[..., 0] * direction[:, None]
    rel = data.sim_data.states.pos[:, 0] - center
    along = jp.sum(rel * axis, axis=-1)
    lateral = jp.linalg.norm(rel - along[:, None] * axis, axis=-1)
    leaving = (k >= 1) & (k < n_pass) & (along >= 0.0) & (along < exit_dist) & (lateral < 0.5)
    return leaving, center + exit_dist * axis


def illegal_crossing(prev: EnvData, data: EnvData) -> Array:
    """Whether each drone flew through a gate opening (N,) in a way that is not the target's pass.

    The only allowed crossing is the target gate in its pass direction (which the env counts as a
    pass). Any gate crossed backwards and any other gate crossed at all is illegal. Same opening box
    as the env's pass check (0.45 m), true gate poses.
    """
    n, n_gates = prev.gates_pos.shape[:2]
    n_pass = prev.gate_sequence.shape[-1]
    rows = jp.arange(n)
    idx = jp.clip(prev.n_gates_passed[:, 0], 0, n_pass - 1)
    target_id = jp.broadcast_to(prev.gate_sequence, (n, n_pass))[rows, idx]
    target_rev = jp.broadcast_to(prev.gate_sequence_direction, (n, n_pass))[rows, idx] < 0
    p_prev = prev.sim_data.states.pos[:, 0][:, None]
    p = data.sim_data.states.pos[:, 0][:, None]
    no = jp.zeros((n, n_gates), dtype=bool)
    fwd = gate_passed(p, p_prev, prev.gates_pos, prev.gates_quat, no, (0.45, 0.45))
    bwd = gate_passed(p, p_prev, prev.gates_pos, prev.gates_quat, ~no, (0.45, 0.45))
    is_target = jp.arange(n_gates)[None] == target_id[:, None]
    allowed = is_target & jp.where(target_rev[:, None], bwd, fwd)
    return ((fwd | bwd) & ~allowed).any(-1)


@partial(
    jax.jit,
    static_argnames=(
        "progress_coef",
        "height_weight",
        "approach_dist",
        "via_pass_dist",
        "via_radius",
        "via_bonus",
        "wrong_way_crash",
        "wall_crash",
        "unrevealed_cap_step",
        "rate_coef",
        "gate_bonus",
        "finish_bonus",
        "exit_dist",
        "ceiling",
        "any_gate_crash",
        "heading_coef",
        "velocity_heading_coef",
        "pole_coef",
        "pole_margin",
    ),
)
def racer_reward(
    prev: EnvData,
    data: EnvData,
    via_todo: Array,
    progress_coef: float,
    height_weight: float,
    approach_dist: float,
    via_pass_dist: tuple[float, ...],
    via_radius: float,
    via_bonus: float,
    wrong_way_crash: bool,
    wall_crash: bool,
    unrevealed_cap_step: float,
    rate_coef: float,
    crash_penalty: float,
    gate_bonus: float,
    finish_bonus: float,
    exit_dist: float = 0.0,
    ceiling: float = 0.0,
    any_gate_crash: bool = False,
    heading_coef: float = 0.0,
    velocity_heading_coef: float = 0.0,
    pole_coef: float = 0.0,
    pole_margin: float = 0.35,
) -> tuple[Array, dict[str, Array], Array]:
    """Reward, episode flags and the next via state for the transition prev -> data.

    via_todo marks worlds whose target gate still requires its via point (see via_pending).
    """
    n_pass = prev.gate_sequence.shape[-1]
    n_prev = prev.n_gates_passed[:, 0]
    n_now = data.n_gates_passed[:, 0]
    # Target gate before the step, also on the step in which it is passed
    idx, gate, gate_quat, axis = target_gate(prev)
    direction = jp.sign(jp.sum(axis * quat2mat(gate_quat)[..., 0], axis=-1))
    p_prev = prev.sim_data.states.pos[:, 0]
    p = data.sim_data.states.pos[:, 0]
    # Target point: the via point while pending, else the gate center from the front and the
    # approach point in front of the gate otherwise
    in_front = in_front_of(p_prev, gate, axis)
    target = jp.where(in_front[:, None], gate, gate - approach_dist * axis)
    via_dist = jp.asarray(via_pass_dist)[idx] if via_pass_dist else jp.zeros(idx.shape)
    via = gate - via_dist[:, None] * axis
    target = jp.where(via_todo[:, None], via, target)
    leaving = jp.zeros(idx.shape, dtype=bool)
    if exit_dist > 0:  # Right after a pass, progress first counts toward the passed gate's exit
        leaving, exit_point = exit_phase(prev, exit_dist)
        target = jp.where(leaving[:, None], exit_point, target)
    w = jp.array([1.0, 1.0, height_weight])
    d_prev = jp.sqrt(jp.sum(w * (target - p_prev) ** 2, axis=-1))
    progress = d_prev - jp.sqrt(jp.sum(w * (target - p) ** 2, axis=-1))
    if unrevealed_cap_step > 0:  # Speed cap: no extra progress while the target is not revealed
        n_pass_seq = prev.gate_sequence.shape[-1]
        gate_id = jp.broadcast_to(prev.gate_sequence, (idx.shape[0], n_pass_seq))[
            jp.arange(idx.shape[0]), idx
        ]
        revealed = prev.gates_visited[jp.arange(idx.shape[0]), 0, gate_id]
        progress = jp.where(revealed, progress, jp.minimum(progress, unrevealed_cap_step))
    rate_pen = rate_coef * jp.linalg.norm(data.sim_data.states.ang_vel[:, 0], axis=-1)
    via_reached = via_todo & (jp.linalg.norm(p - via, axis=-1) < via_radius)

    just_finished = (n_prev < n_pass) & (n_now >= n_pass)
    after_finish = n_prev >= n_pass
    crashed = data.disabled_drones[:, 0] & ~after_finish & ~just_finished
    passed = (n_now > n_prev) & ~after_finish
    # Rules only apply to real steps: on the auto-reset step the drone jumps to its new start
    valid = ~prev.marked_for_reset
    rule = valid & ~crashed & ~after_finish
    # Crossing the target gate's opening against the pass direction
    wrong_way = gate_passed(
        p[:, None], p_prev[:, None], gate[:, None], gate_quat[:, None], (direction > 0)[:, None],
        (0.45, 0.45),
    )[:, 0]
    wrong_way = wrong_way & rule & wrong_way_crash
    # Invisible wall in the target gate's plane: getting from its approach side to its far side
    # without passing the gate counts as a crash. Back to front is allowed (gate 0 sits in gate 1's
    # plane, so every drone crosses it that way right after gate 0).
    behind_prev = jp.sum((p_prev - gate) * axis, axis=-1) >= 0
    behind_now = jp.sum((p - gate) * axis, axis=-1) >= 0
    wall = ~behind_prev & behind_now & ~passed & rule & wall_crash
    # Flying higher than the poles counts as a crash (ceiling > 0)
    above = (p[:, 2] > ceiling) & (ceiling > 0) & rule & ~just_finished
    # Through a gate that is not the target's pass (any gate backwards, any other gate at all)
    illegal = illegal_crossing(prev, data) & rule & ~just_finished
    illegal_crash = illegal & any_gate_crash
    reward = progress_coef * progress - rate_pen + gate_bonus * passed + via_bonus * via_reached
    if heading_coef > 0:  # Nose toward the target gate: 0 when aligned, -2 * coef when opposite
        nose = quat2mat(data.sim_data.states.quat[:, 0])[:, :2, 0]
        to_gate = gate[:, :2] - p[:, :2]
        cos = jp.sum(nose * to_gate, -1) / jp.maximum(
            jp.linalg.norm(nose, axis=-1) * jp.linalg.norm(to_gate, axis=-1), 1e-6
        )
        reward = reward + heading_coef * (cos - 1.0)
    if velocity_heading_coef > 0:  # Nose along the horizontal velocity: linear in the angle
        nose = quat2mat(data.sim_data.states.quat[:, 0])[:, :2, 0]
        v_xy = data.sim_data.states.vel[:, 0, :2]
        angle = jp.abs(
            (jp.arctan2(nose[:, 1], nose[:, 0]) - jp.arctan2(v_xy[:, 1], v_xy[:, 0]) + jp.pi)
            % (2 * jp.pi) - jp.pi
        )
        # Below 0.5 m/s the direction of motion is noise (hover, takeoff): fade the term out
        weight = jp.clip(jp.linalg.norm(v_xy, axis=-1) / 0.5, 0.0, 1.0)
        reward = reward - velocity_heading_coef * angle / jp.pi * weight
    if pole_coef > 0:  # Pole clearance: linear from pole_margin (xy, pole axis) to contact
        d = jp.linalg.norm(data.obstacles_pos[..., :2] - p[:, None, :2], axis=-1).min(-1)
        near = jp.clip((pole_margin - d) / (pole_margin - POLE_CONTACT), 0.0, 1.0)
        reward = reward - pole_coef * near
    reward = reward + finish_bonus * just_finished
    reward = jp.where(crashed | wrong_way | wall | above | illegal_crash, -crash_penalty, reward)
    reward = jp.where(after_finish, 0.0, reward)
    # New target (gate passed) or new episode (auto-reset): recompute; else keep until reached
    new_target = passed | ~valid
    via_todo = jp.where(new_target, via_pending(data, via_pass_dist), via_todo & ~via_reached)
    info = {
        "valid": valid,
        "passed": passed,
        "finished": just_finished,
        "crashed": crashed,
        "wrong_way": wrong_way,
        "wall": wall,
        "via_reached": via_reached,
        "gates_passed": n_now,
        "progress": progress,
        "leaving": leaving,
        "ceiling": above,
        "illegal": illegal,  # Detected even when it is not a crash (any_gate_crash off)
        "illegal_crash": illegal_crash,
    }
    return reward, info, via_todo


@partial(jax.jit, static_argnames=("stall_steps",))
def stall_cutoff(
    data: EnvData,
    since_pass: Array,
    reward: Array,
    terminated: Array,
    info: dict[str, Array],
    stall_steps: int,
    penalty: float,
) -> tuple[EnvData, Array, Array, Array, dict[str, Array]]:
    """End episodes without a gate pass for stall_steps steps (reward -penalty), wrong-way passes and
    gate-wall hits.

    The drone is marked disabled and for reset, so the env resets it on the next step exactly like
    after a crash (that step is then invalid). Wrong-way passes and wall hits already carry their
    reward.
    """
    since_pass = jp.where(~info["valid"] | info["passed"], 0, since_pass + 1)
    rule_crash = info["wrong_way"] | info["wall"] | info["ceiling"] | info["illegal_crash"]
    stalled = (since_pass >= stall_steps) & info["valid"] & ~terminated & (stall_steps > 0)
    stalled = stalled & ~rule_crash
    end = stalled | (rule_crash & ~terminated)
    data = data.replace(
        disabled_drones=data.disabled_drones | end[:, None],
        marked_for_reset=data.marked_for_reset | end,
    )
    reward = jp.where(stalled, -penalty, reward)
    return data, since_pass, reward, terminated | end, info | {"stalled": stalled}


def privileged_obs_dim(n_gates: int, n_poles: int, n_pass: int) -> int:
    """Number of privileged critic inputs (privileged_obs)."""
    return (n_pass + 1) + 5 * n_gates + 2 * n_poles + 3


def privileged_obs(
    data: EnvData,
    yaw: Array,
    since_pass: Array,
    crash_penalty: float,
    stall_steps: int,
    exit_dist: float,
) -> Array:
    """Critic-only inputs (asymmetric actor-critic), in the same frame as the policy inputs.

    [pass one-hot (n_pass + 1), true gate centers (3 per gate) and pass-axis headings (2 per gate),
     true pole positions (2 per pole), time since the last pass / stall_steps, leaving the passed
     gate (exit phase), crash penalty / 30]. True poses are known before the drone reveals them;
    the timer and the penalty let the value function see the hover cutoff and the penalty ramp.
    """
    n = data.n_gates_passed.shape[0]
    n_pass = data.gate_sequence.shape[-1]
    p = data.sim_data.states.pos[:, 0]
    rot_z = _yaw_rotation(yaw)
    stage = jax.nn.one_hot(jp.clip(data.n_gates_passed[:, 0], 0, n_pass), n_pass + 1)
    gates = (data.gates_pos - p[:, None]) @ rot_z
    heading = (quat2mat(data.gates_quat)[..., 0] @ rot_z)[..., :2]
    heading = heading / jp.maximum(jp.linalg.norm(heading, axis=-1, keepdims=True), 1e-6)
    poles = (data.obstacles_pos[..., :2] - p[:, None, :2]) @ rot_z[:, :2, :2]
    timer = since_pass.astype(p.dtype) / (stall_steps if stall_steps > 0 else 250)
    leaving = exit_phase(data, exit_dist)[0] if exit_dist > 0 else jp.zeros(n, dtype=bool)
    flat = [x.reshape(n, -1) for x in (stage, gates, heading, poles)]
    extra = [timer, leaving.astype(p.dtype), jp.full(n, crash_penalty / 30.0, p.dtype)]
    return jp.concatenate([*flat, jp.stack(extra, -1)], -1)


class RacerEnv(VecDroneRaceEnv):
    """Vectorized race env taking network actions in [-1, 1]^3 and returning network observations.

    nearest_poles selects the pole inputs (racer_core.build_obs): 0 = all poles in ID order.
    gate_frame expresses observations and actions in the target-gate frame instead of world axes.
    nearest_gates adds that many other gates (not target or next) as obstacles, nearest first.
    frame_waypoint > 0 aims the gate frame's x at a point that far behind the target gate.
    last_action adds the previous command to the observation (0 at the start of an episode).
    exit_gate > 0 shows a virtual gate that far behind the last gate as the next gate on the last pass.
    all_gates lists every gate as an obstacle (nearest first) instead of nearest_gates other gates.
    simple_obs uses run 28's input layout (racer_core.simple_obs_input; needs heading_frame and
    yaw_rate); pole_field > 0 adds the pole field with that length (m) to it.
    """

    def __init__(
        self,
        *args: object,
        progress_coef: float = 1.0,
        height_weight: float = 1.0,
        approach_dist: float = 0.0,
        via_pass_dist: tuple[float, ...] = (),
        via_radius: float = 0.25,
        via_bonus: float = 2.0,
        wrong_way_crash: bool = False,
        wall_crash: bool = False,
        unrevealed_speed_cap: float = 0.0,
        rate_coef: float = 0.01,
        crash_penalty: float = 10.0,
        gate_bonus: float = 0.0,
        finish_bonus: float = 10.0,
        air_start_frac: float = 0.5,
        air_start_sigma: float = GATE_DIAGONAL / 2,
        front_start_frac: float = 0.0,
        stall_time: float = 0.0,
        stall_penalty: float = 10.0,
        c_offset: float = C_OFFSET,
        c_scale: float = C_SCALE,
        nearest_poles: int = 0,
        gate_frame: bool = False,
        nearest_gates: int = 0,
        frame_waypoint: float = 0.0,
        last_action: bool = False,
        exit_gate: float = 0.0,
        all_gates: bool = False,
        prev_gate: bool = False,
        body_rates: bool = False,
        exit_dist: float = 0.0,
        air_start_speed: float = 0.0,
        privileged_critic: bool = False,
        frame_blend: float = 0.0,
        next_rel_target: bool = False,
        id_gates: bool = False,
        pass_onehot: bool = False,
        ceiling: float = 0.0,
        any_gate_crash: bool = False,
        control: str = "attitude",
        heading_frame: bool = False,
        yaw_rate: bool = False,
        heading_coef: float = 0.0,
        velocity_heading_coef: float = 0.0,
        pole_coef: float = 0.0,
        pole_margin: float = 0.35,
        skip_target_slot: bool = False,
        air_start_yaw: bool = False,
        pass_start_frac: float = 0.0,
        pole_start_frac: float = 0.0,
        approach_start_frac: float = 0.0,
        targeted_start_speed: tuple[float, float] = (1.0, 3.0),
        simple_obs: bool = False,
        pole_field: float = 0.0,
        **kwargs: object,
    ):
        """Create the race env in attitude mode. Remaining arguments go to VecDroneRaceEnv."""
        # Needed by build_reset_fn, which the parent constructor calls
        self.air_start_frac = air_start_frac
        self.air_start_sigma = air_start_sigma
        self.front_start_frac = front_start_frac
        self.air_start_speed = air_start_speed
        self.ceiling = ceiling  # Mid-air starts stay 0.1 m below it
        self.air_start_yaw = air_start_yaw  # Mid-air starts get a random heading
        # Targeted mid-air starts (fractions of the mid-air starts, besides front_start_frac):
        # just behind a passed gate, and with a pole between the drone and its target
        self.pass_start_frac = pass_start_frac
        self.pole_start_frac = pole_start_frac
        # Approach starts: on a leg 1-2.5 m before the pole nearest to it, flying at the target
        self.approach_start_frac = approach_start_frac
        self.targeted_start_speed = tuple(targeted_start_speed)
        assert control in ("attitude", "body_rate"), f"Unknown control {control}"
        super().__init__(*args, control_mode=control, **kwargs)
        action_map = ActionMap(self.sim.drone, self.sim.dynamics, c_offset, c_scale)
        self._action_map = jax.jit(action_map.__call__)
        # Action modes: attitude (3 outputs, yaw 0), attitude with a yaw-rate output (4 outputs,
        # yaw setpoint kept per world) or body rates (4 outputs)
        self._mode = "body_rate" if control == "body_rate" else (
            "yaw_rate" if yaw_rate else "attitude"
        )
        # Yaw-rate output with inputs in world axes: the tilt outputs are world tilts too
        world_tilt = yaw_rate and not heading_frame and not gate_frame
        self._attitude_yaw_rate = jax.jit(
            partial(action_map.attitude_yaw_rate, dt=1.0 / self.settings.freq, world_tilt=world_tilt)
        )
        self._body_rates = jax.jit(action_map.body_rates)
        self._heading = jax.jit(heading_yaw)
        self._yaw_sp = jp.zeros(self.num_envs)  # Yaw setpoint (yaw_rate mode)
        self._build_obs = jax.jit(
            partial(
                build_obs,
                nearest_poles=nearest_poles,
                gate_frame=gate_frame,
                nearest_gates=nearest_gates,
                frame_waypoint=frame_waypoint,
                exit_gate=exit_gate,
                all_gates=all_gates,
                prev_gate=prev_gate,
                body_rates=body_rates,
                frame_blend=frame_blend,
                next_rel_target=next_rel_target,
                id_gates=id_gates,
                pass_onehot=pass_onehot,
                heading_frame=heading_frame,
                skip_target_slot=skip_target_slot,
                simple_obs=simple_obs,
                pole_field=pole_field,
            )
        )
        # Yaw of the frame the last observation was built in; the next action is in that frame
        if heading_frame:
            self._frame_yaw = self._heading
        elif gate_frame:
            self._frame_yaw = jax.jit(partial(frame_yaw, waypoint=frame_waypoint, blend=frame_blend))
        else:
            self._frame_yaw = None
        self._yaw = None
        # Previous command (last_action_input) per world, or None without the last-action input
        self._last_act = jp.zeros((self.num_envs, 3)) if last_action else None
        self._last_action_input = jax.jit(last_action_input)
        n_gates = len(self.track.gates) if all_gates else nearest_gates
        n_poles = nearest_poles or len(self.track.obstacles)
        n_id = len(self.track.gates) if id_gates else 0
        n_onehot = int(self.data.gate_sequence.shape[0]) + 1 if pass_onehot else 0
        if simple_obs:
            assert heading_frame and self._mode == "yaw_rate", "simple_obs: heading frame, yaw rate"
            n_obs, self.obs_groups = simple_layout(
                len(self.track.gates), len(self.track.obstacles), pole_field > 0
            )
        else:
            n_obs = obs_dim(
                n_poles, n_gates, last_action, prev_gate, body_rates, n_id, n_onehot,
                yaw_input=self._mode == "yaw_rate",
            )
            # Per-object input blocks (ID gates, poles) for shared encoders in the policy
            self.obs_groups = object_groups(n_poles, n_gates, prev_gate, n_id)
        # Mask inputs of masked groups (slot flags): left out of the normalization
        self.raw_obs_cols = [
            i for g in self.obs_groups if len(g) > 3 and g[3] >= 0 for i in range(g[3], g[3] + g[2])
        ]
        # Hover cutoff: steps without a gate pass before the episode ends (0 disables it)
        stall_steps = int(round(stall_time * self.settings.freq))
        self._stall = partial(stall_cutoff, stall_steps=stall_steps)
        self._stall_steps = stall_steps
        # Failure costs are runtime values so that training can ramp them (set_penalties)
        self._crash_penalty, self._stall_penalty = float(crash_penalty), float(stall_penalty)
        # Mid-air start legs (target passes) are drawn from these logits (set_leg_weights)
        self._leg_logits = jp.zeros(int(self.data.gate_sequence.shape[0]))
        self._exit_dist = float(exit_dist)
        # Asymmetric actor-critic: the critic also gets privileged_obs (info["critic_obs"])
        self._privileged = jax.jit(
            partial(privileged_obs, stall_steps=stall_steps, exit_dist=float(exit_dist))
        ) if privileged_critic else None
        n_priv = privileged_obs_dim(
            len(self.track.gates), len(self.track.obstacles), self.data.gate_sequence.shape[0]
        )
        self.critic_obs_dim = n_obs + (n_priv if privileged_critic else 0)
        self._since_pass = jp.zeros(self.num_envs, dtype=jp.int32)
        via_pass_dist = tuple(float(d) for d in via_pass_dist)
        self._via_pending = jax.jit(partial(via_pending, via_pass_dist=via_pass_dist))
        self._via_todo = self._via_pending(self.data)
        self._reward = partial(
            racer_reward,
            progress_coef=progress_coef,
            height_weight=height_weight,
            approach_dist=approach_dist,
            via_pass_dist=tuple(float(d) for d in via_pass_dist),
            via_radius=via_radius,
            via_bonus=via_bonus,
            wrong_way_crash=wrong_way_crash,
            wall_crash=wall_crash,
            unrevealed_cap_step=unrevealed_speed_cap / self.settings.freq,
            rate_coef=rate_coef,
            gate_bonus=gate_bonus,
            finish_bonus=finish_bonus,
            exit_dist=float(exit_dist),
            ceiling=float(ceiling),
            any_gate_crash=any_gate_crash,
            heading_coef=float(heading_coef),
            velocity_heading_coef=float(velocity_heading_coef),
            pole_coef=float(pole_coef),
            pole_margin=float(pole_margin),
        )
        act_dim = 3 if self._mode == "attitude" else 4
        self.single_action_space = spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32)
        self.action_space = batch_space(self.single_action_space, self.num_envs)
        self.single_observation_space = spaces.Box(-np.inf, np.inf, shape=(n_obs,))
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)

    def build_reset_fn(self):  # noqa: ANN201
        """Build the mid-air start function (self._air_start) and return the plain race env reset.

        Mid-air starts are applied by reset() and, for worlds the step function auto-reset, by
        step(), so that the leg weights can change during training without recompiling.
        """
        base_reset = super().build_reset_fn()
        # Rotor speed whose thrust carries the nominal mass: rpm2thrust = [c0, c1, c2] in c0+c1*w+c2*w^2
        params = load_dynamics_params(self.sim.dynamics, self.sim.drone)
        c0, c1, c2 = (float(c) for c in params["rpm2thrust"])
        f = float(params["mass"]) * 9.81 / 4
        hover_rotor = (-c1 + np.sqrt(c1**2 - 4 * c2 * (c0 - f))) / (2 * c2)
        frac, sigma, front_frac = self.air_start_frac, self.air_start_sigma, self.front_start_frac
        seq, seq_dir = self.data.gate_sequence, self.data.gate_sequence_direction
        low, high = jp.asarray(SPAWN_LOW), jp.asarray(SPAWN_HIGH)
        if self.ceiling > 0:
            high = high.at[2].set(min(float(SPAWN_HIGH[2]), self.ceiling - 0.1))
        n_candidates = 8

        def clear(pos: Array, data: EnvData) -> Array:
            """Candidates (n, K, 3) at least ~0.1 m away from all gate frames and poles."""
            rot = quat2mat(data.gates_quat)  # (n, G, 3, 3)
            local = jp.einsum("ngji,nkgj->nkgi", rot, pos[:, :, None] - data.gates_pos[:, None])
            ring = jp.maximum(jp.abs(local[..., 1]), jp.abs(local[..., 2]))
            # Frame occupies 0.2 m (opening) to 0.36 m (outer edge) around the center, plus margin
            # Also not in an opening: the first step could cross it (pass or gate rule)
            in_frame = (jp.abs(local[..., 0]) < 0.12) & (ring < 0.48)
            d_pole = jp.linalg.norm(pos[:, :, None, :2] - data.obstacles_pos[:, None, :, :2], axis=-1)
            return ~in_frame.any(-1) & (d_pole > 0.12).all(-1)

        speed = self.air_start_speed
        random_yaw = self.air_start_yaw

        pass_frac, pole_frac = self.pass_start_frac, self.pole_start_frac
        appr_frac = self.approach_start_frac
        v_lo, v_hi = self.targeted_start_speed

        def air_start(data: EnvData, mask: Array, leg_logits: Array) -> EnvData:
            n = data.steps.shape[0]
            keys = jax.random.split(data.sim_data.core.rng_key, 18)
            key, k_air, k_leg, k_u, k_noise, k_kind, k_fleg, k_fd, k_fnoise, k_speed, k_yaw = keys[:11]
            k_pleg, k_pu, k_oleg, k_ou, k_vt, k_yawn = keys[11:17]
            k_aleg, k_au = jax.random.split(keys[17])
            rows = jp.arange(n)
            shape = (n, n_candidates)
            # Start kind per world: front, pass, pole or (the rest) route
            kind_u = jax.random.uniform(k_kind, (n,))
            front = kind_u < front_frac
            passk = (kind_u >= front_frac) & (kind_u < front_frac + pass_frac)
            polek = (kind_u >= front_frac + pass_frac) & (kind_u < front_frac + pass_frac + pole_frac)
            apprk = (kind_u >= front_frac + pass_frac + pole_frac) & (
                kind_u < front_frac + pass_frac + pole_frac + appr_frac
            )
            # Route starts: point on a leg of the world's nominal route plus noise. The route runs
            # from the world's ground start (just reset) through its nominal gates in pass order.
            start = data.sim_data.states.pos[:, 0]
            route = jp.concatenate([start[:, None], data.nominal_gates_pos[:, seq]], axis=1)
            leg = jax.random.categorical(k_leg, leg_logits, shape=shape)
            u = jax.random.uniform(k_u, (*shape, 1))
            leg_a, leg_b = route[rows[:, None], leg], route[rows[:, None], leg + 1]
            cand = leg_a + u * (leg_b - leg_a)
            cand = cand + sigma * jax.random.normal(k_noise, cand.shape)
            # Front starts: on the axis in front of the target gate (approach side of the pass)
            fleg = jax.random.categorical(k_fleg, leg_logits, shape=shape)
            gid = seq[fleg]
            axis = quat2mat(data.gates_quat)[rows[:, None], gid][..., 0] * seq_dir[fleg][..., None]
            dist = jax.random.uniform(k_fd, (*shape, 1), minval=0.3, maxval=1.0)
            fcand = data.gates_pos[rows[:, None], gid] - dist * axis
            fcand = fcand + 0.05 * jax.random.normal(k_fnoise, fcand.shape)
            # Pass starts: 0.15-0.5 m behind the gate just passed, inside its opening's outline,
            # moving on along its pass axis; the target is the next gate
            pleg = jp.maximum(jax.random.categorical(k_pleg, leg_logits, shape=shape), 1)
            pgid = seq[pleg - 1]
            prot = quat2mat(data.gates_quat)[rows[:, None], pgid]  # (n, K, 3, 3)
            paxis = prot[..., 0] * seq_dir[pleg - 1][..., None]
            pu = jax.random.uniform(
                k_pu, (*shape, 3), minval=jp.array([0.15, -0.12, -0.12]),
                maxval=jp.array([0.5, 0.12, 0.12]),
            )
            pcand = (
                data.gates_pos[rows[:, None], pgid] + pu[..., :1] * paxis
                + pu[..., 1:2] * prot[..., 1] + pu[..., 2:] * prot[..., 2]
            )
            # Pole starts: 0.4-1.2 m from the pole of the target's leg (pole k is placed near the
            # leg into gate k), on the side away from the target, so the pole is in the way
            oleg = jax.random.categorical(k_oleg, leg_logits, shape=shape)
            pole = data.obstacles_pos[rows[:, None], oleg % data.obstacles_pos.shape[1]]
            to_target = data.gates_pos[rows[:, None], seq[oleg]][..., :2] - pole[..., :2]
            to_target = to_target / jp.maximum(jp.linalg.norm(to_target, axis=-1, keepdims=True), 1e-6)
            side = jp.stack([-to_target[..., 1], to_target[..., 0]], -1)
            ou = jax.random.uniform(
                k_ou, (*shape, 3), minval=jp.array([0.4, -0.15, 0.4]),
                maxval=jp.array([1.2, 0.15, 1.3]),
            )
            oxy = pole[..., :2] - ou[..., :1] * to_target + ou[..., 1:2] * side
            ocand = jp.concatenate([oxy, ou[..., 2:]], -1)
            # Approach starts: on a leg of the route, 1-2.5 m (along the leg) before the pole nearest
            # to the leg's line, flying at the target: the pole is in or near the direct line
            aleg = jax.random.categorical(k_aleg, leg_logits, shape=shape)
            a0, a1 = route[rows[:, None], aleg], route[rows[:, None], aleg + 1]  # (n, K, 3)
            seg = a1 - a0
            seg_len = jp.maximum(jp.linalg.norm(seg[..., :2], axis=-1, keepdims=True), 1e-6)
            dir_xy = seg[..., :2] / seg_len
            rel = data.obstacles_pos[:, None, :, :2] - a0[:, :, None, :2]  # (n, K, P, 2)
            s_along = jp.clip(jp.sum(rel * dir_xy[:, :, None], -1), 0.0, seg_len)
            lat = jp.linalg.norm(rel - s_along[..., None] * dir_xy[:, :, None], axis=-1)
            s_pole = jp.take_along_axis(s_along, jp.argmin(lat, -1)[..., None], -1)  # (n, K, 1)
            au = jax.random.uniform(
                k_au, (*shape, 3), minval=jp.array([1.0, -0.2, -0.1]),
                maxval=jp.array([2.5, 0.2, 0.1]),
            )
            s0 = jp.clip(s_pole - au[..., :1], 0.3, jp.maximum(seg_len - 0.3, 0.3))
            side = jp.stack([-dir_xy[..., 1], dir_xy[..., 0]], -1)
            acand = a0 + s0 / seg_len * seg
            acand = acand + jp.concatenate([au[..., 1:2] * side, au[..., 2:]], -1)
            acand = acand.at[..., 2].set(jp.maximum(acand[..., 2], 0.3))
            kind = lambda f, p_, o, a_, r: jp.where(  # noqa: E731
                front[:, None, None], f, jp.where(passk[:, None, None], p_, jp.where(
                    polek[:, None, None], o, jp.where(apprk[:, None, None], a_, r)))
            )
            cand = jp.clip(kind(fcand, pcand, ocand, acand, cand), low, high)
            leg = kind(
                fleg[..., None], pleg[..., None], oleg[..., None], aleg[..., None], leg[..., None]
            )[..., 0]
            ok = clear(cand, data)
            pick = jp.argmax(ok, axis=1)  # First clear candidate
            leg, pos = leg[rows, pick], cand[rows, pick][:, None]
            # Worlds without any clear candidate keep their ground start
            air = mask & (jax.random.uniform(k_air, (n,)) < frac) & ok[rows, pick]
            a = air[:, None, None]
            # Initial velocity: route and front starts toward the target gate at U(0,
            # air_start_speed); pass starts on along the passed gate's axis and pole starts toward
            # the target at U(targeted_start_speed)
            to_gate = data.gates_pos[rows, seq[leg]] - pos[:, 0]
            to_gate = to_gate / jp.maximum(jp.linalg.norm(to_gate, axis=-1, keepdims=True), 1e-6)
            v_t = jax.random.uniform(k_vt, (n, 1), minval=v_lo, maxval=v_hi)
            v0 = jp.where(
                passk[:, None], v_t * paxis[rows, pick],
                jp.where((polek | apprk)[:, None], v_t * to_gate,
                         speed * jax.random.uniform(k_speed, (n, 1)) * to_gate),
            )
            states = data.sim_data.states
            states = states.replace(
                pos=jp.where(a, pos, states.pos),
                vel=jp.where(a, v0[:, None], states.vel),
                ang_vel=jp.where(a, 0.0, states.ang_vel),
                rotor_vel=jp.where(a, hover_rotor, states.rotor_vel),
            )
            if random_yaw:  # Level; random heading, pass and pole starts roughly along their motion
                yaw = jax.random.uniform(k_yaw, (n,), minval=-jp.pi, maxval=jp.pi)
                along = jp.arctan2(v0[:, 1], v0[:, 0])
                along = along + jax.random.uniform(k_yawn, (n,), minval=-0.5, maxval=0.5)
                half = jp.where(passk | polek | apprk, along, yaw) / 2
                zero = jp.zeros_like(half)
                quat = jp.stack([zero, zero, jp.sin(half), jp.cos(half)], -1)[:, None]
                states = states.replace(quat=jp.where(a, quat, states.quat))
            p = states.pos
            core = data.sim_data.core.replace(rng_key=key)
            # Sensor reveal flags as seen from the new position
            d_gates = jp.linalg.norm(p[..., None, :2] - data.gates_pos[:, None, :, :2], axis=-1)
            d_obst = jp.linalg.norm(p[..., None, :2] - data.obstacles_pos[:, None, :, :2], axis=-1)
            return data.replace(
                sim_data=data.sim_data.replace(states=states, core=core),
                n_gates_passed=jp.where(air[:, None], leg[:, None], data.n_gates_passed),
                last_drone_pos=jp.where(a, p, data.last_drone_pos),
                takeoff_pos=jp.where(a, p, data.takeoff_pos),
                gates_visited=jp.where(a, d_gates < data.sensor_range, data.gates_visited),
                obstacles_visited=jp.where(a, d_obst < data.sensor_range, data.obstacles_visited),
            )

        self._air_start = jax.jit(air_start)
        return base_reset

    def set_penalties(self, crash: float, stall: float):
        """Set the crash (also gate wall) and hover-cutoff penalties, e.g. for a training ramp."""
        self._crash_penalty, self._stall_penalty = float(crash), float(stall)

    def set_leg_weights(self, weights: Array):
        """Set the probabilities of the target passes that mid-air starts begin at."""
        self._leg_logits = jp.log(jp.asarray(weights, dtype=jp.float32) + 1e-8)

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[Array, dict]:
        """Reset all worlds and return network observations."""
        obs, info = super().reset(seed=seed, options=options)
        if self.air_start_frac > 0:
            all_worlds = jp.ones(self.num_envs, dtype=bool)
            self.data = self._air_start(self.data, all_worlds, self._leg_logits)
            obs = {k: v[:, 0] for k, v in race_obs(self.data).items()}
        self._via_todo = self._via_pending(self.data)
        self._since_pass = jp.zeros(self.num_envs, dtype=jp.int32)
        if self._last_act is not None:
            self._last_act = jp.zeros((self.num_envs, 3))
        self._yaw_sp = self._heading(obs)  # Start by holding the current heading
        x = self._observe(obs)
        return x, self._with_critic_obs(dict(info), x)

    def step(self, action: Array) -> tuple[Array, Array, Array, Array, dict]:
        """Step all worlds with network actions (N, 3) or (N, 4) (yaw rate, body rates)."""
        prev = self.data
        if self._mode == "yaw_rate":
            heading = self._heading({"quat": prev.sim_data.states.quat[:, 0]})
            cmd, self._yaw_sp = self._attitude_yaw_rate(action, self._yaw_sp, heading)
        elif self._mode == "body_rate":
            cmd = self._body_rates(action)
        else:
            cmd = self._action_map(action, self._yaw)
        obs, _, terminated, truncated, _ = super().step(cmd)
        reward, info, self._via_todo = self._reward(
            prev, self.data, self._via_todo, crash_penalty=self._crash_penalty
        )
        self.data, self._since_pass, reward, terminated, info = self._stall(
            self.data, self._since_pass, reward, terminated, info, penalty=self._stall_penalty
        )
        if self.air_start_frac > 0:  # Worlds the step auto-reset (the junk step) start mid-air
            self.data = self._air_start(self.data, prev.marked_for_reset, self._leg_logits)
            obs = {k: v[:, 0] for k, v in race_obs(self.data).items()}
        if self._last_act is not None:  # The auto-reset step starts a new episode: no last action
            last = self._last_action_input(action, cmd)
            self._last_act = jp.where(info["valid"][:, None], last, 0.0)
        if self._mode == "yaw_rate":  # A new episode starts by holding its initial heading
            self._yaw_sp = jp.where(info["valid"], self._yaw_sp, self._heading(obs))
        x = self._observe(obs)
        return x, reward, terminated, truncated, self._with_critic_obs(info, x)

    def _with_critic_obs(self, info: dict, x: Array) -> dict:
        """Add the critic input (policy input + privileged_obs) as info["critic_obs"]."""
        if self._privileged is None:
            return info
        yaw = self._yaw if self._yaw is not None else jp.zeros(self.num_envs)
        extra = self._privileged(self.data, yaw, self._since_pass, self._crash_penalty)
        return info | {"critic_obs": jp.concatenate([x, extra], -1)}

    def _observe(self, obs: dict[str, Array]) -> Array:
        """Network observations from race observations; remembers the frame for the next action."""
        if self._frame_yaw is not None:
            self._yaw = self._frame_yaw(obs)
        kwargs = {}
        if self._last_act is not None:
            kwargs["last_act"] = self._last_act
        if self._mode == "yaw_rate":
            kwargs["yaw_sp"] = self._yaw_sp
        return self._build_obs(obs, **kwargs)
