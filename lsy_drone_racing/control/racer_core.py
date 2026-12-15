"""Shared pieces of the RL racer used by both training and deployment.

The network outputs a = [a_c, a_roll, a_pitch] in [-1, 1]^3. The action mapping turns this into the
attitude command [roll, pitch, yaw, thrust] of the race environment. See notes.md for the design.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jp
import numpy as np
from crazyflow.dynamics import load_params as load_dynamics_params

if TYPE_CHECKING:
    from jax import Array

# Mass-normalized thrust c = C_OFFSET + C_SCALE * a_c. a_c = 0 is hover at the nominal mass. C_SCALE
# reaches past the thrust limits so that max thrust is reached at a_c ~ 0.96, which tanh can output.
# Checkpoints store the constants they were trained with (runs before this change: 10.19 / 8.6).
C_OFFSET = 9.81
C_SCALE = 9.0
TILT_SCALE = jp.pi / 2  # Full env range, required to lead attitude setpoints
YAW_RATE_MAX = jp.pi  # rad/s: yaw-rate output (attitude with yaw rate, body rates)
YAW_LEAD_MAX = 0.5  # rad: the yaw setpoint stays within this of the measured heading
BODY_RATE_MAX = 10.0  # rad/s: roll- and pitch-rate outputs (body-rate control)

GATE_HALF_OPENING = 0.2  # Inner opening is 0.4 m square
# A switched-off ID gate slot (skip_target_slot): all corner coordinates this far away, flag -1
OFF_SLOT_DIST = 10.0
# Inner corners in the gate frame, seen by a drone approaching along +x (x forward, y left, z up):
# top-left, top-right, bottom-right, bottom-left. Reverse passes mirror y.
_GATE_CORNERS = GATE_HALF_OPENING * jp.array(
    [[0.0, 1.0, 1.0], [0.0, -1.0, 1.0], [0.0, -1.0, -1.0], [0.0, 1.0, -1.0]]
)


def quat2mat(q: Array) -> Array:
    """Rotation matrices (..., 3, 3) from xyzw quaternions (..., 4)."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return jp.stack(
        [
            jp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            jp.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            jp.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def _tilt_axis(roll: Array, pitch: Array) -> tuple[Array, Array, Array]:
    """Thrust axis of a roll/pitch command with yaw 0.

    The env builds the attitude as R = Rz(yaw) Ry(pitch) Rx(roll) (scipy "xyz"), so the axis is
    (sin p cos r, -sin r, cos p cos r).
    """
    return jp.sin(pitch) * jp.cos(roll), -jp.sin(roll), jp.cos(pitch) * jp.cos(roll)


def _axis_tilt(zx: Array, zy: Array, zz: Array) -> tuple[Array, Array]:
    """Roll and pitch (yaw 0) whose thrust axis is (zx, zy, zz); zz >= 0 for |roll|, |pitch| <= 90."""
    return jp.arcsin(jp.clip(-zy, -1.0, 1.0)), jp.arctan2(zx, zz)


def _turn_tilt(roll: Array, pitch: Array, yaw: Array) -> tuple[Array, Array]:
    """Roll and pitch of the same thrust axis in axes turned by yaw about z (frame -> world)."""
    zx, zy, zz = _tilt_axis(roll, pitch)
    cy, sy = jp.cos(yaw), jp.sin(yaw)
    return _axis_tilt(cy * zx - sy * zy, sy * zx + cy * zy, zz)


def last_action_input(a: Array, cmd: Array) -> Array:
    """Last-action input (..., 3) from network outputs a (..., 3) and their env command (..., 4).

    [a_c, world roll / TILT_SCALE, world pitch / TILT_SCALE]: stored in world axes so that a change
    of the target-gate frame (a gate pass) cannot make it stale. build_obs turns it into the frame.
    """
    return jp.stack(
        [jp.clip(a[..., 0], -1.0, 1.0), cmd[..., 0] / TILT_SCALE, cmd[..., 1] / TILT_SCALE], axis=-1
    )


def wrap_angle(a: Array) -> Array:
    """Angle wrapped to [-pi, pi)."""
    return (a + jp.pi) % (2 * jp.pi) - jp.pi


def heading_yaw(obs: dict[str, Array]) -> Array:
    """Yaw (N,) of the drone's nose: its body x axis projected onto the horizontal plane."""
    rot = quat2mat(obs["quat"])
    return jp.arctan2(rot[:, 1, 0], rot[:, 0, 0])


def _yaw_rotation(yaw: Array) -> Array:
    """Rotation matrices (N, 3, 3) about z by yaw (N,)."""
    c, s, zero, one = jp.cos(yaw), jp.sin(yaw), jp.zeros_like(yaw), jp.ones_like(yaw)
    return jp.stack(
        [jp.stack([c, -s, zero], -1), jp.stack([s, c, zero], -1), jp.stack([zero, zero, one], -1)],
        -2,
    )


def _pass_center_axis(obs: dict[str, Array], seq_idx: Array) -> tuple[Array, Array]:
    """Center (N, 3) and pass direction (N, 3) of the gate of pass seq_idx (N,) as observed."""
    batch = jp.arange(seq_idx.shape[0])
    gate_id = obs["gate_sequence"][batch, seq_idx]
    direction = obs["gate_sequence_direction"][batch, seq_idx]
    axis = quat2mat(obs["gates_quat"][batch, gate_id])[..., 0] * direction[:, None]
    return obs["gates_pos"][batch, gate_id], axis


def _target_center_axis(obs: dict[str, Array]) -> tuple[Array, Array]:
    """Center (N, 3) and pass direction (N, 3) of the target gate as observed."""
    n_pass = obs["gate_sequence"].shape[-1]
    return _pass_center_axis(obs, jp.clip(obs["n_gates_passed"], 0, n_pass - 1))


def waypoint_pos(obs: dict[str, Array], waypoint: float) -> Array:
    """Point (N, 3) waypoint m behind the target gate's center along its pass direction."""
    center, axis = _target_center_axis(obs)
    return center + waypoint * axis


def frame_yaw(obs: dict[str, Array], waypoint: float = 0.0, blend: float = 0.0) -> Array:
    """Yaw (N,) of the target-gate frame. Its origin is the drone and z points up.

    waypoint = 0: x is the horizontal direction in which the target gate is passed. It only changes
    when the target gate changes or its true pose is revealed.
    waypoint > 0: x points horizontally from the drone to a point waypoint m behind the target gate
    (waypoint_pos). The target switches to the next gate when the drone passes the gate, so the
    drone never reaches the point while it is the target, except when it comes from behind the gate.
    blend > 0: after a pass the frame does not jump to the new target. It turns from the passed
    gate's pass direction to the target's while the drone gets from 0.3 m (outside the opening) to
    0.3 + blend m away from the passed gate's center. Gates are at least 1 m apart, so the turn is
    complete before the next pass.
    """
    center, axis = _target_center_axis(obs)
    d = center + waypoint * axis - obs["pos"] if waypoint > 0 else axis
    yaw = jp.arctan2(d[:, 1], d[:, 0])
    if blend > 0:
        n_pass = obs["gate_sequence"].shape[-1]
        k = obs["n_gates_passed"]
        prev_center, prev_axis = _pass_center_axis(obs, jp.clip(k - 1, 0, n_pass - 1))
        away = jp.linalg.norm(obs["pos"] - prev_center, axis=-1) - 0.3
        alpha = jp.where(k >= 1, jp.clip(away / blend, 0.0, 1.0), 1.0)
        prev_yaw = jp.arctan2(prev_axis[:, 1], prev_axis[:, 0])
        turn = (yaw - prev_yaw + jp.pi) % (2 * jp.pi) - jp.pi  # Shorter way round
        yaw = prev_yaw + alpha * turn
    return yaw


def _gate_block(
    obs: dict[str, Array], seq_idx: Array, rot_z: Array | None = None, shift: float = 0.0
) -> Array:
    """Relative inner corners (12) and unrevealed flag (1) of the gate at gate_sequence[seq_idx].

    Corners are ordered as seen in the pass direction. rot_z (N, 3, 3) turns the world axes into
    the target-gate frame; None keeps world axes. shift moves the gate that far along its pass
    direction (a virtual gate behind it).
    """
    batch = jp.arange(seq_idx.shape[0])
    gate_id = obs["gate_sequence"][batch, seq_idx]
    direction = obs["gate_sequence_direction"][batch, seq_idx]
    return _corner_block(obs, gate_id, direction, rot_z, shift)


def _corner_block(
    obs: dict[str, Array],
    gate_id: Array,
    direction: Array,
    rot_z: Array | None,
    shift: float = 0.0,
) -> Array:
    """Relative inner corners (12) and unrevealed flag (1) of gate gate_id (N,).

    direction (N,) is +1 or -1: corner order as seen from the gate's front or back side. shift moves
    the gate along its pass direction (gate x axis times direction).
    """
    batch = jp.arange(gate_id.shape[0])
    sign = direction.astype(_GATE_CORNERS.dtype)
    corners = _GATE_CORNERS * jp.stack(
        [jp.ones_like(sign), sign, jp.ones_like(sign)], -1
    )[:, None, :]
    rot = quat2mat(obs["gates_quat"][batch, gate_id])  # (N, 3, 3)
    center = obs["gates_pos"][batch, gate_id] + shift * rot[..., 0] * sign[:, None]
    corners_world = center[:, None, :] + corners @ rot.mT
    rel = corners_world - obs["pos"][:, None, :]
    if rot_z is not None:
        rel = rel @ rot_z  # Row vectors: (R^T x)^T = x^T R
    unrevealed = 1.0 - obs["gates_visited"][batch, gate_id].astype(rel.dtype)
    return jp.concatenate([rel.reshape(-1, 12), unrevealed[:, None]], -1)


def obs_dim(
    n_poles: int,
    n_gates: int = 0,
    with_last_action: bool = False,
    prev_gate: bool = False,
    body_rates: bool = False,
    n_id_gates: int = 0,
    n_pass_onehot: int = 0,
    yaw_input: bool = False,
) -> int:
    """Number of network inputs with n_poles pole entries and n_gates obstacle gates.

    All 4 poles of a track and no obstacle gates: 50.
    """
    extra = 3 * with_last_action + 14 * prev_gate + 3 * body_rates + n_pass_onehot + yaw_input
    return 38 + 13 * n_gates + 13 * n_id_gates + 3 * n_poles + extra


def object_groups(
    n_poles: int, n_gates: int = 0, prev_gate: bool = False, n_id_gates: int = 0
) -> list[tuple[int, int, int]]:
    """(start, size, count) of the per-object input blocks in build_obs: ID gates, then poles.

    A shared encoder reads every object of a group with the same weights (train_racer).
    """
    start = 38 + 14 * prev_gate + 13 * n_gates
    groups = [(start, 13, n_id_gates)] if n_id_gates else []
    return groups + [(start + 13 * n_id_gates, 3, n_poles)]


# Simple layout (run 28): inputs before the gate slots. Velocity (3), body z axis (3), body rates
# (3), yaw setpoint offset (1), waypoints 1 and 2 (7 each), active gate corners and flag (13), and
# with pole_field the pole field (2)
SIMPLE_DIRECT = 37


def simple_layout(
    n_gates: int, n_poles: int, pole_field: bool = False
) -> tuple[int, list[tuple[int, int, int, int]]]:
    """Input size and object groups (start, size, count, mask start) of build_obs(simple_obs=True).

    [direct inputs (SIMPLE_DIRECT, + 2 with pole_field) | n_gates gate slots by ID x 13 | n_gates
    slot flags (1 obstacle, 0 the target gate) | n_poles poles x 3]. The gate codes are multiplied
    by the slot flags, so the target gate drops out of the obstacle sum; the poles have no mask
    (-1). The slot flags are not normalized (train_racer keeps their statistics at mean 0, std 1).
    """
    gates = SIMPLE_DIRECT + 2 * pole_field
    flags = gates + 13 * n_gates
    poles = flags + n_gates
    return poles + 3 * n_poles, [(gates, 13, n_gates, flags), (poles, 3, n_poles, -1)]


def actor_forward(params: dict, h: np.ndarray) -> np.ndarray:
    """Numpy forward pass of an actor.npz export on normalized inputs h (N, obs_dim).

    With shared object encoders (group_start/size/count in the export), every object of a group is
    encoded by the group's layers enc<g>_W<j>; the codes replace the object inputs, in order, after
    the other inputs (rest_idx). A group with a mask (group_mask >= 0) multiplies each object's code
    by its mask input; with group_pool the codes of a group are summed instead of kept in slot
    order. Every layer, including the output, ends in tanh.
    """
    h = np.atleast_2d(h)
    if "group_start" in params:
        parts = [h[:, params["rest_idx"]]]
        n_groups = len(params["group_start"])
        masks = params["group_mask"] if "group_mask" in params else np.full(n_groups, -1)
        pool = bool(params["group_pool"]) if "group_pool" in params else False
        groups = zip(params["group_start"], params["group_size"], params["group_count"])
        for g, (start, size, count) in enumerate(groups):
            o = h[:, start : start + size * count].reshape(h.shape[0], count, size)
            j = 0
            while f"enc{g}_W{j}" in params:
                o = np.tanh(o @ params[f"enc{g}_W{j}"].T + params[f"enc{g}_b{j}"])
                j += 1
            if masks[g] >= 0:
                o = o * h[:, masks[g] : masks[g] + count, None]
            parts.append(o.sum(1) if pool else o.reshape(h.shape[0], -1))
        h = np.concatenate(parts, -1)
    i = 0
    while f"W{i}" in params:
        h = np.tanh(h @ params[f"W{i}"].T + params[f"b{i}"])
        i += 1
    return h


def build_obs(
    obs: dict[str, Array],
    nearest_poles: int = 0,
    gate_frame: bool = False,
    nearest_gates: int = 0,
    frame_waypoint: float = 0.0,
    last_act: Array | None = None,
    exit_gate: float = 0.0,
    all_gates: bool = False,
    prev_gate: bool = False,
    body_rates: bool = False,
    frame_blend: float = 0.0,
    next_rel_target: bool = False,
    id_gates: bool = False,
    pass_onehot: bool = False,
    heading_frame: bool = False,
    yaw_sp: Array | None = None,
    skip_target_slot: bool = False,
    simple_obs: bool = False,
    pole_field: float = 0.0,
) -> Array:
    """Network input (N, obs_dim) from a batch of race env observations. Layout in notes.md.

    [v (3), R (9), target gate corners (12) + flag (1), next gate corners (12) + flag (1),
     previous gate corners (12) + flag (1) + present (1) if prev_gate,
     nearest_gates x (other gate corners (12) + flag (1)), every gate by ID (corners + flag) if
     id_gates, poles x (dx, dy, flag), pass one-hot (n_pass + 1) if pass_onehot, body rates (3) if
     body_rates, yaw setpoint - heading (1) if yaw_sp is given, last action (3) if last_act is
     given]. All positions
    are relative to the drone. Poles are all poles in ID order (nearest_poles = 0, runs up to 18) or
    the nearest_poles closest ones by xy distance, nearest first. Sorted poles keep no fixed slot
    per pole, so random layouts don't tie a slot to a part of the track.

    Other gates are obstacles: the nearest_gates gates closest to the drone (distance to the gate
    center) that are neither the target nor the next gate, nearest first, corners as seen from the
    gate's front. With 4 gates there are always at least 2 of them. all_gates instead lists every
    gate of the track (target and next included), nearest first, so no slot is ever a duplicate.

    Axes are the world axes, or with gate_frame the target-gate frame (frame_yaw): every vector and
    R are turned by -yaw about z, so the same maneuver looks the same whatever direction the gate
    faces. The actions are then in that frame too (ActionMap with the same yaw). frame_waypoint > 0
    aims the frame's x from the drone at a point that far behind the target gate (frame_yaw).

    last_act (N, 3) is the previous command from last_action_input() (world axes); it enters as
    [a_c, roll, pitch] in the network's units, with the tilt turned into the current frame.

    prev_gate adds the gate passed last (corners in its pass direction), so the drone still sees it
    while it leaves it. Before the first gate there is none: zeros with present = 0. body_rates adds
    the body-frame angular velocity, which needs no turning into the gate frame.

    id_gates lists every gate in a fixed slot by ID (corners as seen from the gate's front), so a
    slot never changes its object; pass_onehot says which pass is flown, which gives the slots their
    meaning (the gate order is fixed). next_rel_target gives the next gate's corners relative to the
    target gate's corners instead of to the drone: constant along a leg, it describes the track.
    frame_blend: see frame_yaw.
    skip_target_slot switches off the target gate's ID slot: its corners read OFF_SLOT_DIST on every
    axis and its flag -1, so the target is only the target block and never also an obstacle slot.

    heading_frame: the drone's own heading frame instead (x along the nose, z up, heading_yaw): it
    turns with the drone, so it never jumps. yaw_sp (N,) is the yaw setpoint of an attitude command
    with a yaw-rate output (ActionMap.attitude_yaw_rate); it enters as its offset from the heading.

    On the last pass there is no next gate. By default the next-gate block repeats the target gate;
    with exit_gate > 0 it shows a virtual gate that far behind the target gate along its pass
    direction (same orientation and unrevealed flag): fly straight on after the last gate.

    simple_obs: run 28's layout (simple_obs_input); the other layout options are ignored except
    exit_gate and pole_field, and yaw_sp is required.
    """
    if simple_obs:
        return simple_obs_input(obs, yaw_sp, exit_gate, pole_field)
    n_pass = obs["gate_sequence"].shape[-1]
    target = jp.clip(obs["n_gates_passed"], 0, n_pass - 1)  # After finishing, keep the last gate
    nxt = jp.clip(target + 1, 0, n_pass - 1)  # On the last pass, repeat the target gate
    if heading_frame:
        yaw = heading_yaw(obs)
    elif gate_frame:
        yaw = frame_yaw(obs, frame_waypoint, frame_blend)
    else:
        yaw = None
    rot_z = _yaw_rotation(yaw) if yaw is not None else None
    vel, rot = obs["vel"], quat2mat(obs["quat"])
    poles_rel = obs["obstacles_pos"][..., :2] - obs["pos"][:, None, :2]
    if rot_z is not None:
        vel = jp.einsum("nji,nj->ni", rot_z, vel)
        rot = rot_z.mT @ rot
        poles_rel = poles_rel @ rot_z[:, :2, :2]
    poles_flag = 1.0 - obs["obstacles_visited"].astype(poles_rel.dtype)
    poles = jp.concatenate([poles_rel, poles_flag[..., None]], -1)  # (N, P, 3)
    if nearest_poles:
        order = jp.argsort(jp.linalg.norm(poles_rel, axis=-1), axis=-1)[:, :nearest_poles]
        poles = jp.take_along_axis(poles, order[..., None], axis=1)
    poles = poles.reshape(poles.shape[0], -1)
    next_block = _gate_block(obs, nxt, rot_z)
    if exit_gate > 0:
        last_pass = (target == n_pass - 1)[:, None]
        next_block = jp.where(last_pass, _gate_block(obs, target, rot_z, exit_gate), next_block)
    target_block = _gate_block(obs, target, rot_z)
    if next_rel_target:  # Corners relative to the target's corresponding corners
        next_block = next_block.at[:, :12].add(-target_block[:, :12])
    gates = [target_block, next_block]
    if prev_gate:
        has_prev = (target >= 1)[:, None]
        prev_block = _gate_block(obs, jp.maximum(target - 1, 0), rot_z)
        prev_block = jp.where(has_prev, prev_block, 0.0)
        gates.append(jp.concatenate([prev_block, has_prev.astype(prev_block.dtype)], -1))
    if all_gates or nearest_gates:
        batch = jp.arange(target.shape[0])
        ids = jp.arange(obs["gates_pos"].shape[1])
        dist = jp.linalg.norm(obs["gates_pos"] - obs["pos"][:, None, :], axis=-1)  # (N, G)
        if not all_gates:  # Only gates that are neither the target nor the next gate
            in_use = jp.stack(
                [obs["gate_sequence"][batch, target], obs["gate_sequence"][batch, nxt]], -1
            )
            dist = jp.where((ids[None, :, None] == in_use[:, None, :]).any(-1), jp.inf, dist)
        n_obstacles = ids.shape[0] if all_gates else nearest_gates
        order = jp.argsort(dist, axis=-1)[:, :n_obstacles]
        front = jp.ones_like(target)
        gates += [_corner_block(obs, order[:, k], front, rot_z) for k in range(n_obstacles)]
    if id_gates:
        front = jp.ones_like(target)
        target_id = obs["gate_sequence"][jp.arange(target.shape[0]), target]
        off = jp.concatenate([jp.full(12, OFF_SLOT_DIST), jp.array([-1.0])])
        for g in range(obs["gates_pos"].shape[1]):
            block = _corner_block(obs, jp.full_like(target, g), front, rot_z)
            if skip_target_slot:
                block = jp.where((target_id == g)[:, None], off.astype(block.dtype), block)
            gates.append(block)
    parts = [vel, rot.reshape(-1, 9), *gates, poles]
    if pass_onehot:
        parts.append(jax.nn.one_hot(jp.clip(obs["n_gates_passed"], 0, n_pass), n_pass + 1))
    if body_rates:
        parts.append(obs["ang_vel"])
    if yaw_sp is not None:
        parts.append(wrap_angle(yaw_sp - heading_yaw(obs))[:, None])
    if last_act is not None:
        roll, pitch = TILT_SCALE * last_act[:, 1], TILT_SCALE * last_act[:, 2]
        if rot_z is not None:
            roll, pitch = _turn_tilt(roll, pitch, -yaw)  # World -> frame
        parts.append(jp.stack([last_act[:, 0], roll / TILT_SCALE, pitch / TILT_SCALE], -1))
    return jp.concatenate(parts, -1)


def _waypoint_block(
    obs: dict[str, Array], seq_idx: Array, rot_z: Array, shift: float = 0.0
) -> Array:
    """Waypoint (7) of the gate of pass seq_idx (N,), in the axes of rot_z (N, 3, 3).

    Center relative to the drone (3), pass direction (3) and unrevealed flag (1). shift moves the
    waypoint that far along the pass direction (a virtual gate behind it).
    """
    batch = jp.arange(seq_idx.shape[0])
    gate_id = obs["gate_sequence"][batch, seq_idx]
    center, axis = _pass_center_axis(obs, seq_idx)
    rel = jp.einsum("nji,nj->ni", rot_z, center + shift * axis - obs["pos"])
    axis = jp.einsum("nji,nj->ni", rot_z, axis)
    unrevealed = 1.0 - obs["gates_visited"][batch, gate_id].astype(rel.dtype)
    return jp.concatenate([rel, axis, unrevealed[:, None]], -1)


def pole_line_block(obs: dict[str, Array], center: Array, axis: Array) -> Array:
    """Poles (N, P, 3) relative to the horizontal line from the drone to the target gate's center.

    Per pole: s, the distance along the line (negative behind the drone), l, the distance across it
    (positive to the left), and the unrevealed flag. center and axis (N, 3) are the target gate's
    center and pass direction; within 1 mm of the center the line takes the pass direction.
    """
    d = center[:, :2] - obs["pos"][:, :2]
    dist = jp.linalg.norm(d, axis=-1, keepdims=True)
    ax = axis[:, :2] / jp.maximum(jp.linalg.norm(axis[:, :2], axis=-1, keepdims=True), 1e-6)
    u = jp.where(dist > 1e-3, d / jp.maximum(dist, 1e-6), ax)  # (N, 2)
    rel = obs["obstacles_pos"][..., :2] - obs["pos"][:, None, :2]  # (N, P, 2)
    s = jp.sum(rel * u[:, None, :], -1)
    lat = u[:, None, 0] * rel[..., 1] - u[:, None, 1] * rel[..., 0]
    unrevealed = 1.0 - obs["obstacles_visited"].astype(rel.dtype)
    return jp.stack([s, lat, unrevealed], -1)


def pole_field_input(obs: dict[str, Array], rot_z: Array, length: float) -> Array:
    """Pole field (N, 2) in the axes of rot_z.

    The sum over the poles of the horizontal unit vector from the pole to the drone, weighted by
    exp(-(d / length)^2) with d the horizontal distance.
    """
    rel = obs["pos"][:, None, :2] - obs["obstacles_pos"][..., :2]  # (N, P, 2), pole -> drone
    d = jp.linalg.norm(rel, axis=-1, keepdims=True)
    push = jp.sum(rel / jp.maximum(d, 1e-6) * jp.exp(-((d / length) ** 2)), axis=1)  # (N, 2)
    return jp.einsum("nji,nj->ni", rot_z[:, :2, :2], push)


def simple_obs_input(
    obs: dict[str, Array], yaw_sp: Array, exit_gate: float = 0.0, pole_field: float = 0.0
) -> Array:
    """Run 28's network input (N, simple_layout size) from a batch of race env observations.

    Everything but the poles is in the drone's heading frame (x along the nose, z up), relative to
    the drone. Direct inputs: velocity (3); the body z axis (3), which fixes the attitude once the
    heading is taken out; body rates (3); the yaw setpoint's offset from the heading (1); waypoint
    1, the target gate, and waypoint 2, the next gate or on the last pass a virtual gate exit_gate m
    behind the target (7 each, _waypoint_block); the target gate's inner corners and unrevealed
    flag (13); with pole_field > 0 the pole field with that length in m (2, pole_field_input).
    Then every gate by ID (corners as seen from its front, flag: 13 each), the slot flags (1
    obstacle, 0 the target gate) and the poles as (s, l, unrevealed) (pole_line_block).
    """
    n_pass = obs["gate_sequence"].shape[-1]
    target = jp.clip(obs["n_gates_passed"], 0, n_pass - 1)  # After finishing, keep the last gate
    nxt = jp.clip(target + 1, 0, n_pass - 1)
    yaw = heading_yaw(obs)
    rot_z = _yaw_rotation(yaw)
    vel = jp.einsum("nji,nj->ni", rot_z, obs["vel"])
    body_z = (rot_z.mT @ quat2mat(obs["quat"]))[..., 2]  # Third column: body z in the frame
    wp1 = _waypoint_block(obs, target, rot_z)
    last_pass = (target == n_pass - 1)[:, None]
    wp2 = jp.where(
        last_pass, _waypoint_block(obs, target, rot_z, exit_gate), _waypoint_block(obs, nxt, rot_z)
    )
    batch = jp.arange(target.shape[0])
    target_id = obs["gate_sequence"][batch, target]
    n_gates = obs["gates_pos"].shape[1]
    front = jp.ones_like(target)
    slots = [_corner_block(obs, jp.full_like(target, g), front, rot_z) for g in range(n_gates)]
    slot_on = (jp.arange(n_gates)[None, :] != target_id[:, None]).astype(vel.dtype)
    center, axis = _pass_center_axis(obs, target)
    poles = pole_line_block(obs, center, axis).reshape(target.shape[0], -1)
    field = [pole_field_input(obs, rot_z, pole_field)] if pole_field > 0 else []
    return jp.concatenate(
        [
            vel,
            body_z,
            obs["ang_vel"],
            wrap_angle(yaw_sp - yaw)[:, None],
            wp1,
            wp2,
            _gate_block(obs, target, rot_z),
            *field,
            *slots,
            slot_on,
            poles,
        ],
        -1,
    )


class ActionMap:
    """Map network outputs to the environment's attitude command."""

    def __init__(
        self, drone: str, dynamics: str, c_offset: float = C_OFFSET, c_scale: float = C_SCALE
    ):
        """Load the nominal mass and thrust limits of the drone model."""
        params = load_dynamics_params(dynamics, drone)
        self.mass = float(params["mass"])
        self.thrust_min = float(params["thrust_min"]) * 4
        self.thrust_max = float(params["thrust_max"]) * 4
        self.c_offset, self.c_scale = c_offset, c_scale

    def __call__(self, a: Array, yaw: Array | None = None) -> Array:
        """Convert network outputs (..., 3) into env actions (..., 4) [roll, pitch, yaw, thrust].

        With yaw (the target-gate frame, frame_yaw), roll and pitch are tilts in that frame. They are
        turned into the world roll and pitch (yaw command 0) that give the same thrust direction.
        Tilts are clipped to +-90 deg first, which the env does anyway (its action limits).
        """
        c = self.c_offset + self.c_scale * a[..., 0]
        thrust = jp.clip(c * self.mass, self.thrust_min, self.thrust_max)
        roll = TILT_SCALE * jp.clip(a[..., 1], -1.0, 1.0)
        pitch = TILT_SCALE * jp.clip(a[..., 2], -1.0, 1.0)
        if yaw is not None:
            roll, pitch = _turn_tilt(roll, pitch, yaw)  # Frame -> world
        return jp.stack([roll, pitch, jp.zeros_like(roll), thrust], axis=-1)

    def thrust(self, a_c: Array) -> Array:
        """Collective thrust (N) from the network's thrust output."""
        c = self.c_offset + self.c_scale * a_c
        return jp.clip(c * self.mass, self.thrust_min, self.thrust_max)

    def attitude_yaw_rate(
        self, a: Array, yaw_sp: Array, heading: Array, dt: float, world_tilt: bool = False
    ) -> tuple[Array, Array]:
        """Outputs (N, 4) [c, roll, pitch, yaw rate] -> attitude command and the new yaw setpoint.

        The yaw setpoint (N,) moves at up to YAW_RATE_MAX and stays within YAW_LEAD_MAX of the
        measured heading. The env builds the attitude as R = Rz(yaw) Ry(pitch) Rx(roll), so roll and
        pitch are tilts relative to the commanded heading, i.e. in the drone's heading frame. The
        command is [roll, pitch, yaw, thrust], the format of the real drone's attitude interface.
        world_tilt: the outputs are tilts in world axes instead (inputs in world axes); they are
        turned into the commanded heading, so the same output tilts the same way whatever the yaw.
        """
        roll = TILT_SCALE * jp.clip(a[..., 1], -1.0, 1.0)
        pitch = TILT_SCALE * jp.clip(a[..., 2], -1.0, 1.0)
        yaw_sp = yaw_sp + YAW_RATE_MAX * jp.clip(a[..., 3], -1.0, 1.0) * dt
        lead = jp.clip(wrap_angle(yaw_sp - heading), -YAW_LEAD_MAX, YAW_LEAD_MAX)
        yaw_sp = wrap_angle(heading + lead)
        if world_tilt:
            roll, pitch = _turn_tilt(roll, pitch, -yaw_sp)  # World -> commanded heading
        return jp.stack([roll, pitch, yaw_sp, self.thrust(a[..., 0])], axis=-1), yaw_sp

    def body_rates(self, a: Array) -> Array:
        """Outputs (N, 4) [c, wx, wy, wz] -> body-rate command [wx, wy, wz, thrust] (body frame)."""
        w = jp.stack(
            [
                BODY_RATE_MAX * jp.clip(a[..., 1], -1.0, 1.0),
                BODY_RATE_MAX * jp.clip(a[..., 2], -1.0, 1.0),
                YAW_RATE_MAX * jp.clip(a[..., 3], -1.0, 1.0),
            ],
            axis=-1,
        )
        return jp.concatenate([w, self.thrust(a[..., 0])[..., None]], axis=-1)
