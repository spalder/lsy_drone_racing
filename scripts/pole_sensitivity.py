"""Does a racer policy react to poles? Tilt response to a pole on its flight line.

Flies the actor (mean action) on level-3 courses from the ground start and samples airborne states.
In every sampled state one pole (the one farthest from the drone) is put on the horizontal line
from the drone to the target gate's center, D m ahead, with its true position revealed, and the
policy's tilt command (roll, pitch) is compared with the same state where that pole stands 2 m to
the side of the line instead. As a reference, the target gate is moved 0.3 m sideways (revealed).
Runs 20-26 changed their tilt by only ~2-3 deg for a pole on the line, against ~20 deg for the gate
shift: they did not see the poles. A policy that avoids poles reacts strongly at 1-2 m.
    .pixi/envs/tests/bin/python scripts/pole_sensitivity.py --run runs/racer/<run dir>
    ... --actor actor_it200.npz --out runs/racer/pole_sensitivity.txt --label 28a_it200
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import sys
from pathlib import Path

import fire
import jax.numpy as jp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from eval_racer import ROOT, Actor, _race_obs  # noqa: E402

from lsy_drone_racing.control.racer_core import TILT_SCALE  # noqa: E402
from lsy_drone_racing.control.racer_env import RacerEnv  # noqa: E402
from lsy_drone_racing.utils import load_config  # noqa: E402


def _inputs(env: RacerEnv, obs: dict, yaw_sp: np.ndarray | None) -> np.ndarray:
    """Network inputs for (possibly edited) race observations, as RacerEnv._observe builds them."""
    kwargs = {} if yaw_sp is None else {"yaw_sp": jp.asarray(yaw_sp)}
    return np.asarray(env._build_obs({k: jp.asarray(v) for k, v in obs.items()}, **kwargs))


def _tilt(actor: Actor, x: np.ndarray) -> np.ndarray:
    """Tilt commands (N, 2) in degrees: roll and pitch outputs times the tilt scale."""
    return np.degrees(float(TILT_SCALE) * np.clip(actor(x)[:, 1:3], -1.0, 1.0))


def sensitivity(
    run: str,
    actor: str = "actor.npz",
    config: str = "level3.toml",
    n: int = 256,
    seed: int = 0,
    dists: tuple[float, ...] = (1.0, 2.0, 3.0),
    out: str = "",
    label: str = "",
):
    """Print the tilt response to a pole on the flight line and to a target-gate shift.

    Args:
        run: Run directory.
        actor: Actor export in the run directory (actor.npz or a snapshot actor_it<n>.npz).
        config: Env config in config/.
        n: Number of courses; states are sampled every 0.5 s while airborne.
        seed: Seed of the courses.
        dists: Distances (m) of the pole on the line ahead of the drone.
        out: Also append a one-line summary to this file (e.g. runs/racer/pole_sensitivity.txt).
        label: Name of the line in out (default: the run directory's name and the actor file).
    """
    act = Actor(ROOT / run / actor)
    cfg = load_config(ROOT / "config" / config)
    freq = act.freq or cfg.env.freq
    env = RacerEnv(
        num_envs=n, freq=freq, sim_config=cfg.sim, track=cfg.env.track,
        sensor_range=cfg.env.sensor_range, disturbances=cfg.env.get("disturbances"),
        randomizations=cfg.env.get("randomizations"), seed=seed, air_start_frac=0.0,
        c_offset=act.c_offset, c_scale=act.c_scale, **act.env_options,
    )
    env.reset(seed=seed)
    yaw_rate = env._mode == "yaw_rate"
    x = np.asarray(env._observe({k: v[:, 0] for k, v in _race_obs(env).items()}))
    samples = []  # (race observations, yaw setpoints) of the airborne live worlds
    live = np.ones(n, dtype=bool)
    for t in range(int(15 * freq)):
        x, _, term, trunc, info = env.step(jp.asarray(act(x), dtype=jp.float32))
        x = np.asarray(x)
        live &= ~(np.asarray(term) | np.asarray(trunc) | np.asarray(info["illegal"]))
        if (t + 1) % (freq // 2) == 0:
            obs = {k: np.asarray(v[:, 0]) for k, v in _race_obs(env).items()}
            keep = live & (obs["pos"][:, 2] > 0.3)
            if keep.any():
                ysp = np.asarray(env._yaw_sp)[keep] if yaw_rate else None
                samples.append(({k: v[keep] for k, v in obs.items()}, ysp))
        if not live.any():
            break
    env.close()
    # One batch of all samples; a new env with that many worlds builds the inputs
    obs = {k: np.concatenate([s[0][k] for s in samples]) for k in samples[0][0]}
    ysp = np.concatenate([s[1] for s in samples]) if yaw_rate else None
    m = obs["pos"].shape[0]
    env = RacerEnv(
        num_envs=m, freq=freq, sim_config=cfg.sim, track=cfg.env.track,
        sensor_range=cfg.env.sensor_range, disturbances=cfg.env.get("disturbances"),
        randomizations=cfg.env.get("randomizations"), seed=seed, air_start_frac=0.0,
        c_offset=act.c_offset, c_scale=act.c_scale, **act.env_options,
    )

    n_pass = obs["gate_sequence"].shape[-1]
    target = np.clip(obs["n_gates_passed"], 0, n_pass - 1)
    target_id = obs["gate_sequence"][np.arange(m), target]
    center = obs["gates_pos"][np.arange(m), target_id]
    u = center[:, :2] - obs["pos"][:, :2]
    u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-6)
    side = np.stack([-u[:, 1], u[:, 0]], -1)  # Left of the line
    dist = np.linalg.norm(obs["obstacles_pos"][..., :2] - obs["pos"][:, None, :2], axis=-1)
    far = np.argmax(dist, 1)  # The pole that matters least where it is

    def with_pole(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        o = {k: v.copy() for k, v in obs.items()}
        o["obstacles_pos"][np.arange(m), far, :2] = xy
        o["obstacles_visited"][np.arange(m), far] = True
        x = _inputs(env, o, ysp)
        return _tilt(act, x), x

    lines = []
    summary = []
    for d in dists:
        ahead = obs["pos"][:, :2] + d * u
        (t_on, x_on), (t_off, x_off) = with_pole(ahead), with_pole(ahead + 2.0 * side)
        moved = (np.abs(x_on - x_off) > 1e-6).any(-1).mean()  # Sanity: the input did change
        change = np.linalg.norm(t_on - t_off, axis=-1)
        q50, q90 = np.quantile(change, [0.5, 0.9])
        lines.append(f"  pole on the line {d:.1f} m ahead vs 2 m aside: tilt change median "
                     f"{q50:4.1f} deg, 90% {q90:4.1f} deg (input changed in {moved:.0%})")
        summary.append(f"pole {d:.0f} m {q50:.1f}/{q90:.1f}")
    o = {k: v.copy() for k, v in obs.items()}  # Reference: target gate 0.3 m sideways
    o["gates_pos"][np.arange(m), target_id, :2] += 0.3 * side
    o["gates_visited"][np.arange(m), target_id] = True
    base = {k: v.copy() for k, v in obs.items()}
    base["gates_visited"][np.arange(m), target_id] = True
    gate = _tilt(act, _inputs(env, o, ysp)) - _tilt(act, _inputs(env, base, ysp))
    g50, g90 = np.quantile(np.linalg.norm(gate, axis=-1), [0.5, 0.9])
    lines.append(f"  target gate 0.3 m sideways (reference):     tilt change median "
                 f"{g50:4.1f} deg, 90% {g90:4.1f} deg")
    summary.append(f"gate 0.3 m {g50:.1f}/{g90:.1f}")
    env.close()
    print(f"{run}/{actor}: {m} airborne states from {n} courses ({config})")
    print("\n".join(lines))
    if out:
        name = label or f"{Path(run).name}/{actor}"
        with open(ROOT / out, "a") as f:
            f.write(f"{name}: median/90% deg | " + " | ".join(summary) + f" | {m} states\n")


if __name__ == "__main__":
    fire.Fire(sensitivity)
