"""What does a racer crash into? Flies the level-3 eval courses (ground start, mean actions, as
eval_racer.py) and, for every crash, finds the nearest collision geometry at the crash position.

The env moves crashed drones below the floor in the same step, so the crash position is estimated
from the state one step earlier (position + velocity * dt). Gate parts are the collision boxes of
envs/assets/gate.xml (frame top/bottom/left/right and stand), poles the capsules of obstacle.xml.

    .pixi/envs/tests/bin/python scripts/crash_check.py --run runs/racer/<run> [--n 512] [--seed 0]
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import fire
import jax.numpy as jp
import numpy as np

from lsy_drone_racing.control.racer_core import quat2mat
from lsy_drone_racing.control.racer_env import RacerEnv
from lsy_drone_racing.envs.race_core import obs as race_obs
from lsy_drone_racing.utils import load_config

try:
    from eval_racer import Actor
except ImportError:  # Run from the repository root
    from scripts.eval_racer import Actor

ROOT = Path(__file__).parents[1]
# Gate collision boxes in the gate frame: name -> (center, half size)
GATE_BOXES = {
    "top": ((0, 0, 0.28), (0.01, 0.36, 0.08)),
    "bottom": ((0, 0, -0.28), (0.01, 0.36, 0.08)),
    "left": ((0, -0.28, 0), (0.01, 0.08, 0.36)),
    "right": ((0, 0.28, 0), (0.01, 0.08, 0.36)),
    "stand": ((0, 0, -0.86), (0.05, 0.05, 0.5)),
}
POLE_R, POLE_Z = 0.015, (-0.05, 1.55)  # Capsule radius and height range


def _box_dist(p_local: np.ndarray, center: tuple, half: tuple) -> float:
    q = np.abs(p_local - np.asarray(center)) - np.asarray(half)
    return float(np.linalg.norm(np.maximum(q, 0.0)))


def _classify(p, gates_pos, gates_quat, poles, roles, low, high) -> tuple[str, str, float]:
    """(object, part, distance) of the nearest collision geometry, or the arena limit left."""
    if p[2] < low[2]:
        return "floor", "", 0.0
    if p[2] > high[2]:
        return "ceiling", "", 0.0
    if np.any(p[:2] < low[:2]) or np.any(p[:2] > high[:2]):
        return "arena edge", "", 0.0
    best = ("?", "", np.inf)
    for g in range(len(gates_pos)):
        local = np.asarray(quat2mat(jp.asarray(gates_quat[g]))).T @ (p - gates_pos[g])
        for part, (c, h) in GATE_BOXES.items():
            d = _box_dist(local, c, h)
            if d < best[2]:
                best = (roles.get(g, "other gate"), part, d)
    for q in poles:
        d = float(np.linalg.norm(p - np.array([q[0], q[1], np.clip(p[2], *POLE_Z)]))) - POLE_R
        if d < best[2]:
            best = ("pole", "", d)
    return best


def check(run: str, n: int = 512, seed: int = 0, config: str = "level3.toml"):
    """Fly n courses and print what the crashes hit, overall and per target pass."""
    actor = Actor(ROOT / run / "actor.npz")
    cfg = load_config(ROOT / "config" / config)
    options = {k: getattr(actor, k) for k in ("nearest_poles", "gate_frame", "nearest_gates",
               "last_action", "exit_gate", "all_gates", "prev_gate", "body_rates", "frame_blend",
               "next_rel_target", "id_gates", "pass_onehot")
               if hasattr(actor, k)}
    env = RacerEnv(num_envs=n, freq=cfg.env.freq, sim_config=cfg.sim, track=cfg.env.track,
                   sensor_range=cfg.env.sensor_range, disturbances=cfg.env.get("disturbances"),
                   randomizations=cfg.env.get("randomizations"), seed=seed, air_start_frac=0.0,
                   c_offset=actor.c_offset, c_scale=actor.c_scale, **options)
    env.reset(seed=seed)
    obs = np.asarray(env._observe({k: v[:, 0] for k, v in race_obs(env.data).items()}))
    dt = 1.0 / cfg.env.freq
    seq = np.asarray(env.data.gate_sequence)
    n_pass = len(seq)
    low = np.asarray(env.data.pos_limit_low).reshape(-1)[:3]
    high = np.asarray(env.data.pos_limit_high).reshape(-1)[:3]
    done = np.zeros(n, bool)
    crashes = []  # (pass, object, part, distance, vertical speed)
    n_fin = 0
    # Illegal gate crossings (racer_env.illegal_crossing): backwards, or a gate that isn't the target
    backward = np.zeros(n, dtype=int)
    finished = np.zeros(n, dtype=bool)
    for _ in range(int(30 * cfg.env.freq)):
        d = env.data
        prev_pos = np.asarray(d.sim_data.states.pos[:, 0])
        prev_vel = np.asarray(d.sim_data.states.vel[:, 0])
        prev_k = np.asarray(d.n_gates_passed[:, 0])
        gates_pos, gates_quat = np.asarray(d.gates_pos), np.asarray(d.gates_quat)
        poles = np.asarray(d.obstacles_pos)
        obs, _, term, trunc, info = env.step(jp.asarray(actor(obs), dtype=jp.float32))
        obs = np.asarray(obs)
        live = ~done
        backward += (np.asarray(info["illegal"]) & live).astype(int)
        fin = np.asarray(info["finished"]) & live
        n_fin += int(fin.sum())
        finished |= fin
        crash = np.asarray(info["crashed"]) & live
        for i in np.flatnonzero(crash):
            k = min(int(prev_k[i]), n_pass - 1)
            roles = {seq[min(k + 1, n_pass - 1)]: "next gate", seq[k]: "target gate"}
            if k > 0:
                roles.setdefault(seq[k - 1], "gate just passed")
            p = prev_pos[i] + prev_vel[i] * dt
            obj, part, dist = _classify(p, gates_pos[i], gates_quat[i], poles[i], roles, low, high)
            crashes.append((k, obj, part, dist, prev_vel[i, 2]))
        done |= fin | crash | ((np.asarray(term) | np.asarray(trunc)) & live)
        if done.all():
            break
    env.close()

    print(f"{run}: {n} courses, finished {n_fin / n:.1%}, crashed {len(crashes) / n:.1%}")
    print(f"  illegal gate crossings: in {(backward > 0).mean():.1%} of courses ({backward.sum()} in "
          f"total); finished courses with one: {(finished & (backward > 0)).sum()} of {finished.sum()}")
    dists = np.array([c[3] for c in crashes])
    print(f"  distance to the nearest geometry at the crash: median {np.median(dists):.3f} m, "
          f"90% {np.quantile(dists, 0.9):.3f} m (the drone reaches ~0.05-0.07 m)")
    total = Counter((c[1], c[2]) for c in crashes)
    print("  all crashes:")
    for (obj, part), m in total.most_common():
        by_pass = Counter(c[0] for c in crashes if (c[1], c[2]) == (obj, part))
        passes = "  ".join(f"p{k}:{by_pass[k]}" for k in range(n_pass) if by_pass[k])
        print(f"    {(obj + ' ' + part).strip():<24s} {m:4d} {m / len(crashes):6.1%}   {passes}")
    for k in range(n_pass):
        sub = [c for c in crashes if c[0] == k]
        if not sub:
            continue
        top = Counter((c[1], c[2]) for c in sub).most_common(4)
        vz = np.median([c[4] for c in sub])
        print(f"  pass {k} ({len(sub)} crashes, median vertical speed {vz:+.2f} m/s): "
              + ", ".join(f"{(o + ' ' + pt).strip()} {m}" for (o, pt), m in top))


if __name__ == "__main__":
    fire.Fire(check)
