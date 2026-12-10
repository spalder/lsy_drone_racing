"""Find and replay single level-3 courses by seed: which seeds make a racer crash, and what happens.

A course is one world reset with a seed (layout, jitter, drone start and disturbances all follow from
it), flown from the ground start with the deterministic policy (as eval_racer.py).

    # Fly runs 20 and 22 on seeds 0, 1, ... until each has 20 crashes; write the table
    .pixi/envs/tests/bin/python scripts/replay_racer.py find
    # Watch one of them at half speed
    .pixi/envs/tests/bin/python scripts/replay_racer.py show --run runs/racer/20261208-165952 --seed 7
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # Evaluation needs no GPU; don't reserve GPU memory

import time
from pathlib import Path

import fire
import jax.numpy as jp
import numpy as np

from lsy_drone_racing.control.racer_env import RacerEnv
from lsy_drone_racing.control.racer_rl import draw_input_frame
from lsy_drone_racing.envs.race_core import obs as race_obs
from lsy_drone_racing.utils import load_config

try:
    from crash_check import _classify
    from eval_racer import Actor
except ImportError:  # Run from the repository root
    from scripts.crash_check import _classify
    from scripts.eval_racer import Actor

ROOT = Path(__file__).parents[1]


def _make_env(actor: Actor, config: str, render: bool) -> tuple[RacerEnv, float]:
    cfg = load_config(ROOT / "config" / config)
    cfg.sim.render = render
    freq = actor.freq or cfg.env.freq
    env = RacerEnv(num_envs=1, freq=freq, sim_config=cfg.sim, track=cfg.env.track,
                   sensor_range=cfg.env.sensor_range, disturbances=cfg.env.get("disturbances"),
                   randomizations=cfg.env.get("randomizations"), seed=0, air_start_frac=0.0,
                   c_offset=actor.c_offset, c_scale=actor.c_scale, **actor.env_options)
    return env, 1.0 / freq


def _fly(env: RacerEnv, actor: Actor, dt: float, seed: int, render: bool = False,
         speed: float = 1.0) -> str:
    """Fly the course of this seed once; return a one-line outcome."""
    env.reset(seed=seed)
    obs = np.asarray(env._observe({k: v[:, 0] for k, v in race_obs(env.data).items()}))
    seq = np.asarray(env.data.gate_sequence)
    n_pass = len(seq)
    low = np.asarray(env.data.pos_limit_low).reshape(-1)[:3]
    high = np.asarray(env.data.pos_limit_high).reshape(-1)[:3]
    for t in range(int(30 / dt)):
        t_wall = time.perf_counter()
        d = env.data
        prev_pos = np.asarray(d.sim_data.states.pos[0, 0])
        prev_vel = np.asarray(d.sim_data.states.vel[0, 0])
        k = min(int(d.n_gates_passed[0, 0]), n_pass - 1)
        gates_pos, gates_quat = np.asarray(d.gates_pos[0]), np.asarray(d.gates_quat[0])
        poles = np.asarray(d.obstacles_pos[0])
        obs, _, term, trunc, info = env.step(jp.asarray(actor(obs), dtype=jp.float32))
        obs = np.asarray(obs)
        if render:
            yaw = 0.0 if env._yaw is None else float(env._yaw[0])
            draw_input_frame(env.sim, np.asarray(env.data.sim_data.states.pos[0, 0]), yaw)
            env.render()
            time.sleep(max(0.0, dt / speed - (time.perf_counter() - t_wall)))
        if bool(info["finished"][0]):
            return f"finished {(t + 1) * dt:5.2f} s"
        if bool(info["crashed"][0]):
            roles = {seq[min(k + 1, n_pass - 1)]: "next gate", seq[k]: "target gate"}
            if k > 0:
                roles.setdefault(seq[k - 1], "gate just passed")
            obj, part, _ = _classify(prev_pos + prev_vel * dt, gates_pos, gates_quat, poles, roles,
                                     low, high)
            return f"crashed  {(t + 1) * dt:5.2f} s, flying to gate {k + 1}, hit {obj} {part}".strip()
        if bool(info["illegal"][0]):  # A failed course, as in eval_racer.py
            return f"illegal  {(t + 1) * dt:5.2f} s, flying to gate {k + 1}, through a non-target gate"
        if bool(term[0]) or bool(trunc[0]):
            return f"timeout  {(t + 1) * dt:5.2f} s, flying to gate {k + 1}"
    return "timeout"


def find(
    runs: tuple[str, ...] = ("runs/racer/20261208-165952", "runs/racer/20261208-211652"),
    labels: tuple[str, ...] = ("20", "22"),
    crashes: int = 20,
    start: int = 0,
    max_seeds: int = 300,
    config: str = "level3.toml",
    out: str = "runs/racer/crash_seeds.txt",
):
    """Fly every run on seeds start, start+1, ... until each has crashes crashes; write a table.

    Args:
        runs: Run directories with actor.npz.
        labels: Short names for the runs in the table.
        crashes: Number of crash seeds wanted per run.
        start: First seed.
        max_seeds: Give up after this many seeds.
        config: Env config in config/.
        out: Table file (one line per seed with every run's outcome).
    """
    actors = [Actor(ROOT / r / "actor.npz") for r in runs]
    envs = [_make_env(a, config, render=False) for a in actors]
    found = {label: [] for label in labels}
    lines = [f"# Level-3 courses by seed ({config}, ground start, deterministic policy).",
             "# Runs: " + ", ".join(f"{label} = {r}" for label, r in zip(labels, runs)),
             "# Replay: .pixi/envs/tests/bin/python scripts/replay_racer.py show --run <run> --seed <seed>"]
    for seed in range(start, start + max_seeds):
        results = [_fly(env, actor, dt, seed) for actor, (env, dt) in zip(actors, envs)]
        line = f"seed {seed:4d} | " + " | ".join(f"{lb}: {res:<60s}" for lb, res in zip(labels, results))
        print(line, flush=True)
        lines.append(line)
        for lb, res in zip(labels, results):
            if res.startswith("crashed"):
                found[lb].append(seed)
        if all(len(s) >= crashes for s in found.values()):
            break
    lines.append("")
    for lb, seeds in found.items():
        lines.append(f"# crash seeds {lb}: {' '.join(map(str, seeds))}")
    both = sorted(set.intersection(*(set(s) for s in found.values())))
    lines.append(f"# crash seeds of all runs: {' '.join(map(str, both))}")
    (ROOT / out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-len(found) - 1:]))
    print(f"Written to {out}")


def show(run: str, seed: int, speed: float = 0.5, config: str = "level3.toml"):
    """Render the course of this seed with the run's policy (input frame drawn at the drone).

    Args:
        run: Run directory with actor.npz.
        seed: Course seed (see find).
        speed: Playback speed relative to real time.
        config: Env config in config/.
    """
    actor = Actor(ROOT / run / "actor.npz")
    env, dt = _make_env(actor, config, render=True)
    result = _fly(env, actor, dt, seed, render=True, speed=speed)
    print(f"{run} seed {seed}: {result}")
    t_end = time.perf_counter() + 2.0  # Keep the last frame up for a moment
    while time.perf_counter() < t_end:
        env.render()
        time.sleep(dt)
    env.close()


if __name__ == "__main__":
    fire.Fire({"find": find, "show": show})
