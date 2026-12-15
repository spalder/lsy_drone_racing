"""Watch the RL racer in the training env: same start states (mid-air along the route or ground).

Uses the newest runs/racer/*/checkpoint.pt unless --run is given. Needs torch (tests env):
    .pixi/envs/tests/bin/python scripts/watch_racer.py
    .pixi/envs/tests/bin/python scripts/watch_racer.py --stochastic True --air_start_frac 1.0
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # Evaluation needs no GPU; don't reserve GPU memory

import time
from pathlib import Path

import fire
import jax.numpy as jp
import numpy as np
import torch

from lsy_drone_racing.control.racer_env import RacerEnv
from lsy_drone_racing.control.racer_rl import draw_input_frame
from lsy_drone_racing.control.train_racer import Agent
from lsy_drone_racing.utils import load_config

ROOT = Path(__file__).parents[1]


def via_pass_dist(args: dict) -> tuple[float, ...]:
    """Via distances per pass from the training args (older checkpoints stored via_gates)."""
    if "via_pass_dist" in args:
        return tuple(args["via_pass_dist"])
    if args.get("via_gates"):
        order = [1, 2, 3, 4, 2]  # Level 2 gate order (signed, 1-based)
        return tuple(args["via_dist"] if abs(g) - 1 in args["via_gates"] else 0.0 for g in order)
    return ()


def watch(
    run: str | None = None,
    config: str = "level2_racer_train.toml",
    air_start_frac: float | None = None,
    air_start_sigma: float | None = None,
    front_start_frac: float | None = None,
    pass_start_frac: float | None = None,
    pole_start_frac: float | None = None,
    approach_start_frac: float | None = None,
    stochastic: bool = False,
    episodes: int = 20,
    speed: float = 1.0,
    seed: int = 0,
    render: bool = True,
):
    """Render episodes of the latest (or given) checkpoint with training-like start states.

    Args:
        run: Run directory containing checkpoint.pt. Defaults to the newest under runs/racer/.
        config: Training config in config/.
        air_start_frac: Fraction of mid-air starts. Defaults to the checkpoint's training setting.
        air_start_sigma: Std of the route-start noise in m. Defaults to the training setting.
        front_start_frac: Fraction of mid-air starts in front of the target gate. Defaults to the
            training setting.
        pass_start_frac: Fraction of mid-air starts just behind the gate just passed. Defaults to
            the training setting.
        pole_start_frac: Fraction of mid-air starts with a pole in the way. Defaults to the
            training setting.
        approach_start_frac: Fraction of mid-air starts on a leg before its pole, flying at the
            target. Defaults to the training setting.
        stochastic: Sample actions like during training instead of using the mean action.
        episodes: Number of episodes to show.
        speed: Playback speed relative to real time.
        seed: Seed of the start states.
        render: Open the viewer (False only prints the episode outcomes).
    """
    path = Path(run) if run else sorted((ROOT / "runs" / "racer").glob("*/checkpoint.pt"))[-1].parent
    ck = torch.load(path / "checkpoint.pt", weights_only=False, map_location="cpu")  # GPU runs too
    args = ck["args"]
    obs_dim = ck["obs_mean"].shape[0]
    critic_dim = ck["agent"]["critic.0.weight"].shape[1]  # Larger with a privileged critic
    act_dim = ck["agent"]["actor_logstd"].shape[-1]  # 4 with a yaw-rate output or body rates
    agent = Agent(
        obs_dim, act_dim, args["hidden"], tuple(ck["agent"]["actor_logstd"][0].tolist()), critic_dim,
        ck.get("actor_groups"), args.get("enc_hidden", 64), args.get("enc_out", 32),
        pool=args.get("simple_obs", False),
    )
    agent.load_state_dict(ck["agent"])
    obs_mean = ck["obs_mean"].float()
    obs_std = torch.sqrt(ck["obs_var"] + 1e-8).float()
    print(f"Checkpoint: {path} ({'stochastic' if stochastic else 'mean'} actions)")

    cfg = load_config(ROOT / "config" / config)
    cfg.sim.render = render
    env = RacerEnv(
        num_envs=1,
        freq=args.get("freq", 0) or cfg.env.freq,
        sim_config=cfg.sim,
        track=cfg.env.track,
        sensor_range=cfg.env.sensor_range,
        disturbances=cfg.env.get("disturbances"),
        randomizations=cfg.env.get("randomizations"),
        seed=seed,
        air_start_frac=args.get("air_start_frac", 0.5) if air_start_frac is None else air_start_frac,
        air_start_sigma=args.get("air_start_sigma", 0.283) if air_start_sigma is None else air_start_sigma,
        front_start_frac=(
            args.get("front_start_frac", 0.0) if front_start_frac is None else front_start_frac
        ),
        # Thrust mapping the checkpoint was trained with; older checkpoints used 10.19 / 8.6
        stall_time=args.get("stall_time", 0.0),
        height_weight=args.get("height_weight", 1.0),
        approach_dist=args.get("approach_dist", 0.0),
        via_pass_dist=via_pass_dist(args),
        via_radius=args.get("via_radius", 0.25),
        via_bonus=args.get("via_bonus", 2.0),
        wrong_way_crash=args.get("wrong_way_crash", False),
        wall_crash=args.get("wall_crash", False),
        stall_penalty=args.get("stall_penalty", 10.0),
        c_offset=args.get("c_offset", 10.19),
        c_scale=args.get("c_scale", 8.6),
        nearest_poles=args.get("nearest_poles", 0),
        gate_frame=args.get("gate_frame", False),
        nearest_gates=args.get("nearest_gates", 0),
        frame_waypoint=args.get("frame_waypoint", 0.0),
        last_action=args.get("last_action", False),
        exit_gate=args.get("exit_gate", 0.0),
        all_gates=args.get("all_gates", False),
        prev_gate=args.get("prev_gate", False),
        body_rates=args.get("body_rates", False),
        exit_dist=args.get("exit_dist", 0.0),
        air_start_speed=args.get("air_start_speed", 0.0),
        frame_blend=args.get("frame_blend", 0.0),
        next_rel_target=args.get("next_rel_target", False),
        id_gates=args.get("id_gates", False),
        pass_onehot=args.get("pass_onehot", False),
        ceiling=args.get("ceiling", 0.0),
        any_gate_crash=args.get("any_gate_crash", False),
        control=args.get("control", "attitude"),
        yaw_rate=args.get("yaw_rate", False),
        heading_frame=args.get("heading_frame", False),
        skip_target_slot=args.get("skip_target_slot", False),
        air_start_yaw=args.get("air_start_yaw", False),
        pass_start_frac=args.get("pass_start_frac", 0.0) if pass_start_frac is None else pass_start_frac,
        pole_start_frac=args.get("pole_start_frac", 0.0) if pole_start_frac is None else pole_start_frac,
        approach_start_frac=(
            args.get("approach_start_frac", 0.0) if approach_start_frac is None else approach_start_frac
        ),
        targeted_start_speed=tuple(args.get("targeted_start_speed", (1.0, 3.0))),
        simple_obs=args.get("simple_obs", False),
        pole_field=args.get("pole_field", 0.0),
    )
    dt = 1.0 / (args.get("freq", 0) or cfg.env.freq)
    n_pass = env.data.gate_sequence.shape[0]

    def describe_start() -> tuple[int, str]:
        p = np.asarray(env.data.sim_data.states.pos[0, 0])
        n0 = int(env.data.n_gates_passed[0, 0])
        kind = "mid-air" if p[2] > 0.1 else "ground "
        return n0, f"{kind} start at {np.round(p, 2)} -> target pass {n0}"

    obs, _ = env.reset(seed=seed)
    n0, start_text = describe_start()
    t_ep, ep, reported = 0, 0, False
    while ep < episodes:
        t_wall = time.perf_counter()
        x = torch.clamp((torch.tensor(np.asarray(obs)) - obs_mean) / obs_std, -5, 5)
        with torch.no_grad():
            mean = agent.actor_mean(x)  # The actor alone; the critic may need privileged inputs
            noise = torch.exp(agent.actor_logstd) * torch.randn_like(mean)
            action = mean if not stochastic else mean + noise
        obs, reward, term, trunc, info = env.step(jp.asarray(action.numpy()))
        t_ep += 1
        if not bool(info["valid"][0]):  # Auto-reset step: a new episode starts here
            n0, start_text = describe_start()
            t_ep, reported = 0, False
            continue
        # The env reports a timeout on two consecutive steps; count the episode once
        if (bool(term[0]) or bool(trunc[0])) and not reported:
            reported = True
            n = int(info["gates_passed"][0])
            if n >= n_pass:
                outcome = "FINISHED"
            elif bool(info.get("wrong_way", [False])[0]):
                outcome = "wrongway"
            elif bool(info.get("wall", [False])[0]):
                outcome = "wall    "
            elif bool(info.get("ceiling", [False])[0]):
                outcome = "too high"
            elif bool(info["crashed"][0]):
                outcome = "crashed "
            elif bool(info.get("stalled", [False])[0]):
                outcome = "stalled "
            else:
                outcome = "timeout "
            print(f"ep {ep:3d}: {start_text:52s} | {outcome} after {t_ep * dt:5.2f} s, "
                  f"gates passed {n - n0}")
            ep += 1
        if render:
            yaw = 0.0 if env._yaw is None else float(env._yaw[0])
            draw_input_frame(env.sim, np.asarray(env.data.sim_data.states.pos[0, 0]), yaw)
            env.render()
            time.sleep(max(0.0, dt / speed - (time.perf_counter() - t_wall)))
    env.close()


if __name__ == "__main__":
    fire.Fire(watch)
