"""Simulate the competition as in the IROS 2022 Safe Robot Learning competition.

Run as:

    $ python scripts/sim.py --config level0.toml

Look for instructions in `README.md` and in the official documentation.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import fire
import gymnasium
import numpy as np
from gymnasium.wrappers.jax_to_numpy import JaxToNumpy

from lsy_drone_racing.utils import load_config, load_controller

if TYPE_CHECKING:
    from lsy_drone_racing.control.controller import Controller
    from lsy_drone_racing.envs.drone_race import DroneRaceEnv


logger = logging.getLogger(__name__)


def simulate(
    config: str = "level0.toml",
    controller: str | None = None,
    n_runs: int = 1,
    render: bool | None = None,
    axis: str | None = None,
    race_tape: str | None = None,
    abort_at: float | None = None,
) -> list[float]:
    """Evaluate the drone controller over multiple episodes.

    Args:
        config: The path to the configuration file. Assumes the file is in `config/`.
        controller: The name of the controller file in `lsy_drone_racing/control/` or None. If None,
            the controller specified in the config file is used.
        n_runs: The number of episodes.
        render: Enable/disable rendering the simulation.
        axis: Select the x or y lab shuttle lane.
        race_tape: Save a single rollout for offline course preflight (NPZ).
        abort_at: Rehearse a checked maneuver recovery at this simulation time in seconds.

    Returns:
        A list of episode times.
    """
    # Load configuration and check if firmare should be used.
    config = load_config(Path(__file__).parents[1] / "config" / config)
    if render is None:
        render = config.sim.render
    else:
        config.sim.render = render
    # Load the controller module
    control_path = Path(__file__).parents[1] / "lsy_drone_racing/control"
    controller_path = control_path / (controller or config.controller.file)
    controller_cls = load_controller(controller_path)  # This returns a class, not an instance
    spec = gymnasium.spec(config.env.id)
    if hasattr(controller_cls, "prepare") and "lab" in config:
        if axis is not None:
            config.lab.axis = axis
        steps = config.lab.max_episode_steps
        spec = replace(
            spec, max_episode_steps=steps, kwargs={**spec.kwargs, "max_episode_steps": steps}
        )
    if abort_at is not None and (
        not hasattr(controller_cls, "abort") or not np.isfinite(abort_at) or abort_at < 0
    ):
        raise ValueError("An abort rehearsal requires a lab maneuver and a nonnegative time")
    if race_tape and n_runs != 1:
        raise ValueError("A race tape represents exactly one simulation run")
    # Create the racing environment
    env: DroneRaceEnv = gymnasium.make(
        spec,
        freq=config.env.freq,
        sim_config=config.sim,
        sensor_range=config.env.sensor_range,
        control_mode=config.env.control_mode,
        track=config.env.track,
        disturbances=config.env.get("disturbances"),
        randomizations=config.env.get("randomizations"),
        seed=config.env.seed,
    )
    env = JaxToNumpy(env)

    ep_times = []
    for _ in range(n_runs):  # Run n_runs episodes with the controller
        obs, info = env.reset()
        if hasattr(controller_cls, "prepare") and "lab" in config:
            world = env.unwrapped.data
            info["lab_plan"] = controller_cls.prepare(
                config,
                obs["pos"],
                world.gates_pos[0],
                world.gates_quat[0],
                world.obstacles_pos[0],
                measured=False,
            )
        tape = []
        if race_tape:
            tape.append((obs["pos"], obs["vel"], obs["n_gates_passed"]))
        controller: Controller = controller_cls(obs, info, config)
        i = 0
        fps = 60

        while True:
            curr_time = i / config.env.freq
            if abort_at is not None and i == round(abort_at * config.env.freq):
                logger.info(
                    "Starting checked recovery in %s at %.3f m/s",
                    controller.phase.name,
                    np.linalg.norm(obs["vel"]),
                )
                controller.abort(obs, "simulated operator abort")

            t_loop = time.perf_counter()
            action = controller.compute_control(obs, info)
            control_time = time.perf_counter() - t_loop

            obs, reward, terminated, truncated, info = env.step(action)
            if race_tape:
                tape.append((obs["pos"], obs["vel"], obs["n_gates_passed"]))
            # Update the controller internal state and models.
            t_callback = time.perf_counter()
            controller_finished = controller.step_callback(
                action, obs, reward, terminated, truncated, info
            )
            if (exc := time.perf_counter() - t_callback + control_time - 1 / config.env.freq) > 0:
                logger.warning(f"Controller execution time exceeded loop frequency by {exc:.3f}s.")
            # Add up reward, collisions
            if terminated or truncated or controller_finished:
                break
            if config.sim.render:  # Render the sim if selected.
                if ((i * fps) % config.env.freq) < fps:
                    controller.render_callback(env.unwrapped.sim)
                    env.render()
            i += 1

        if race_tape:
            pos, vel, gates = zip(*tape, strict=True)
            world = env.unwrapped.data
            np.savez(
                race_tape,
                pos=pos,
                vel=vel,
                n_gates_passed=gates,
                t=np.arange(len(tape)) / config.env.freq,
                controller=controller_path.name,
                source="simulation",
                gates_pos=np.asarray(world.gates_pos[0]),
                gates_quat=np.asarray(world.gates_quat[0]),
                obstacles_pos=np.asarray(world.obstacles_pos[0]),
            )
        if hasattr(controller, "plan") and hasattr(controller, "landed"):
            expected = "completed" if abort_at is None else "simulated operator abort"
            if not controller.landed or controller.reason != expected:
                env.close()
                raise RuntimeError(
                    f"Maneuver ended in {controller.phase.name}: {controller.reason}, "
                    f"terminated={terminated}, truncated={truncated}"
                )
            logger.info(
                "Maneuver landed at %.2f s, minimum flown clearance %.3f m",
                curr_time,
                controller.min_flown_clearance,
            )
            ep_times.append(curr_time)
            controller.episode_reset()
            continue
        controller.episode_callback()  # Update the controller internal state and models.
        log_episode_stats(obs, curr_time)
        controller.episode_reset()
        finished = obs["n_gates_passed"] == obs["gate_sequence"].shape[0]
        ep_times.append(curr_time if finished else None)

    # Close the environment
    env.close()
    return ep_times


def log_episode_stats(obs: dict, curr_time: float):
    """Log the statistics of a single episode."""
    finished = obs["n_gates_passed"] == obs["gate_sequence"].shape[0]
    logger.info(
        f"Flight time (s): {curr_time}\n"
        f"Finished: {finished}\n"
        f"Gates passed: {obs['n_gates_passed']}\n"
    )


if __name__ == "__main__":
    logging.basicConfig()
    logging.getLogger("lsy_drone_racing").setLevel(logging.INFO)
    logger.setLevel(logging.INFO)
    fire.Fire(simulate, serialize=lambda _: None)
