"""Launch script for the real race.

Usage:

python deploy.py <path/to/controller.py> <path/to/config.toml>

"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

import fire
import gymnasium
import rclpy

from lsy_drone_racing.envs.race_core import RaceCoreEnv
from lsy_drone_racing.hardware_timing.loop import decision_loop
from lsy_drone_racing.utils import load_config, load_controller
from lsy_drone_racing.utils.deploy_viewer import DeployViewer

if TYPE_CHECKING:
    from lsy_drone_racing.envs.real_race_env import RealDroneRaceEnv

logger = logging.getLogger(__name__)


def main(
    config: str = "level2.toml",
    controller: str | None = None,
    render: bool = False,
    record: bool = False,
    telemetry: str = "timing",
    pack: str | None = None,
    race_tape: str | None = None,
) -> Path | None:
    """Deployment script to run the controller on the real drone.

    Args:
        config: Path to the competition configuration. Assumes the file is in `config/`.
        controller: The name of the controller file in `lsy_drone_racing/control/` or None. If None,
         the controller specified in the config file is used.
        record: Run the recorded lab launcher using the selected configuration.
        telemetry: Onboard logging profile for recorded runs.
        pack: Recorded battery identifier.
        race_tape: Planned decision-rate course tape for race admission.
        render: Show a live MuJoCo window that mirrors the real race from mocap data.
    """
    config_name = config
    config = load_config(Path(__file__).parents[1] / "config" / config)
    if controller is not None:
        config.controller.file = controller

    if (
        record
        or "lab" in config
        or config.controller.file
        in {
            "hover_hold.py",
            "vertical_step_response.py",
            "straight_line_shuttle.py",
            "figure_eight_tracking.py",
        }
    ):
        if "lab" not in config:
            raise ValueError(
                "Select the measured lab configuration with --config=hardware_timing.toml"
            )
        if render:
            raise ValueError("Use the recorded launcher without the deployment viewer")
        if __package__:
            from scripts.hardware_timing import main as launch
        else:
            from hardware_timing import main as launch
        args = [
            "flight",
            "--config",
            config_name,
            "--controller",
            config.controller.file,
            "--telemetry",
            telemetry,
        ]
        if pack:
            args.extend(["--pack", pack])
        if race_tape:
            args.extend(["--race-tape", race_tape])
        return launch(args)

    rclpy.init()
    env: RealDroneRaceEnv = gymnasium.make(
        "RealDroneRacing-v0",
        drones=config.deploy.drones,
        freq=config.env.freq,
        track=config.env.track,
        randomizations=config.env.randomizations,
        dynamics=config.sim.dynamics,
        sensor_range=config.env.sensor_range,
        control_mode=config.env.control_mode,
    )
    viewer = None
    try:
        if render:
            viewer_sim_config = config.sim.copy_and_resolve_references()
            viewer_sim_config.drone = config.deploy.drones[0]["drone"]
            viewer_sim_config.camera = -1
            viewer_env = RaceCoreEnv(
                n_envs=1,
                n_drones=1,
                freq=config.env.freq,
                sim_config=viewer_sim_config,
                sensor_range=config.env.sensor_range,
                track=config.env.track,
                control_mode=config.env.control_mode,
                seed=config.env.seed,
                device="cpu",
            )
            viewer = DeployViewer(viewer_env)
            viewer.warm_up()

        obs, info = env.reset(seed=config.env.seed, options=config.deploy)

        if render:
            viewer.set_track(
                gates_pos=env.unwrapped.gates.pos,
                gates_quat=env.unwrapped.gates.quat,
                obstacles_pos=env.unwrapped.obstacles.pos,
            )
            viewer.update(obs["pos"], obs["quat"])

        control_path = Path(__file__).parents[1] / "lsy_drone_racing/control"
        controller_path = control_path / config.controller.file
        controller_cls = load_controller(controller_path)
        controller = controller_cls(obs, info, config)
        start_time = time.perf_counter()
        _, next_obs = decision_loop(env, controller, config.env.freq, rclpy.ok, viewer=viewer)
        if next_obs is None:
            next_obs = obs
        ep_time = time.perf_counter() - start_time
        finished_track = next_obs["n_gates_passed"] == next_obs["gate_sequence"].shape[0]
        logger.info(f"Track time: {ep_time:.3f}s" if finished_track else "Task not completed")
    finally:
        if viewer is not None:
            viewer.close()
        env.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("jax").setLevel(logging.ERROR)
    logger.setLevel(logging.INFO)
    logging.getLogger("lsy_drone_racing").setLevel(logging.INFO)
    fire.Fire(main)
