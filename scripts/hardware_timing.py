"""One-command disarmed bench, measured preflight and recorded Crazyflie sortie."""

from __future__ import annotations

import argparse
import hashlib
import logging
import time
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lsy_drone_racing.control import Controller
from lsy_drone_racing.hardware_timing.capture import RosBag, TraceRecorder
from lsy_drone_racing.hardware_timing.loop import decision_loop
from lsy_drone_racing.utils import load_config, load_controller

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from gymnasium import Env
    from ml_collections import ConfigDict

    from lsy_drone_racing.envs.real_race_env import RealRaceCoreEnv
    from lsy_drone_racing.hardware_timing.fake import FakeEnv

ROOT = Path(__file__).resolve().parents[1]
MANEUVERS = {
    "hover_hold.py",
    "vertical_step_response.py",
    "straight_line_shuttle.py",
    "figure_eight_tracking.py",
}
RACE = {"attitude_mpcc_v3_safe.py", "attitude_mpcc_v3.py"}


class BenchSequence(Controller):
    """Distinct, seeded attitude levels and irregular holds, with no flight phases."""

    def __init__(self, ticks: int, freq: int, seed: int, motion: bool):
        """Resolve the command sequence before playback."""
        self.tick = 0
        self.motion = motion
        self.edges = {}
        self.stationary_ticks = round(20 * freq)
        self.action = [0.0] * 4
        if motion:
            return
        rng = np.random.default_rng(seed)
        i = 0
        while i < ticks:
            # Distinct bounded levels allow edge matching in the presence of missed packets.
            roll, pitch = rng.uniform(-0.06, 0.06, size=2)
            self.edges[i] = [float(roll), float(pitch), 0.0, 0.0]
            i += int(rng.integers(max(1, freq // 4), freq + 1))

    def compute_control(self, obs: dict, info: dict) -> np.ndarray:
        """Select the precomputed level and mark the current bench window."""
        if self.tick in self.edges:
            self.action = self.edges[self.tick]
        phase = (
            ("stationary" if self.tick < self.stationary_ticks else "hand_motion")
            if self.motion
            else "command"
        )
        self.reference = dict(phase=phase, edge=self.tick in self.edges)
        return np.array(self.action)

    def step_callback(self, *args: object) -> bool:
        """Count each completed decision once."""
        self.tick += 1
        return False


def fresh_motion(
    core: RealRaceCoreEnv | FakeEnv,
    info: dict,
    limit: float,
    obs: dict | None = None,
    max_position_error: float = float("inf"),
) -> None:
    """Use actual independent connector arrivals and the raw tracked vehicle."""
    sources = [core.last_motion[key]["arrival_ns"] for key in ("pose", "twist")]
    tf = core._ros_connector.layout([core.drone_name])[core.drone_name]
    sources.append(tf["arrival_ns"])
    if obs is not None:
        if not all(np.isfinite(obs[k]).all() for k in ("pos", "quat", "vel", "ang_vel")):
            raise RuntimeError("Invalid estimated motion")
        error = np.linalg.norm(np.asarray(tf["pos"]) - obs["pos"])
        if not np.isfinite(error) or error > max_position_error:
            raise RuntimeError(f"Raw tracking and estimated position differ by {error:.3f} m")
    for key in ("pose", "twist"):
        bridge = core.last_motion[key].get("bridge_arrival_ns")
        if bridge is not None:
            sources.append(bridge)
    now = time.monotonic_ns()
    if any(t is None or t > now for t in sources):
        raise RuntimeError("Missing or invalid motion timestamp")
    info["tracking_age_s"] = (now - min(sources)) * 1e-9
    if info["tracking_age_s"] > limit:
        raise RuntimeError(f"Stale motion ({info['tracking_age_s']:.3f} s)")


def layout_for_plan(core: RealRaceCoreEnv | FakeEnv, config: ConfigDict) -> dict:
    """Collect all measured geometry in configured gate and pole order."""
    rows = core.measured_layout(config.lab.max_tracking_age_s)
    return dict(
        pad=np.array(rows[core.drone_name]["pos"]),
        gates_pos=np.stack(
            [rows[f"gate{i + 1}"]["pos"] for i in range(len(config.env.track.gates))]
        ),
        gates_quat=np.stack(
            [rows[f"gate{i + 1}"]["quat"] for i in range(len(config.env.track.gates))]
        ),
        obstacles_pos=np.stack(
            [rows[f"obstacle{i + 1}"]["pos"] for i in range(len(config.env.track.obstacles))]
        ),
    )


def verify_layout(previous: dict, current: dict, config: ConfigDict) -> None:
    """Account for both displacement and rotation of the surveyed gate material."""
    from scipy.spatial.transform import Rotation

    tol = config.lab.mocap_error
    for name in ("pad", "obstacles_pos"):
        if np.any(np.linalg.norm(previous[name] - current[name], axis=-1) > tol):
            raise ValueError(f"{name} moved during preparation; repeat the measured preflight")
    angles = (
        Rotation.from_quat(previous["gates_quat"]).inv() * Rotation.from_quat(current["gates_quat"])
    ).magnitude()
    translation = np.linalg.norm(previous["gates_pos"] - current["gates_pos"], axis=1)
    if np.any(translation + config.lab.physical_ceiling * angles > tol):
        raise ValueError("Gate pose changed during preparation")


def run_connected(
    args: argparse.Namespace,
    config: ConfigDict,
    env: Env | FakeEnv,
    recorder: TraceRecorder,
    bag: RosBag | None,
    running: Callable[[], bool],
) -> None:
    """Prepare a disarmed run and execute its bench or checked flight profile."""
    core = env.unwrapped
    drone = core.drone
    bench = args.mode.startswith("bench")
    freq = config.env.freq
    drone.connect(timeout=10.0)
    drone.reset(arm=False)
    drone.start_telemetry(args.telemetry)
    options = dict(config.deploy.to_dict(), max_tracking_age_s=config.lab.max_tracking_age_s)
    if bench:
        options.update(
            real_track_objects=False, check_race_track=False, check_drone_start_pos=False
        )
    elif not options.get("real_track_objects"):
        raise ValueError("Lab flights require measured track objects")
    obs, info = env.reset(seed=config.env.seed, options=options)

    def recording_ok() -> None:
        recorder.check()
        if bag is not None:
            bag.check()

    if bench:
        ticks = round(args.duration * freq)
        seq = BenchSequence(ticks, freq, args.seed, args.mode == "bench-motion")
        recorder.update_manifest(
            command_sequence=seq.edges if not seq.motion else {}, seed=args.seed
        )
        if args.fake:
            core._ros_connector.hand_motion = seq.motion
        count, _ = decision_loop(
            env,
            seq,
            freq,
            running,
            recorder=recorder,
            max_steps=ticks,
            send=not seq.motion,
            guard=lambda *_: recording_ok(),
        )
        recording_ok()
        if count != ticks:
            raise InterruptedError("Bench run interrupted")
        return
    layout = layout_for_plan(core, config)
    recorder.update_manifest(measured_layout=layout, race_tape=args.race_tape)
    race = None
    controller_path = ROOT / "lsy_drone_racing/control" / config.controller.file
    cls = load_controller(controller_path)
    if config.controller.file in RACE:
        from lsy_drone_racing.hardware_timing.race import RaceRoute

        if not args.race_tape:
            raise ValueError("Select the demonstrated lap using --race-tape")
        race = plan = RaceRoute(config, args.race_tape, layout, measured=not args.fake)
    else:
        plan = cls.prepare(config, **layout, measured=not args.fake)
        info["lab_plan"] = plan
    plan.save(recorder.path)
    controller = cls(obs, info, config)
    if args.fake:
        core.controller = controller
    recorder.update_manifest(
        controller_sha256=hashlib.sha256(controller_path.read_bytes()).hexdigest()
    )

    def guard(current: dict, step_info: dict, missed: int, recovering: bool) -> None:
        if not drone.is_connected:
            raise ConnectionError("Radio disconnected")
        fresh_motion(
            core, step_info, config.lab.max_tracking_age_s, current, config.lab.tracking_error
        )
        if not recovering and not getattr(controller, "recovering", False):
            recording_ok()
            if missed >= 2:
                raise RuntimeError("Two consecutive missed control deadlines")
            if race:
                race.monitor(current)

    obs = {k: v[0] for k, v in core.obs().items()}
    verify_layout(layout, layout_for_plan(core, config), config)
    fresh_motion(core, info, config.lab.max_tracking_age_s, obs, config.lab.tracking_error)
    if (
        np.linalg.norm(obs["pos"] - layout["pad"]) > config.lab.settle_distance
        or np.linalg.norm(obs["vel"]) > config.lab.settle_speed
    ):
        raise ValueError("Vehicle is not settled on the measured launch pad")
    recording_ok()
    modes = recorder.manifest.get("telemetry", {}).get("parameters", {})
    for key in ("flightmode.stabModeRoll", "flightmode.stabModePitch", "flightmode.stabModeYaw"):
        if modes.get(key) is not None and float(modes[key]) != 1.0:
            raise ValueError(
                f"{key} readback {modes[key]} conflicts with the configured attitude law"
            )
    recorder.record("host", "preflight_passed")
    if args.mode == "preflight":
        return
    if not running():
        raise InterruptedError("Flight cancelled before arm")
    recorder.record("host", "arm_request")
    drone.arm()
    reason = "completed lap" if race else "maneuver stopped before landing"
    failure = None
    try:
        _, last = decision_loop(
            env,
            controller,
            freq,
            running,
            recorder=recorder,
            guard=guard,
            max_steps=config.lab.max_episode_steps,
        )
        if getattr(controller, "landed", False):
            fresh_motion(core, {}, config.lab.max_tracking_age_s)
            recorder.record("host", "landed", reason=controller.reason)
            recorder.update_manifest(end_reason=controller.reason)
            if controller.reason != "completed":
                raise InterruptedError(controller.reason)
            return
        if last is None or (
            race and int(last["n_gates_passed"]) != len(config.env.track.gate_order)
        ):
            raise RuntimeError("Flight ended before completing the profile")
    except (Exception, KeyboardInterrupt) as exc:
        failure, reason = exc, repr(exc)
    if getattr(controller, "landed", False) and failure:
        raise failure
    recorder.record("host", "recovery_start", reason=reason)
    obs = {k: v[0] for k, v in core.obs().items()}
    fresh_motion(core, {}, config.lab.max_tracking_age_s, obs, config.lab.tracking_error)
    if not running() or not drone.is_connected:
        raise RuntimeError("Link or motion service unavailable for guided recovery")
    if race:
        controller = race.recovery(obs, reason)
    else:
        controller.abort(obs, reason)
    if args.fake:
        core.controller = controller
    decision_loop(
        env,
        controller,
        freq,
        running,
        recorder=recorder,
        guard=guard,
        recovering=True,
        start_id=getattr(drone, "decision_id", -1) + 1,
        max_steps=config.lab.max_episode_steps,
    )
    if not controller.landed:
        raise RuntimeError("Guided recovery did not reach touchdown")
    fresh_motion(core, {}, config.lab.max_tracking_age_s)
    recorder.record("host", "landed", reason=reason)
    if failure:
        raise failure
    if not race:
        raise RuntimeError(reason)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Read the selected rig, profile and recording destination."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["bench-motion", "bench-command", "preflight", "flight"])
    p.add_argument(
        "--config", default="hardware_timing.toml", help="TOML under config/ or absolute path"
    )
    p.add_argument("--controller", choices=sorted(MANEUVERS | RACE))
    p.add_argument("--telemetry", choices=["timing", "racing", "minimal"], default="timing")
    p.add_argument("--output", type=Path, default=Path("logs/hardware_timing"))
    p.add_argument("--pack", help="Battery identifier for the manifest")
    p.add_argument(
        "--notes", help="Rig, firmware, pack mass, props/guards, tracking and operator notes"
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--duration", type=float, default=60.0, help="Bench duration in seconds")
    p.add_argument("--axis", choices=["x", "y"], help="Shuttle axis")
    p.add_argument(
        "--race-tape", type=Path, help="Decision-rate NPZ from the selected demonstrated pace"
    )
    p.add_argument(
        "--motors-inhibited", action="store_true", help="Confirm disarmed, props-off bench setup"
    )
    p.add_argument("--fake", action="store_true", help="In-process synthetic motion and fake radio")
    p.add_argument(
        "--fake-ros",
        action="store_true",
        help="Bench with synthetic ROS topics, rosbag2 and fake radio",
    )
    p.add_argument("--fake-fail-at", type=int, help="Inject a fake radio send failure (one-based)")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> Path:
    """Own capture, flight or bench, teardown and analysis for one run."""
    args = parse_args(argv)
    config_path = ROOT / "config" / args.config
    config = load_config(config_path)
    config.controller.file = args.controller or config.controller.file
    if config.controller.file not in MANEUVERS | RACE:
        raise ValueError("Unsupported recorded controller")
    if (
        len(config.deploy.drones) != 1
        or config.env.freq != 50
        or config.env.control_mode != "attitude"
    ):
        raise ValueError("Lab recorder expects one attitude-mode drone at 50 Hz")
    if args.axis:
        config.lab.axis = args.axis
    bench = args.mode.startswith("bench")
    if args.fake_ros:
        if not bench:
            raise ValueError("--fake-ros is a bench rehearsal")
        args.fake = True
    if bench and not args.fake and not args.motors_inhibited:
        raise ValueError(
            "Real bench runs require a verified disarmed props-off rig (--motors-inhibited)"
        )
    if bench and (not np.isfinite(args.duration) or round(args.duration * config.env.freq) < 1):
        raise ValueError("Bench duration must allow at least one decision")
    if args.fake_fail_at is not None and not args.fake:
        raise ValueError("--fake-fail-at requires --fake")
    if args.fake and config.controller.file in RACE and args.mode == "flight":
        raise ValueError("Use the simulator to rehearse race controllers")
    recorder = TraceRecorder(
        args.output,
        dict(
            mode=args.mode,
            synthetic=args.fake,
            pack=args.pack,
            config=config.to_dict(),
            config_file=str(config_path),
            controller=config.controller.file,
            telemetry_profile=args.telemetry,
            notes=args.notes,
            frequency_hz=config.env.freq,
            bench_motor_inhibition_confirmed=args.motors_inhibited,
        ),
    )
    print(f"Recording in {recorder.path.resolve()}", flush=True)
    status = "partial"
    try:
        with ExitStack() as resources:

            def running() -> bool:
                return True

            if not args.fake or args.fake_ros:
                import rclpy
                from rclpy.signals import SignalHandlerOptions

                # Ctrl-C can request a landing while the ROS executor is still available.
                rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
                resources.callback(rclpy.try_shutdown)
                running = rclpy.ok
            bag = None
            if args.fake_ros:
                from lsy_drone_racing.hardware_timing.synthetic_ros import SyntheticRosEnv

                env = SyntheticRosEnv(config, recorder, bench=True, fail_at=args.fake_fail_at)
                bag = env.bag()
            elif args.fake:
                from lsy_drone_racing.hardware_timing.fake import FakeEnv

                env = FakeEnv(
                    config,
                    recorder,
                    bench=bench or args.mode == "preflight",
                    fail_at=args.fake_fail_at,
                )
            else:
                import gymnasium

                env = gymnasium.make(
                    "RealDroneRacing-v0",
                    drones=config.deploy.drones,
                    freq=config.env.freq,
                    track=config.env.track,
                    randomizations=config.env.randomizations,
                    dynamics=config.sim.dynamics,
                    sensor_range=config.env.sensor_range,
                    control_mode=config.env.control_mode,
                    recorder=recorder,
                    bench=bench,
                )
                bag = RosBag(recorder, env.unwrapped.drone_name)

            if bag:
                resources.callback(bag.stop)
            if args.fake:

                def fake_counts():
                    recorder.update_manifest(
                        fake_radio=dict(
                            arming_requests=env.radio.arms,
                            external_poses=env.radio.external_poses,
                            sends=env.radio.sends,
                        )
                    )

                resources.callback(fake_counts)
            # Stop motors and onboard capture before disconnect. Keep ROS and the bag
            # alive until the wrapper has finished its complete shutdown sequence.
            resources.callback(env.close)
            if args.fake and args.race_tape and args.mode == "preflight":
                env.use_sim_layout(args.race_tape)
            if bag:
                bag.start()
            run_connected(args, config, env, recorder, bag, running)
        status = "complete"
    except BaseException as exc:
        recorder.record("host", "run_error", error=repr(exc))
        raise
    finally:
        recorder.close(status=status)
        if __package__:
            from scripts.analyze_hardware_timing import analyze_run
        else:
            from analyze_hardware_timing import analyze_run

        summary = analyze_run(recorder.path)
        missing = (summary.get("telemetry") or {}).get("missing_channels", [])
        if missing:
            print("Missing onboard channels:", ", ".join(missing))
        print(f"Run files and analysis: {recorder.path.resolve()}", flush=True)
    return recorder.path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
