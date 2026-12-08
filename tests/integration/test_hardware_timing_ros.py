"""Run in the deploy environment to exercise actual ROS discovery and storage with a fake radio."""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path


def test_synthetic_ros_rehearsal(tmp_path: Path):
    pytest.importorskip("rclpy")
    rosbag2_py = pytest.importorskip("rosbag2_py")
    if not shutil.which("ros2"):
        pytest.skip("ROS 2 CLI unavailable")
    from scripts.hardware_timing import main

    run = main(["bench-command", "--fake-ros", "--duration", "1.5", "--output", str(tmp_path)])
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["fake_radio"]["arming_requests"] == 0
    assert manifest["fake_radio"]["sends"] == 75
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(run / "bag"), storage_id=""),
        rosbag2_py.ConverterOptions("", ""),
    )
    counts = {}
    while reader.has_next():
        topic, _, _ = reader.read_next()
        counts[topic] = counts.get(topic, 0) + 1
    assert set(counts) == set(manifest["bag"]["topics"])
    decisions = [json.loads(row) for row in (run / "host.jsonl").read_text().splitlines()]
    assert any(
        row["motion"]["pose"]["bridge_arrival_ns"] is not None
        for row in decisions
        if row["event"] == "inference_observation"
    )


def test_real_environment_recovery_with_fake_radio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Use the registered deployment environment through admission, abort, landing and close."""
    rclpy = pytest.importorskip("rclpy")
    import gymnasium

    from lsy_drone_racing.hardware_timing import motion
    from lsy_drone_racing.hardware_timing.capture import TraceRecorder
    from lsy_drone_racing.hardware_timing.fake import FakeEnv
    from lsy_drone_racing.utils import load_config
    from lsy_drone_racing.utils.crazyflie import Crazyflie
    from scripts.hardware_timing import ROOT, parse_args, run_connected

    config = load_config(ROOT / "config/hardware_timing.toml")
    config.lab.survey_verified = True
    args = parse_args(["flight"])
    trace = TraceRecorder(tmp_path, {"mode": "synthetic real-env recovery"})
    fixture = FakeEnv(config, trace, bench=False, fail_at=4)
    monkeypatch.setattr(Crazyflie, "from_radio", lambda **kwargs: fixture.drone)
    monkeypatch.setattr(motion, "TimedMotionConnector", lambda *a, **k: fixture._ros_connector)
    monkeypatch.setattr(Crazyflie, "return_to_start", lambda *a, **k: pytest.fail("second landing"))
    rclpy.init()
    env = None
    try:
        env = gymnasium.make(
            "RealDroneRacing-v0",
            drones=config.deploy.drones,
            freq=config.env.freq,
            track=config.env.track,
            randomizations=config.env.randomizations,
            dynamics=config.sim.dynamics,
            sensor_range=config.env.sensor_range,
            control_mode="attitude",
            recorder=trace,
        )
        with pytest.raises(OSError, match="injected"):
            run_connected(args, config, env, trace, bag=None, running=rclpy.ok)
        assert fixture.radio.arms == 1
        # A previous takeoff latch must never re-enable the stock projected return.
        env.unwrapped.data.taken_off = True
    finally:
        if env is not None:
            env.close()
        trace.close(status="partial")
        rclpy.try_shutdown()
    events = [
        json.loads(row)["event"] for row in (trace.path / "host.jsonl").read_text().splitlines()
    ]
    assert events.index("arm_request") < events.index("step_error") < events.index("landed")
    assert events.count("landed") == 1
