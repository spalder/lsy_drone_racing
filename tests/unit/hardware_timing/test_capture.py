from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from lsy_drone_racing.hardware_timing.capture import TraceRecorder
from lsy_drone_racing.hardware_timing.motion import MotionStore
from lsy_drone_racing.hardware_timing.onboard import OnboardCollector, select_blocks

if TYPE_CHECKING:
    from pathlib import Path


class FakeLog:
    """Generate clocked samples from an in-memory firmware log table."""

    def __init__(self, toc: dict[str, str], silent: bool = False) -> None:
        """Initialize the variable table and optional telemetry silence."""
        self.toc = toc
        self.silent = silent
        self.active = []

    def names(self) -> list[str]:
        """List variables offered by this fake firmware."""
        return list(self.toc)

    def get_type(self, name: str) -> str:
        """Return the firmware type for the selected variable."""
        return self.toc[name]

    async def create_block(self) -> Any:
        """Create an independent block with selectable variables and sampling period."""

        class Block:
            def __init__(self, log: FakeLog) -> None:
                self.log = log
                self.names = []

            async def add_variable(self, name: str) -> None:
                self.names.append(name)

            async def start(self, period: int) -> Block:
                self.period = period
                self.tick = (1 << 24) - period
                self.log.active.append(self)
                return self

            async def next(self) -> SimpleNamespace:
                await asyncio.sleep(0.001)
                self.tick = (self.tick + self.period) % (1 << 24)
                return SimpleNamespace(
                    timestamp=self.tick,
                    data={}
                    if self.log.silent
                    else {k: 3890 if k == "pm.vbatMV" else 3.89 for k in self.names},
                )

            async def stop(self) -> None:
                self.log.active.remove(self)

        return Block(self)


@pytest.mark.parametrize("profile", ["timing", "racing"])
@pytest.mark.parametrize(("channel", "unit"), [("pm.vbat", "V"), ("pm.vbatMV", "mV")])
def test_battery_block_and_native_clocks(
    tmp_path: Path, profile: str, channel: str, unit: str
) -> None:
    recorder = TraceRecorder(tmp_path, {})
    log = FakeLog({channel: "u16" if unit == "mV" else "f32", "gyro.y": "f32"})
    collector = OnboardCollector(SimpleNamespace(log=lambda: log), recorder, profile)

    async def run():
        await collector.start()
        await asyncio.sleep(0.007)
        await collector.stop()

    asyncio.run(run())
    recorder.close()
    assert not log.active
    report = json.loads((recorder.path / "manifest.json").read_text())["telemetry"]
    assert report["battery"]["status"] == "observed"
    assert report["battery"]["source"] == channel
    assert "ctrltarget.thrust" in report["missing_channels"]
    rows = [json.loads(row) for row in (recorder.path / "onboard.jsonl").read_text().splitlines()]
    samples = [row for row in rows if row["block"] == "battery"]
    assert all(row["units"] == {channel: unit} and row["period_ms"] == 100 for row in samples)
    assert samples[0]["battery_v"] == pytest.approx(3.89)
    assert samples[1]["elapsed_since_last_ms"] == 100
    clocks = [json.loads(row) for row in (recorder.path / "clocks.jsonl").read_text().splitlines()]
    assert [row["phase"] for row in clocks if row["event"] == "device_anchor"] == ["start", "end"]


def test_silent_voltage_is_missing_and_host_trace_survives_interrupt(tmp_path: Path) -> None:
    recorder = TraceRecorder(tmp_path, {})
    log = FakeLog({"pm.vbat": "f32"}, silent=True)
    collector = OnboardCollector(SimpleNamespace(log=lambda: log), recorder, "timing")

    async def run():
        await collector.start()
        await collector.stop()

    asyncio.run(run())
    recorder.close("interrupted")
    assert collector.report["battery"]["status"] == "no_valid_samples"
    assert "battery" in select_blocks({}, "racing")[1][0]
    assert json.loads((recorder.path / "manifest.json").read_text())["status"] == "interrupted"


def test_repeated_correction_prediction_and_late_twist(tmp_path: Path) -> None:
    recorder = TraceRecorder(tmp_path, {})
    store = MotionStore(recorder)
    pose = {"pos": np.zeros(3), "quat": [0, 0, 0, 1]}
    twist = {"vel": np.zeros(3), "ang_vel": np.zeros(3)}
    store.bridge_frame(dict(stamp_ns=100, arrival_ns=10, sequence=17, boot_id=store.boot))

    def publish(kind: str, stamp: int, generation: int, arrival: int, source_stamp: int) -> None:
        store.estimate("cf1", kind, pose if kind == "pose" else twist, stamp, arrival, "world")
        store.publication(
            "cf1",
            {
                "kind": kind,
                "stamp_ns": stamp,
                "estimate_id": generation,
                "correction_stamp_ns": source_stamp,
            },
        )

    publish("pose", 200, 1, 21, 100)
    publish("twist", 200, 1, 22, 100)
    _, info = store.snapshot("cf1")
    assert info["pose"]["last_corrected_frame"] == 17
    publish("pose", 210, 2, 30, 100)
    values, info = store.snapshot("cf1")
    assert [info[k]["generation"] for k in ("pose", "twist")] == [2, 1]
    assert [info[k]["last_corrected_frame"] for k in ("pose", "twist")] == [17, 17]
    assert info["pose"]["bridge_arrival_ns"] == 10
    assert info["pose"]["capture_monotonic_ns"] is None
    values["pos"][:] = 99
    assert np.array_equal(store.snapshot("cf1")[0]["pos"], pose["pos"])
    publish("twist", 210, 2, 40, 100)
    publish("pose", 220, 3, 41, 101)
    assert store.snapshot("cf1")[1]["pose"]["last_corrected_frame"] is None
    recorder.close()


def test_writer_freezes_mutable_observations_and_counts_overflow(tmp_path: Path) -> None:
    recorder = TraceRecorder(tmp_path, {}, queue_size=10)
    arr = np.array([1.0, np.nan])
    recorder.record("host", "snapshot", pos=arr)
    # Force bounded-queue loss independently of the writer thread scheduling.
    from queue import Full
    from unittest.mock import patch

    with patch.object(recorder._queue, "put_nowait", side_effect=Full):
        recorder.record("host", "unavailable")
    arr[0] = 2.0
    recorder.close("interrupted")
    assert recorder.manifest["dropped_events"]["host"] == 1
    assert json.loads((recorder.path / "host.jsonl").read_text())["pos"] == [1, None]
    assert recorder.manifest["status"] == "interrupted"


def test_tf_frame_and_age_validation(tmp_path: Path) -> None:
    from lsy_drone_racing.hardware_timing.motion import TimedMotionConnector

    recorder = TraceRecorder(tmp_path, {})
    connector = TimedMotionConnector.__new__(TimedMotionConnector)
    MotionStore.__init__(connector, recorder)
    connector.world_frame = "world"
    connector.tf_names = {"gate1"}

    def publish(sec: int, parent: str = "world", child: str = "gate1") -> None:
        header = SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=0), frame_id=parent)
        v = SimpleNamespace(x=0.1, y=0.2, z=0.3, w=0.9)
        transform = SimpleNamespace(
            header=header,
            child_frame_id=child,
            transform=SimpleNamespace(translation=v, rotation=v),
        )
        connector._tf(SimpleNamespace(transforms=[transform]))

    publish(12)
    first = connector.layout(["gate1"])["gate1"]["arrival_ns"]
    publish(12)
    publish(11)
    assert connector.layout(["gate1"])["gate1"]["arrival_ns"] == first
    publish(13)
    assert connector.layout(["gate1"])["gate1"]["arrival_ns"] > first
    publish(14, parent="base_link")
    with pytest.raises(ValueError, match="base_link"):
        connector.layout(["gate1"])
    publish(15, child="other/gate1")
    with pytest.raises(ValueError, match="other/gate1"):
        connector.layout(["gate1"])
    recorder.close()


@pytest.mark.parametrize("failure", ["emergency_stop", "stop_telemetry"])
def test_failed_shutdown_still_disconnects(failure: str) -> None:
    from lsy_drone_racing.utils.crazyflie import Crazyflie

    drone = Crazyflie.__new__(Crazyflie)
    order = []
    drone._loop = asyncio.new_event_loop()
    drone._loop_thread = drone._estimator_future = None
    drone._estimator_stop_event = SimpleNamespace(set=lambda: order.append("stop_pose"))
    drone._cf = object()
    drone._ros_connector = SimpleNamespace(close=lambda: order.append("close_ros"))

    def step(name: str) -> None:
        order.append(name)
        if name == failure:
            raise OSError("injected failure")

    async def emergency():
        step("emergency_stop")

    async def disconnect():
        step("disconnect")

    drone._emergency_stop = emergency
    drone.stop_telemetry = lambda: step("stop_telemetry")
    drone._disconnect = disconnect
    with pytest.raises(OSError, match="injected"):
        drone.close()
    assert order == ["emergency_stop", "stop_pose", "stop_telemetry", "disconnect", "close_ros"]
    assert drone._loop.is_closed()
