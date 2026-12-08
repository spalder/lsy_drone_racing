"""Bounded host traces and an owned ROS bag for one deployment run."""

from __future__ import annotations

import json
import math
import os
import queue
import signal
import subprocess
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np

if TYPE_CHECKING:
    from rclpy.clock import Clock


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "to_dict"):
        return _jsonable(value.to_dict())
    return value


class TraceRecorder:
    """Snapshot mutable inputs on issue, then append each producer's events in one writer."""

    def __init__(
        self, output_parent: str | Path, metadata: dict, *, queue_size: int = 8192
    ) -> None:
        """Create the run directory and start the bounded event writer."""
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:12]
        self.path = Path(output_parent) / self.run_id
        self.path.mkdir(parents=True, exist_ok=False)
        self._queue = queue.Queue(maxsize=queue_size)
        self._lock = threading.Lock()
        self._drops = Counter()
        self._failure = None
        self._closed = False
        packages = {}
        for package in ("crazyflow", "cflib2", "drone-estimators", "jax", "numpy"):
            try:
                packages[package] = version(package)
            except PackageNotFoundError:
                packages[package] = None
        self.manifest = {
            **metadata,
            "schema_version": 1,
            "run_id": self.run_id,
            "status": "recording",
            "packages": packages,
            "clocks": {"monotonic_ns": "host CLOCK_MONOTONIC ns", "device_tick": "CRTP 24-bit ms"},
            "units": {
                "pos": "m",
                "vel": "m/s",
                "quat": "XYZW",
                "ang_vel": "rad/s",
                "action_si": ["rad", "rad", "yaw field rad", "N"],
                "wire": ["deg", "deg", "yaw field deg", "PWM"],
            },
        }
        try:
            self.manifest["git_revision"] = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).parent,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            self.manifest["git_revision"] = None
        self.update_manifest()
        self._thread = threading.Thread(target=self._write, name="timing-writer", daemon=True)
        self._thread.start()
        self.clock_pair("start")

    def clock_pair(self, phase: str, ros_clock: Clock | None = None) -> None:
        """Bracket a reading of wall time and the optional ROS clock on host monotonic time."""
        low = time.monotonic_ns()
        wall_ns = time.time_ns()
        ros_ns = None if ros_clock is None else ros_clock.now().nanoseconds
        self.record(
            "clocks",
            "host_pair",
            phase=phase,
            host_lower_ns=low,
            wall_ns=wall_ns,
            ros_ns=ros_ns,
            host_upper_ns=time.monotonic_ns(),
        )

    def update_manifest(self, **fields: Any) -> None:
        """Atomically replace the run manifest with the updated fields."""
        with self._lock:
            self.manifest.update(_jsonable(fields))
            tmp = self.path / ".manifest.tmp"
            tmp.write_text(json.dumps(_jsonable(self.manifest), allow_nan=False, indent=2) + "\n")
            tmp.replace(self.path / "manifest.json")

    def record(self, producer: str, event: str, **fields: Any) -> None:
        """Freeze an event for the writer and count any loss when its queue is full."""
        stamp = fields.pop("monotonic_ns", time.monotonic_ns())
        if not producer.isidentifier():
            raise ValueError(f"Invalid event producer {producer!r}")
        row = dict(
            _jsonable(fields),
            run_id=self.run_id,
            producer=producer,
            event=event,
            monotonic_ns=stamp,
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("Trace is closed")
            try:
                self._queue.put_nowait(row)
            except queue.Full:
                self._drops[producer] += 1

    def check(self) -> None:
        """Raise when the background writer has failed."""
        if self._failure:
            raise OSError("Trace writer failed") from self._failure

    def _write(self) -> None:
        files = {}
        try:
            while True:
                row = self._queue.get()
                if row is None:
                    break
                key = row["producer"]
                if key not in files:
                    files[key] = (self.path / f"{key}.jsonl").open("a", buffering=1)
                files[key].write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        except Exception as exc:
            self._failure = exc
        finally:
            for file in files.values():
                file.close()

    def close(self, status: str = "complete") -> None:
        """Drain queued events and persist the final run status and loss counts."""
        if self._closed:
            return
        self.clock_pair("end")
        with self._lock:
            self._closed = True
        while self._thread.is_alive():
            try:
                self._queue.put(None, timeout=0.1)
                break
            except queue.Full:
                continue
        self._thread.join()
        self.update_manifest(
            status="writer_error" if self._failure else status,
            dropped_events=dict(self._drops),
            writer_error=(repr(self._failure) if self._failure else None),
        )
        self.check()


class RosBag:
    """Start rosbag2 and verify its subscriptions to live motion publishers before reset."""

    def __init__(self, recorder: TraceRecorder, drone_name: str, *, namespace: str = "") -> None:
        """Select the recorded topics for one vehicle and ROS namespace."""
        self.recorder = recorder
        base = f"{namespace}/drones/{drone_name}"
        self.required = {
            f"{namespace}/tf": "tf2_msgs/msg/TFMessage",
            f"{base}/estimate/pose": "geometry_msgs/msg/PoseStamped",
            f"{base}/estimate/twist": "geometry_msgs/msg/TwistStamped",
            f"{base}/command": "std_msgs/msg/Float64MultiArray",
        }
        self.topics = [
            *self.required,
            f"{base}/estimate/provenance",
            f"{namespace}/hardware_timing/bridge_frame",
        ]
        self.process = self.log = None
        self.ready = False
        self.node_name = "timing_bag_" + uuid4().hex[:12]

    def start(self, timeout: float = 15) -> None:
        """Start rosbag2 and wait for its required motion subscriptions."""
        import rclpy

        bag_dir = self.recorder.path / "bag"
        qos = self.recorder.path / "bag_qos.yaml"
        qos.write_text(
            json.dumps(
                {
                    topic: {
                        "reliability": "best_effort",
                        "durability": "volatile",
                        "history": "keep_last",
                        "depth": 100,
                    }
                    for topic in self.topics
                }
            )
        )
        cmd = [
            "ros2",
            "bag",
            "record",
            "-o",
            str(bag_dir),
            "--node-name",
            self.node_name,
            "--disable-keyboard-controls",
            "--qos-profile-overrides-path",
            str(qos),
            "--topics",
            *self.topics,
        ]
        node = rclpy.create_node(self.node_name + "_monitor")
        try:
            self.log = (self.recorder.path / "rosbag.log").open("wb")
            self.process = subprocess.Popen(
                cmd, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True
            )
            deadline = time.monotonic() + timeout
            while True:
                self.check()
                pending = []
                for topic, type_name in self.required.items():
                    pubs = node.get_publishers_info_by_topic(topic)
                    subs = node.get_subscriptions_info_by_topic(topic)
                    if (
                        len(pubs) != 1
                        or pubs[0].topic_type != type_name
                        or not any(
                            sub.node_name == self.node_name and sub.topic_type == type_name
                            for sub in subs
                        )
                    ):
                        pending.append(topic)
                if not pending:
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        f"Bag lacks a unique live publisher and recorder for {pending}"
                    )
                time.sleep(0.05)
            self.ready = True
            self.recorder.clock_pair("bag_ready", node.get_clock())
            self.recorder.update_manifest(bag={"path": "bag", "topics": self.topics})
        except BaseException:
            self.stop()
            raise
        finally:
            node.destroy_node()

    def check(self) -> None:
        """Check the trace writer and rosbag2 process for early failure."""
        self.recorder.check()
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("ROS bag recorder exited; see rosbag.log")

    def stop(self) -> None:
        """Stop rosbag2 and verify that it finalized the requested bag."""
        try:
            if self.process is None:
                return
            running = self.process.poll() is None
            if running:
                try:
                    os.killpg(self.process.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            rc = self.process.returncode
            metadata = (self.recorder.path / "bag" / "metadata.yaml").is_file()
            self.recorder.record("bag", "stop", returncode=rc, metadata_written=metadata)
            if self.ready and (not running or rc not in (0, 130, -signal.SIGINT) or not metadata):
                raise OSError("ROS bag did not finalize cleanly; inspect rosbag.log")
        finally:
            self.process = None
            self.ready = False
            if self.log is not None:
                self.log.close()
                self.log = None
