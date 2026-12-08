"""Atomic pose and twist reads with independently keyed estimator and bridge provenance."""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Collection, Hashable

    from builtin_interfaces.msg import Time
    from geometry_msgs.msg import Point, PoseStamped, Quaternion, TwistStamped, Vector3
    from std_msgs.msg import String
    from tf2_msgs.msg import TFMessage

    from lsy_drone_racing.hardware_timing.capture import TraceRecorder


def _remember(cache: OrderedDict, key: Hashable, value: dict) -> None:
    # Duplicate stamps in a topic cannot establish lineage. Never nearest-time join.
    cache[key] = None if key in cache else value
    if len(cache) > 4096:
        cache.popitem(last=False)


def _ns(stamp: Time) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _vec(vector: Point | Vector3) -> np.ndarray:
    return np.array([vector.x, vector.y, vector.z], dtype=np.float32)


def _quat(q: Quaternion) -> np.ndarray:
    return np.array([q.x, q.y, q.z, q.w], dtype=np.float32)


class MotionStore:
    """The actual flight consumer and synthetic inputs use this same value/metadata store."""

    def __init__(self, recorder: TraceRecorder) -> None:
        """Initialize per-topic state and bounded frame lineage caches."""
        self.recorder = recorder
        self.lock = threading.Lock()
        self.latest = {}
        self.transforms = {}
        self.frame_faults = {}
        self.bridge = OrderedDict()
        self.lineage = OrderedDict()
        self.boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()

    def estimate(
        self, name: str, kind: str, values: dict, stamp_ns: int, arrival_ns: int, frame_id: str
    ) -> None:
        """Store an independent pose or twist callback and its local generation."""
        key = (name, kind)
        with self.lock:
            old = self.latest.get(key)
            if old and stamp_ns <= old[1]["stamp_ns"]:
                self.recorder.record(
                    "motion",
                    "nonadvancing_stamp",
                    name=name,
                    kind=kind,
                    stamp_ns=stamp_ns,
                    monotonic_ns=arrival_ns,
                )
                return
            generation = old[1]["generation"] + 1 if old else 1
            meta = {
                "generation": generation,
                "stamp_ns": stamp_ns,
                "arrival_ns": arrival_ns,
                "frame_id": frame_id,
                "estimate_id": None,
                "last_corrected_frame": None,
                "bridge_arrival_ns": None,
                "capture_monotonic_ns": None,
            }
            self.latest[key] = (
                {k: np.array(v, dtype=np.float32, copy=True) for k, v in values.items()},
                meta,
            )
        self.recorder.record("motion", kind, name=name, monotonic_ns=arrival_ns, **meta)

    def publication(self, name: str, message: dict) -> None:
        """Associate estimator publication metadata with its topic and timestamp."""
        with self.lock:
            _remember(self.lineage, (name, message["kind"], message["stamp_ns"]), message)
        self.recorder.record("motion", "estimator_publication", name=name, **message)

    def bridge_frame(self, message: dict) -> None:
        """Preserve bridge sequence and arrival information for a correction."""
        with self.lock:
            _remember(self.bridge, message["stamp_ns"], message)
        self.recorder.record("motion", "bridge_frame", **message)

    def snapshot(self, name: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Copy motion with the pose and twist generations consumed under one lock."""
        values, provenance = {}, {}
        with self.lock:
            if name in self.frame_faults:
                raise ValueError(self.frame_faults[name])
            provenance["snapshot_begin_ns"] = time.monotonic_ns()
            for kind in ("pose", "twist"):
                state, base = self.latest[name, kind]
                meta = base.copy()
                values.update({k: v.copy() for k, v in state.items()})
                publication = self.lineage.get((name, kind, meta["stamp_ns"]))
                if publication:
                    meta.update(
                        estimate_id=publication["estimate_id"],
                        correction_stamp_ns=publication["correction_stamp_ns"],
                    )
                    bridge = self.bridge.get(publication["correction_stamp_ns"])
                    if bridge:
                        meta["last_corrected_frame"] = bridge["sequence"]
                        if bridge["boot_id"] == self.boot:
                            meta["bridge_arrival_ns"] = bridge["arrival_ns"]
                provenance[kind] = meta
            provenance["snapshot_end_ns"] = time.monotonic_ns()
        return values, provenance

    def layout(self, names: Collection[str]) -> dict[str, dict]:
        """Copy surveyed transforms and their measurement timestamps."""
        with self.lock:
            for name in names:
                if name in self.frame_faults:
                    raise ValueError(self.frame_faults[name])
            return {
                name: {
                    **self.transforms[name],
                    "pos": self.transforms[name]["pos"].copy(),
                    "quat": self.transforms[name]["quat"].copy(),
                }
                for name in names
            }


class TimedMotionConnector(MotionStore):
    """Single ROS executor for estimate callbacks, TF, and optional timing companion topics."""

    def __init__(
        self,
        names: Collection[str],
        recorder: TraceRecorder,
        tf_names: Collection[str] = (),
        timeout: float = 10,
        *,
        namespace: str = "",
    ) -> None:
        """Subscribe to motion and wait for the requested initial state and track layout."""
        import rclpy
        from geometry_msgs.msg import PoseStamped, TwistStamped
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String
        from tf2_msgs.msg import TFMessage

        super().__init__(recorder)
        self.tf_names = set(tf_names)
        self.world_frame = "world"  # Pinned estimator's pose header and bridge reference frame.
        self.node = rclpy.create_node("timed_connector_" + uuid4().hex)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        metadata_qos = QoSProfile(depth=100, reliability=ReliabilityPolicy.BEST_EFFORT)
        for name in names:
            prefix = f"{namespace}/drones/{name}/estimate"
            self.node.create_subscription(
                PoseStamped, prefix + "/pose", partial(self._pose, name), qos
            )
            self.node.create_subscription(
                TwistStamped, prefix + "/twist", partial(self._twist, name), qos
            )
            self.node.create_subscription(
                String, prefix + "/provenance", partial(self._metadata, name), metadata_qos
            )
        self.node.create_subscription(TFMessage, namespace + "/tf", self._tf, metadata_qos)
        self.node.create_subscription(
            String,
            namespace + "/hardware_timing/bridge_frame",
            partial(self._metadata, None),
            metadata_qos,
        )
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + timeout
        try:
            while time.monotonic() < deadline:
                with self.lock:
                    if all(
                        (name, k) in self.latest for name in names for k in ("pose", "twist")
                    ) and (self.tf_names <= self.transforms.keys()):
                        break
                time.sleep(0.01)
            else:
                raise TimeoutError("Missing tracked object, pose, or twist in timed connector")
        except BaseException:
            self.close()
            raise

    def _valid_frame(self, name: str, actual: str, expected: str) -> bool:
        if actual.lstrip("/") != expected:
            with self.lock:
                self.frame_faults[name] = f"{name} frame {actual!r}, expected {expected!r}"
            self.recorder.record(
                "motion", "frame_error", name=name, frame=actual, expected=expected
            )
            return False
        return True

    def _pose(self, name: str, msg: PoseStamped) -> None:
        if not self._valid_frame(name, msg.header.frame_id, self.world_frame):
            return
        now = time.monotonic_ns()
        self.estimate(
            name,
            "pose",
            {"pos": _vec(msg.pose.position), "quat": _quat(msg.pose.orientation)},
            _ns(msg.header.stamp),
            now,
            msg.header.frame_id,
        )

    def _twist(self, name: str, msg: TwistStamped) -> None:
        if not self._valid_frame(name, msg.header.frame_id, name):
            return
        now = time.monotonic_ns()
        self.estimate(
            name,
            "twist",
            {"vel": _vec(msg.twist.linear), "ang_vel": _vec(msg.twist.angular)},
            _ns(msg.header.stamp),
            now,
            msg.header.frame_id,
        )

    def _tf(self, msg: TFMessage) -> None:
        now = time.monotonic_ns()
        seen = set()
        for tf in msg.transforms:
            child = tf.child_frame_id.lstrip("/")
            name = child.rsplit("/", 1)[-1]
            if name not in self.tf_names:
                continue
            if not self._valid_frame(name, child, name) or not self._valid_frame(
                name, tf.header.frame_id, self.world_frame
            ):
                continue
            stamp_ns = _ns(tf.header.stamp)
            with self.lock:
                if name in seen:
                    self.frame_faults[name] = f"Duplicate TF transform for {name}"
                    continue
                seen.add(name)
                previous = self.transforms.get(name)
                if stamp_ns <= 0 or (previous and stamp_ns <= previous["stamp_ns"]):
                    continue
                self.transforms[name] = dict(
                    pos=_vec(tf.transform.translation),
                    quat=_quat(tf.transform.rotation),
                    arrival_ns=now,
                    stamp_ns=stamp_ns,
                    frame_id=tf.header.frame_id,
                )

    def _metadata(self, name: str | None, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            if name is None:
                for key in ("sequence", "stamp_ns", "boot_id", "arrival_ns"):
                    if key not in data:
                        raise ValueError(f"Missing bridge field {key}")
                self.bridge_frame(data)
            else:
                for key in ("kind", "stamp_ns", "estimate_id", "correction_stamp_ns"):
                    if key not in data:
                        raise ValueError(f"Missing estimator field {key}")
                self.publication(name, data)
        except (ValueError, KeyError, TypeError) as exc:
            self.recorder.record("motion", "metadata_error", name=name, error=repr(exc))

    def close(self) -> None:
        """Stop the ROS executor and destroy its subscriptions."""
        self.executor.shutdown()
        self.thread.join()
        self.node.destroy_node()
