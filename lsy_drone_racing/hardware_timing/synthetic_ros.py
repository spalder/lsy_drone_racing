"""Fake radio rehearsal through real ROS publishers, connector and rosbag2 storage."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import rclpy
from geometry_msgs.msg import (
    Point,
    PoseStamped,
    Quaternion,
    TransformStamped,
    TwistStamped,
    Vector3,
)
from std_msgs.msg import Float64MultiArray, String
from tf2_msgs.msg import TFMessage

from lsy_drone_racing.hardware_timing.capture import RosBag
from lsy_drone_racing.hardware_timing.fake import FakeEnv
from lsy_drone_racing.hardware_timing.motion import TimedMotionConnector

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ml_collections import ConfigDict
    from numpy.typing import NDArray

    from lsy_drone_racing.hardware_timing.capture import TraceRecorder
    from lsy_drone_racing.hardware_timing.fake import FakeMotion


def _xyz(cls: type[Vector3] | type[Point], xyz: NDArray) -> Vector3 | Point:
    return cls(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))


def _xyzw(xyzw: NDArray) -> Quaternion:
    return Quaternion(x=float(xyzw[0]), y=float(xyzw[1]), z=float(xyzw[2]), w=float(xyzw[3]))


class SyntheticPublishers:
    """One synthetic mocap and estimator clock with deliberately independent ROS publications."""

    def __init__(self, source: FakeMotion, namespace: str) -> None:
        """Initialize the synthetic ROS graph and start its producer thread."""
        self.source = source
        self.connector = None
        self.name = source.name
        self.node = rclpy.create_node("timing_publishers_" + uuid4().hex)
        base = f"{namespace}/drones/{self.name}"
        self.tf = self.node.create_publisher(TFMessage, namespace + "/tf", 10)
        self.bridge = self.node.create_publisher(
            String, namespace + "/hardware_timing/bridge_frame", 100
        )
        self.pose = self.node.create_publisher(PoseStamped, base + "/estimate/pose", 1)
        self.twist = self.node.create_publisher(TwistStamped, base + "/estimate/twist", 1)
        self.lineage = self.node.create_publisher(String, base + "/estimate/provenance", 100)
        self.command = self.node.create_publisher(Float64MultiArray, base + "/command", 10)
        self.stop_event = threading.Event()
        self.boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.frame = 0
        self.corrected_stamp = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    @property
    def tf_pos(self) -> dict[str, NDArray]:
        """Read the position received over the rehearsal TF topic."""
        return {self.name: self.connector.layout([self.name])[self.name]["pos"]}

    @property
    def tf_quat(self) -> dict[str, NDArray]:
        """Read the quaternion received over the rehearsal TF topic."""
        return {self.name: self.connector.layout([self.name])[self.name]["quat"]}

    def publish_cmd(self, command: Sequence[float]) -> None:
        """Publish the wire fields onto the rehearsal command-copy topic."""
        self.command.publish(Float64MultiArray(data=list(map(float, command))))

    def _run(self):
        due = time.monotonic()
        while rclpy.ok() and not self.stop_event.is_set():
            self._frame()
            due += 0.01
            self.stop_event.wait(max(0, due - time.monotonic()))

    def _frame(self):
        now = time.monotonic_ns()
        stamp = self.node.get_clock().now()
        self.frame += 1
        self.source.hand_motion = getattr(self.connector, "hand_motion", False)
        state, _ = self.source.snapshot(self.name)
        tf = TFMessage()
        for name, pos in self.source.tf_pos.items():
            body = TransformStamped()
            body.header.frame_id = "world"
            body.header.stamp = stamp.to_msg()
            body.child_frame_id = name
            body.transform.translation = _xyz(Vector3, pos)
            body.transform.rotation = _xyzw(self.source.tf_quat[name])
            tf.transforms.append(body)
        self.bridge.publish(
            String(
                data=json.dumps(
                    dict(
                        stamp_ns=stamp.nanoseconds,
                        sequence=self.frame,
                        arrival_ns=now,
                        boot_id=self.boot,
                        stamp_source="synthetic_ros_clock",
                    )
                )
            )
        )
        self.tf.publish(tf)
        if self.frame % 5:
            self.corrected_stamp = stamp.nanoseconds
            self.corrected_state = state
        pose = PoseStamped()
        pose.header.stamp = stamp.to_msg()
        pose.header.frame_id = "world"
        pose.pose.position = _xyz(Point, self.corrected_state["pos"])
        pose.pose.orientation = _xyzw(self.corrected_state["quat"])
        self._mark("pose", stamp.nanoseconds)
        self.pose.publish(pose)
        # One missing twist leaves a late generation at the consumer, independent of pose.
        if self.frame % 4:
            twist = TwistStamped()
            twist.header.stamp = stamp.to_msg()
            twist.header.frame_id = self.name
            twist.twist.linear = _xyz(Vector3, self.corrected_state["vel"])
            twist.twist.angular = _xyz(Vector3, self.corrected_state["ang_vel"])
            self._mark("twist", stamp.nanoseconds)
            self.twist.publish(twist)

    def _mark(self, kind: str, stamp_ns: int) -> None:
        self.lineage.publish(
            String(
                data=json.dumps(
                    dict(
                        kind=kind,
                        stamp_ns=stamp_ns,
                        estimate_id=self.frame,
                        correction_stamp_ns=self.corrected_stamp,
                    )
                )
            )
        )

    def close(self) -> None:
        """Join the source thread before destroying its ROS publishers."""
        self.stop_event.set()
        self.thread.join()
        self.node.destroy_node()


class SyntheticRosEnv(FakeEnv):
    """The bench environment uses ROS messages in a run-specific topic namespace."""

    def __init__(
        self,
        config: ConfigDict,
        recorder: TraceRecorder,
        bench: bool = True,
        fail_at: int | None = None,
    ) -> None:
        """Route the fake radio bench through its own ROS publishers and subscribers."""
        if not bench:
            raise ValueError("Synthetic ROS rehearsal supports bench modes")
        super().__init__(config, recorder, bench=bench, fail_at=fail_at)
        self.namespace = "/timing_rehearsal_" + uuid4().hex
        self._recorder = recorder
        publishers = SyntheticPublishers(self._ros_connector, self.namespace)
        self.drone._ros_connector = publishers
        try:
            self._ros_connector = TimedMotionConnector(
                [self.drone_name],
                recorder,
                tf_names=[*self.track_names, self.drone_name],
                namespace=self.namespace,
            )
        except BaseException:
            self.drone.close(emergency_stop=False)
            raise
        publishers.connector = self._ros_connector
        recorder.update_manifest(synthetic_ros_namespace=self.namespace)

    def bag(self) -> RosBag:
        """Record all publishers in this rehearsal namespace."""
        return RosBag(self._recorder, self.drone_name, namespace=self.namespace)

    def close(self) -> None:
        """Close the fake radio and its source before shutting down the subscriber."""
        try:
            super().close()
        finally:
            self._ros_connector.close()
