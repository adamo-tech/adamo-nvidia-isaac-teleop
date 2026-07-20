#!/usr/bin/env python3
"""Republish canonical Isaac controller frames from Adamo as OpenArm ROS inputs."""

from __future__ import annotations

import argparse
import os

import adamo
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool

from adamo_isaac_teleop.device import DeviceSource


class AdamoRosBridge(Node):
    """The complete robot-side seam: Adamo controller value -> standard ROS topics."""

    def __init__(self, robot: str, api_key: str) -> None:
        super().__init__("adamo_isaac_controller_bridge")
        self._session = adamo.connect(api_key=api_key, protocol="quic", mtls=True)
        self._source = DeviceSource(f"{robot}-isaac", self._session)
        self._last_timestamp = {"left": 0.0, "right": 0.0}
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self._pose_publishers = {
            side: self.create_publisher(PoseStamped, f"/vr/{side}_controller/pose", qos)
            for side in ("left", "right")
        }
        self._gripper_publishers = {
            side: self.create_publisher(Bool, f"/vr/{side}_controller/gripper", qos)
            for side in ("left", "right")
        }
        self.create_timer(0.01, self._publish_latest)
        self.get_logger().info(f"Adamo {robot}-isaac -> /vr/* controller topics")

    def _publish_latest(self) -> None:
        for side in ("left", "right"):
            controller = self._source.controller(side)
            if (
                controller is None
                or not controller.grip_valid
                or controller.t <= self._last_timestamp[side]
            ):
                continue
            self._last_timestamp[side] = controller.t
            pose = PoseStamped()
            pose.header.stamp = self.get_clock().now().to_msg()
            pose.header.frame_id = "openxr"
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = (
                float(value) for value in controller.grip_position
            )
            (
                pose.pose.orientation.x,
                pose.pose.orientation.y,
                pose.pose.orientation.z,
                pose.pose.orientation.w,
            ) = (float(value) for value in controller.grip_orientation)
            self._pose_publishers[side].publish(pose)
            gripper = Bool()
            gripper.data = controller.buttons.get("trigger_value", 0.0) >= 0.5
            self._gripper_publishers[side].publish(gripper)

    def destroy_node(self) -> None:
        self._source.close()
        self._session.close()
        super().destroy_node()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", nargs="?", default="orin")
    args = parser.parse_args()
    api_key = os.environ.get("ADAMO_API_KEY")
    if not api_key:
        raise SystemExit("set ADAMO_API_KEY")
    rclpy.init()
    node = AdamoRosBridge(args.robot, api_key)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
