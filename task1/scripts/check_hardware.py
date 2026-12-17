"""Bounded, read-only check of a demonstrator-started Humble TurtleBot."""

import math
import os
import re
import sys
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener


def time_note(scan_ns, odom_ns):
    """Timestamp minus receipt time. Transport and scheduling affect this too."""
    text = (f"消息时间戳减接收时间  雷达 {scan_ns/1e6:+.0f} ms，"
            f"里程计 {odom_ns/1e6:+.0f} ms。")
    if max(abs(scan_ns), abs(odom_ns)) >= 500_000_000:
        return text + "相差至少半秒。先核对两端时钟和网络，连通不代表时间可用。"
    if odom_ns < -100_000_000:
        return text + "里程计这帧偏晚到。若持续如此，检查底盘 TF、网络和校时。"
    return text


def main():
    if len(sys.argv) != 2 or not re.fullmatch(r"tb_[A-Za-z0-9_]+", sys.argv[1]):
        print("robot_name must be tb_<NAME> (e.g. tb_ada)", file=sys.stderr)

        return 2

    name = sys.argv[1]
    rclpy.init()
    node = Node("lab6_hardware_check")
    seen = {"scan": None, "odom": None}
    last = {}
    def receive(key, msg):
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        if stamp > last.get(key,(0,0))[0]:
            seen[key] = msg
            last[key] = (stamp, time.monotonic(), stamp-node.get_clock().now().nanoseconds)
    def live(key):
        return key in last and time.monotonic()-last[key][1] <= .5
    def has_driver():
        subscribers = node.get_subscriptions_info_by_topic(f"/{name}/cmd_vel")
        return any(endpoint.topic_type=="geometry_msgs/msg/Twist" for endpoint in subscribers)
    node.create_subscription(
        LaserScan,
        f"/{name}/scan",
        lambda msg: receive("scan", msg),
        qos_profile_sensor_data,
    )
    node.create_subscription(
        Odometry,
        f"/{name}/odom",
        lambda msg: receive("odom", msg),
        qos_profile_sensor_data,
    )
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    # stop waiting when a sensor or transform is missing
    deadline = time.monotonic() + 12
    try:
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if live("scan") and live("odom"):
                scan, odom = seen["scan"], seen["odom"]
                ready = scan.ranges and all(
                    math.isfinite(v)
                    for v in (odom.pose.pose.position.x, odom.pose.pose.position.y)
                )
                if (
                    ready
                    and buffer.can_transform(odom.header.frame_id, odom.child_frame_id, Time())
                    and buffer.can_transform(odom.child_frame_id, scan.header.frame_id, Time())
                    # Endpoint discovery can lag the first laser and TF packet.
                    # Wait within the same deadline, never publish a probe.
                    and has_driver()
                ):
                    break

        problems = []
        scan, odom = seen["scan"], seen["odom"]
        if not live("scan") or not scan.ranges:
            problems.append(f"no live LaserScan on /{name}/scan")

        if not live("odom"):
            problems.append(f"no live Odometry on /{name}/odom")
        elif not all(
            math.isfinite(v) for v in (odom.pose.pose.position.x, odom.pose.pose.position.y)
        ):
            problems.append("odometry position is not finite")

        if scan and odom:
            if not buffer.can_transform(odom.header.frame_id, odom.child_frame_id, Time()):
                problems.append(f"missing TF {odom.header.frame_id} -> {odom.child_frame_id}")

            if not buffer.can_transform(odom.child_frame_id, scan.header.frame_id, Time()):
                problems.append(f"missing TF {odom.child_frame_id} -> {scan.header.frame_id}")

        if not has_driver():
            problems.append(f"/{name}/cmd_vel has no Humble geometry_msgs/msg/Twist subscriber")

        if problems:
            print("Hardware check failed: " + "; ".join(problems), file=sys.stderr)

            return 1

        print(f"Ready: /{name}/scan, /{name}/odom, TF and Twist.")
        if os.getenv("USE_SIM_TIME") == "false":
            # Show the existing samples. No extra subscription or wait.
            print(time_note(last["scan"][2], last["odom"][2]))

        return 0
    finally:
        del listener
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
