"""Read-only checks for one supervised RTAB-Map session. No motion publishers."""
import argparse
from collections import deque
import math
import time

import numpy as np


def source_ok(publishers, listeners, mode):
    """Allow graph discovery to settle, but reject an observed competing source."""
    if not publishers:
        return mode == "start"
    names = [p.node_namespace.rstrip("/") + "/" + p.node_name for p in publishers]
    if mode == "start" or names != ["/rtabmap"]:
        raise RuntimeError(
            "当前域已有 /map 发布者 " + ", ".join(names)
            + "。不要重复启动建图。检查自己旧的 localise、mapping，以及同域其他车辆。"
        )
    return any(p.node_name == "rtabmap" and p.node_namespace == "/" for p in listeners)


def describe(grid):
    info = grid.info
    data = np.asarray(grid.data)
    if (grid.header.frame_id != "map" or not 0 < info.resolution < 1
            or not info.width or not info.height or info.width * info.height != data.size
            or not all(math.isfinite(v) for v in [info.origin.position.x, info.origin.position.y])):
        raise RuntimeError("地图坐标系、大小或原点异常。先保持停车，检查建图窗口。")
    free, walls = int((data == 0).sum()), int((data == 100).sum())
    if not free or not walls:
        return None
    return (f"{info.width} × {info.height} 格，每格 {info.resolution:g} m，"
            f"空地 {free} 格，墙 {walls} 格。请看 RViz 确认实际覆盖范围。")


def check(node, robot, mode):
    import rclpy
    from nav_msgs.msg import OccupancyGrid
    from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import LaserScan
    from tf2_ros import Buffer, TransformListener, TransformException

    scan_topic = f"/{robot}/scan"
    grids, scans = deque(maxlen=1), deque(maxlen=24)
    if mode != "start":
        node.create_subscription(OccupancyGrid, "/map", grids.append,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    if mode == "live":
        buffer = Buffer()
        listener = TransformListener(buffer, node)  # Keep its subscriptions alive.
        node.create_subscription(LaserScan, scan_topic, scans.append, qos_profile_sensor_data)

    begin = time.monotonic()
    reason = "未见 /map。保持 B 的 mapping 运行，确认域号和路由。"
    while rclpy.ok() and time.monotonic() - begin < 10.0:
        rclpy.spin_once(node, timeout_sec=.1)
        pubs = node.get_publishers_info_by_topic("/map")
        listeners = node.get_subscriptions_info_by_topic(scan_topic)
        match = source_ok(pubs, listeners, mode)
        if mode == "start":
            if time.monotonic() - begin >= 2.0:
                print("未发现已有 /map 发布者。")
                return
            continue
        if not match:
            reason = f"未确认唯一的 /rtabmap 订阅 {scan_topic} 并发布 /map。检查 B 终端和场次。"
            continue
        summary = describe(grids[-1]) if grids else None
        if not summary:
            reason = "尚未读到同时有空地和墙的 /map。保持停车，检查 RTAB-Map 与雷达。"
            continue
        if time.monotonic() - begin < 1.5:
            continue
        if mode == "live":
            reason = f"等待连续新雷达和 map 到 {robot}/base_scan 的同步 TF。检查 B 终端和路由。"
            now = node.get_clock().now().nanoseconds
            pose = None
            newest = None
            for scan in reversed(scans):
                stamp = Time.from_msg(scan.header.stamp)
                if (scan.header.frame_id != robot + "/base_scan" or not scan.ranges
                        or not 0 <= now - stamp.nanoseconds < 2e9
                        or not buffer.can_transform("map", scan.header.frame_id, stamp)):
                    continue
                if newest is None:
                    newest = stamp
                elif stamp.nanoseconds < newest.nanoseconds:
                    try:
                        pose = buffer.lookup_transform("map", robot + "/base_footprint", newest).transform
                    except TransformException:
                        pass
                    break
            if pose is None:
                continue
            pos, q = pose.translation, pose.rotation
            yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
            if not all(math.isfinite(v) for v in (pos.x, pos.y, yaw)):
                raise RuntimeError("地图中的位置或朝向无效，先停车核查 TF。")
            print(f"雷达与地图 TF 匹配。车体估计 x={pos.x:.2f} m，y={pos.y:.2f} m，"
                  f"朝向 {math.degrees(yaw):.1f}°。仅供核对。")
        print(f"PASS: {scan_topic} → /rtabmap → /map。{summary}")
        return
    raise RuntimeError(reason)


def main():
    import rclpy
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("start", "live", "save"))
    parser.add_argument("robot")
    args = parser.parse_args()
    rclpy.init(args=[])
    node = rclpy.create_node("field_survey_check")
    try:
        check(node, args.robot, args.mode)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        raise SystemExit(f"STOP: {exc}") from None
