"""Connect the same motion checks to CBS, stop-and-wait and progress release."""

import math
import os
import time
from collections import deque

from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from geometry_msgs.msg import PoseWithCovarianceStamped
from sensor_msgs.msg import LaserScan
from tf2_ros import TransformException

from scripts.feedback import MotionWatch, ScanMotion, WallFit
from scripts.passing import KEYS, PEER


class SwapFeedback:
    def __init__(self, node, grid):
        self.node = node
        self.walls = WallFit(grid)
        self.tracking = (self.walls.tracking_guards(KEYS)
                         if node.field_limits and (node.using_sim_time or os.environ.get("FIELD_SESSION")) else {})
        self.guards = {k: MotionWatch(k) for k in KEYS}
        self.scans = {k: deque(maxlen=8) for k in KEYS}
        yaw_limit = node.trial.info["details"].get("scan_motion")
        self.pairs = {k: ScanMotion(yaw_limit) for k in KEYS} if yaw_limit else {}
        self.armed = False
        self.reset = None
        node.max_feedback_age = 0.45
        node.check_period = 0.045
        for k, name in node.robot_names.items():
            if node.field_limits:
                def reset(_msg, robot=name):
                    self.reset = robot
                node.create_subscription(PoseWithCovarianceStamped, f"/{name}/initialpose", reset, 1)
            def receive(msg, key=k, frame=f"{name}/base_scan"):
                if msg.header.frame_id == frame and msg.ranges:
                    stamp = Time.from_msg(msg.header.stamp)
                    queue = self.scans[key]
                    if stamp.nanoseconds > 0 and (not queue or stamp.nanoseconds > queue[-1][1].nanoseconds):
                        queue.append((time.monotonic(), stamp, msg))

            node.create_subscription(LaserScan, f"/{name}/scan", receive, qos_profile_sensor_data)

    def good(self):
        return (all(w.ready for w in self.guards.values())
                and all(g.good >= 2 and not g.failure for g in self.tracking.values())
                and not any(p.bad for p in self.pairs.values()))

    def inspect(self, positions):
        """Match beams to sensor TF at exposure, not to the latest robot pose."""
        node = self.node
        if self.reset:
            raise RuntimeError(f"{self.reset} 的初始定位已更新。确认双车停稳，重新核对起点和路线")
        wall, now = time.monotonic(), node.get_clock().now().nanoseconds
        for k, guard in self.guards.items():
            samples = self.scans[k]
            if not samples:
                if self.armed:
                    raise RuntimeError(f"{k}: no scan")
                continue
            _, _, odom_stamp, _, wheel = node.odometry[k]
            guard.motion(odom_stamp, positions[k], wheel)
            # The latest scan may be newer than buffered TF. Look back up to
            # half a second, without ever scoring the same observation twice.
            for _, stamp, msg in reversed(samples):
                if stamp.nanoseconds <= guard.last_scan or now - stamp.nanoseconds > 500_000_000:
                    break
                try:
                    t = node.buffer.lookup_transform("map", msg.header.frame_id, stamp).transform
                except TransformException:
                    continue
                q = t.rotation
                yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))
                if node.field_limits:
                    guard.heading(stamp.nanoseconds, yaw)
                pose = (t.translation.x, t.translation.y, yaw)
                tracker = self.tracking.get(k)
                n, score = self.walls.score(msg, pose, positions[PEER[k]],
                                            tracker=tracker, stamp_ns=stamp.nanoseconds)
                if tracker and tracker.failure:
                    raise RuntimeError(f"{k}: {tracker.failure}。双车停稳后退出 nav，重新定位和规划")
                if node.fault is not None:
                    n, score = node.fault.score(k, n, score)
                pair = (self.pairs[k].measure(stamp.nanoseconds, msg, pose, positions[PEER[k]])
                        if self.pairs else None)
                node.trial.feedback(node.clock_ns(), k, (now - stamp.nanoseconds) / 1e9,
                                    (now - odom_stamp) / 1e9, n, score, guard.disagreement, pair)
                guard.scan(stamp.nanoseconds, n, score)
                if pair and self.pairs[k].bad >= 2:
                    raise RuntimeError(f"{k}: scan motion disagrees with TF in two successive pairs "
                                       f"({pair[1]:.3f} m, {pair[2]:.3f} rad)")
                break
            if self.armed:
                guard.check_age(now, wall, samples[-1][0], samples[-1][1].nanoseconds)

    def preflight(self):
        def ready():
            pos = self.node.positions()
            if pos is None or not self.node.fresh_odometry():
                return False
            self.inspect(pos)
            return self.good()
        self.node.wait(ready, 10, "two fresh scans agreeing with the approved map for each robot")
        self.armed = True
        self.inspect(self.node.positions())
        self.node.get_logger().info("Laser/map fit: " + ", ".join(
            f"{k} {w.fit:.0%}" for k, w in self.guards.items()))
