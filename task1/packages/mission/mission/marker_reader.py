"""Read fresh, consistent ArUco observations from the vision topic."""

import json
import math
import os
import time


def observation_time_ns(observation):
    """Allow the camera stamp to lead the publisher's /clock by up to 0.5 seconds."""
    now = observation.get("clock_now_ns")
    if type(now) is not int or now <= 0:
        return None

    stamp = observation.get("source_stamp_ns")
    if (observation.get("status") in ("LIVE", "NO_MARKER") and type(stamp) is int
            and 0 < stamp - now <= 500_000_000):
        return stamp

    return now


def _fresh(observation, max_age_s):
    stamp = observation.get("source_stamp_ns")
    now = observation.get("clock_now_ns")
    age = observation.get("received_age_s")

    return (observation.get("status") in ("LIVE", "NO_MARKER")
            and type(stamp) is int and type(now) is int
            and 0 < stamp <= now and now - stamp <= max_age_s * 1e9
            and type(age) in (int, float) and 0 <= age <= max_age_s)


def _confirmed_marker(observations, after_ns, required_frames, max_age_s, *,
                      expected=None, evidence=None):
    if evidence is not None:
        evidence.clear()
    if after_ns <= 0:
        return None

    last_stamp = after_ns
    marker, stamps = None, []
    for observation in observations:
        stamp = observation.get("source_stamp_ns")
        live = observation.get("status") == "LIVE"
        if live and type(stamp) is int and stamp <= last_stamp:
            continue

        ids, labels = observation.get("ids"), observation.get("labels")
        if not (live and _fresh(observation, max_age_s)
                and isinstance(ids, list) and len(ids) == 1 and type(ids[0]) is int
                and ids[0] >= 0 and isinstance(labels, list) and len(labels) == 1
                and isinstance(labels[0], str) and labels[0].strip()
                and (expected is None or expected.get(ids[0]) == labels[0])):
            marker, stamps = None, []
            continue

        if stamp - last_stamp > max_age_s * 1e9:
            stamps.clear()
        last_stamp = stamp
        seen = ids[0], labels[0]
        if seen != marker:
            stamps.clear()
        stamps.append(stamp)
        marker = seen
        if len(stamps) >= required_frames:
            if evidence is not None:
                evidence.extend(stamps)
            return seen[0], seen[1], stamp

    return None


class MarkerReader:
    """Read from the running ArUco node. Call from the mission loop after a stop."""

    def __init__(self, node, robot_name, settings=None, expected=None):
        from rclpy.qos import QoSProfile, ReliabilityPolicy  # rusty-linter: ignore
        from std_msgs.msg import String  # rusty-linter: ignore

        settings = settings or {}
        self._required_frames = settings.get("consistent_frames", 3)
        self._max_age_s = settings.get("max_image_age_s", 1.0)
        self._timeout_s = settings.get("window_seconds", 10.0)
        if (type(self._required_frames) is not int or self._required_frames < 1
                or not math.isfinite(self._max_age_s) or self._max_age_s <= 0
                or not math.isfinite(self._timeout_s) or self._timeout_s <= 0):
            raise ValueError("Marker frame count, age limit and timeout must be positive")

        self._node = node
        self._expected = expected
        self.stamps = []
        self.monitor = None
        self._clock = "ros_sim" if node.get_parameter("use_sim_time").value else "ros_system"
        self._latest = None
        self._subscription = node.create_subscription(
            String, f"/{robot_name}/vision/observations", self._receive,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))

    def _receive(self, message):
        try:
            observation = json.loads(message.data)
        except ValueError as error:
            self._node.get_logger().warning(f"Unusable camera evidence: {error}")

            return

        if isinstance(observation, dict) and observation.get("clock") == self._clock:
            camera_now = observation_time_ns(observation)
            local_now = self._node.get_clock().now().nanoseconds
            if camera_now is not None and 0 < local_now and camera_now - local_now <= 500_000_000:
                observation["clock_now_ns"] = max(
                    camera_now, local_now)
                self._latest = observation

    def _observations(self, timeout_s):
        import rclpy  # rusty-linter: ignore

        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Camera timeout must be positive and finite")

        deadline = time.monotonic() + timeout_s
        previous = self._latest
        while rclpy.ok() and (remaining := deadline - time.monotonic()) > 0:
            rclpy.spin_once(self._node, timeout_sec=min(0.10, remaining))
            if self.monitor is not None:
                self.monitor()
            if self._latest is not previous:
                previous = self._latest
                yield previous

    def wait_for_camera(self, timeout_s=60.0):
        topic = self._subscription.topic_name
        session = os.environ.get("FIELD_SESSION") if self._clock == "ros_system" else None
        if session:
            # The field workflow already requires the camera window. Match
            # B1's bounded wait and reject a single last frame from a lost link.
            timeout_s = min(timeout_s, 10.)
            self._node.get_logger().info(
                f"等待相机连续新帧（最多 {timeout_s:g} 秒）。保留 C 窗口的 python3 field.py {session} rviz，"
                "勾选 CameraStream 和 Enable ArUco，起点不必看到标记。")
        self._node.get_logger().info(f"Waiting for fresh frames on {topic}")
        first = None
        for frame in self._observations(timeout_s):
            if not _fresh(frame, self._max_age_s):
                continue
            stamp = frame["source_stamp_ns"]
            if not session or (first is not None and 0 < stamp-first <= self._max_age_s*1e9):
                return
            first = stamp if first is None else max(stamp,first)
        if session:
            if self._node.count_publishers(topic) == 0:
                raise TimeoutError(
                    f"{topic} 没有发布者。先在 C 窗口运行 python3 field.py {session} rviz，"
                    "检查 CameraStream 和 Enable ArUco。保持停车，重新预览。")
            raise TimeoutError(
                f"{topic} 缺少时间戳连续推进的新帧。保持停车，执行 python3 field.py {session} camera，"
                "检查画面、时钟和链路，恢复后重新预览。")
        raise TimeoutError(f"No fresh frames on {topic} after {timeout_s:g}s. Check RViz CameraStream, its video topic and Enable ArUco.")

    def read_marker(self, timeout_s: float | None = None) -> tuple[int, str, int] | None:
        """Return (ID, label, source stamp in ns) from new frames, or None on timeout."""
        timeout_s = self._timeout_s if timeout_s is None else timeout_s
        self.stamps.clear()
        camera_now = self._latest["clock_now_ns"] if self._latest is not None else 0
        after_ns = max(self._node.get_clock().now().nanoseconds, camera_now)
        # With the robot clock ahead of the laptop, delayed frames from the
        # approach can look new. Compare against the wheels on the same robot.
        field = getattr(self._node, "field", None)
        if self._clock == "ros_system" and field is not None:
            after_ns = max(after_ns, field.latest.get("odom", (0., 0))[1])
        observations = self._observations(timeout_s)
        if after_ns <= 0:
            first = next(observations, None)
            if first is None:
                return None

            after_ns = first["clock_now_ns"]

        return _confirmed_marker(
            observations, after_ns, self._required_frames, self._max_age_s,
            expected=self._expected, evidence=self.stamps)
