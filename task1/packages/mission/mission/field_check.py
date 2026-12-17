"""Live Lab 7 supervision and a small, per-attempt evidence file."""

import json
import math
import os
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import TransformException


def start_error(recorded, measured, position_limit, heading_limit):
    """Use the same metre/radian checks for read-only previews and dispatch."""
    distance = math.dist(recorded[:2], measured[:2])
    angle = math.remainder(measured[2]-recorded[2], math.tau)
    if not math.isfinite(distance + angle):
        raise ValueError("起点坐标或角度无效")
    return dict(distance_m=distance, yaw_rad=angle,
                position_limit_m=position_limit, heading_limit_rad=heading_limit,
                ok=distance <= position_limit and abs(angle) <= heading_limit)


def describe_start(delta):
    return (f"相对记录的 A 偏 {delta['distance_m']*100:.1f} cm，"
            f"朝向差 {math.degrees(delta['yaw_rad']):+.1f}°"
            f"（上限 {delta['position_limit_m']*100:g} cm、"
            f"{math.degrees(delta['heading_limit_rad']):.1f}°）")


def _read_parameters(node, service, names, seconds):
    """One fresh client retry only for an unanswered, read-only request."""
    from rcl_interfaces.srv import GetParameters
    for attempt in range(2):
        client = node.create_client(GetParameters, service)
        try:
            if not client.wait_for_service(timeout_sec=seconds):
                if not attempt:
                    print(f"{service} 暂未发现，只重试发现一次。", flush=True)
                continue
            future = client.call_async(GetParameters.Request(names=names))
            rclpy.spin_until_future_complete(node, future, timeout_sec=seconds)
            if future.done() and not future.exception():
                return future.result().values
            if not future.done():
                future.cancel()
            if not attempt:
                print(f"{service} 暂无回复，只重试读取一次。", flush=True)
        finally:
            node.destroy_client(client)
    return None


def planner_route(node):
    """Read the planner actually loaded by Nav2, independent of this shell."""
    check_angle = bool(os.getenv("FIELD_SESSION") and os.getenv("LAB7_ROUTE")=="corridor")
    names = ["exercise_file","angled_corridor"] if check_angle else ["exercise_file"]
    values = _read_parameters(node, "/student_planner/get_parameters", names, 2.)
    if values is None:
        return None
    if check_angle and (len(values)!=2 or values[1].type!=1 or
                        values[1].bool_value!=(os.getenv("LAB7_ANGLED_CORRIDOR")=="1")):
        raise RuntimeError("nav 终端使用了不同版本或不同的斜向设置。先停稳，关闭旧 nav，用本场重开")
    if values:
        source = Path(values[0].string_value).name
        return {"planner.py":"shortest", "clearance_planner.py":"clearance",
                "corridor_planner.py":"corridor"}.get(source)
    return None


def verify_controller(node, robot, expected_speed):
    """Read the active stack, even if an old terminal started Nav2."""
    names = ["FollowPath.desired_linear_vel","odom_topic","use_sim_time"]
    v = _read_parameters(node, "/controller_server/get_parameters", names, 3.)
    if v is None or len(v)!=3:
        raise RuntimeError("Nav2 控制器未回复。确认本轮 nav 终端已显示 Managed nodes are active，再试预览")
    if (v[0].type==3 and v[1].type==4 and v[2].type==1
            and math.isclose(v[0].double_value,expected_speed,abs_tol=1e-6)
            and v[1].string_value==f"/{robot}/odom" and not v[2].bool_value):
        print(f"PASS: Nav2 REAL /{robot}/odom {expected_speed:g} m/s",flush=True)
        return
    raise RuntimeError(f"本场需要 /{robot}/odom、{expected_speed:g} m/s、实时时钟。"
                       f"Nav2 返回 {v[1].string_value}、{v[0].double_value:g} m/s、"
                       f"use_sim_time={v[2].bool_value}。先停稳，只重启本场 nav")


class FieldCheck:
    def __init__(self, node):
        self.node = node
        self.name = node.base_frame.split("/")[0]
        self.latest = {}
        self.still_since = None
        self.last_pose = None
        self.started = None
        self.file = None
        self.data = {}
        self.reset_seen = False
        self.wall_guard = None
        self.drive_late_since = None
        self.scan_buffer = deque(maxlen=8)
        self.last_heading = None
        node.create_subscription(Odometry, f"/{self.name}/odom", self.odom, qos_profile_sensor_data)
        node.create_subscription(LaserScan, f"/{self.name}/scan", self.scan, qos_profile_sensor_data)

    def watch_resets(self):
        """A new RViz initial pose invalidates an in-flight route. Never publish one."""
        from geometry_msgs.msg import PoseWithCovarianceStamped
        def reset(_msg):
            self.reset_seen = True
        self.node.create_subscription(PoseWithCovarianceStamped, f"/{self.name}/initialpose", reset, 1)
        if ((os.environ.get("FIELD_SESSION") and os.getenv("USE_SIM_TIME") == "false")
                or (os.getenv("LAB7_ARENA_SIM") == "1" and os.getenv("USE_SIM_TIME")=="true")):
            from field_map import read_map, occupancy
            from global_localisation import Atlas, TrackingGuard
            info, image, _ = read_map(os.environ["MAP"])
            self.wall_guard = TrackingGuard(Atlas(info, occupancy(info, image)))

    def update(self, tag, msg):
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        if stamp <= self.latest.get(tag, (0, 0))[1]:
            return False
        self.latest[tag] = (time.monotonic(), stamp)
        return True

    def odom(self, msg):
        v = msg.twist.twist
        speed = math.hypot(v.linear.x, v.linear.y)
        turn = abs(v.angular.z)
        previous = self.latest.get("odom")
        if msg.header.frame_id != f"{self.name}/odom" or msg.child_frame_id != self.node.base_frame:
            return
        if not math.isfinite(speed + turn):
            self.still_since = None
            return
        if not self.update("odom", msg):
            return
        received, stamp = self.latest["odom"]
        if speed > .02 or turn > .05:
            self.still_since = None
        elif (self.still_since is None or previous is None
              or stamp - previous[1] > 250_000_000 or received - previous[0] > .25):
            self.still_since = stamp

    def scan(self, msg):
        # In the walled arena a packet of only NaNs/infinities cannot verify a view.
        if (msg.header.frame_id == f"{self.name}/base_scan"
                and any(math.isfinite(x) and 0. < x and msg.range_min <= x <= msg.range_max
                        for x in msg.ranges)):
            if self.update("scan", msg) and self.wall_guard is not None:
                self.scan_buffer.append(msg)

    def check_walls(self, now):
        from scan_fit import project
        guard = self.wall_guard
        for msg in reversed(self.scan_buffer):
            when = Time.from_msg(msg.header.stamp)
            if when.nanoseconds <= guard.last or now - when.nanoseconds > 500_000_000:
                break
            try:
                tf = self.node.tf_buffer.lookup_transform("map", msg.header.frame_id, when).transform
            except TransformException:
                continue
            guard.observe(when.nanoseconds, project(msg, tf), [tf.translation.x, tf.translation.y])
            self.data["localisation"] = guard.report
            break
        guard.check(now)

    def stopped(self):
        return (self.still_since is not None
                and self.latest["odom"][1] - self.still_since >= 150_000_000)

    def check_drive_time(self, now, map_stamp):
        """Humble's collision monitor needs odom -> base at *now* for scan reprojection.

        Its TF wait is 100 ms. Only investigate a lagging chain, tolerate isolated
        gaps and queued callbacks, and do not treat an AMCL delay as wheel TF lag.
        """
        budget = 100_000_000
        if now - map_stamp > budget:
            try:
                drive = self.node.tf_buffer.lookup_transform(f"{self.name}/odom", self.node.base_frame, Time())
            except TransformException:
                # The normal map/feedback check handles an absent chain.
                return
            lag = now - Time.from_msg(drive.header.stamp).nanoseconds
            if lag > budget:
                if self.drive_late_since is None:
                    self.drive_late_since = time.monotonic()
                elif time.monotonic() - self.drive_late_since >= .35:
                    self.data["drive_tf_lag_s"] = round(lag/1e9, 4)
                    raise RuntimeError(f"底盘 TF 持续落后，当前约 {lag/1e6:.0f} ms。"
                                       "Nav2 碰撞监测只等 100 ms。停稳后核对两端时间和网络，再试 start，保留采点")
                return
        self.drive_late_since = None

    def observe_stop(self, timeout=3.):
        """Look for NEW wheel samples after cancellation, independent of AMCL."""
        cutoff = max(self.node.get_clock().now().nanoseconds, self.latest.get("odom", (0, 0))[1])
        self.still_since = None
        stopped_samples = deque(maxlen=12)
        deadline = time.monotonic() + timeout
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=.05)
            if self.still_since is not None and self.still_since <= cutoff:
                self.still_since = None
            if not self.stopped():
                stopped_samples.clear()
                continue
            # An advancing robot clock can lead the laptop. Keep the actual
            # post-cancel stops until they enter the original 250 ms window.
            received, stamp = self.latest["odom"]
            now = self.node.get_clock().now().nanoseconds
            if not stopped_samples or stamp > stopped_samples[-1][1]:
                stopped_samples.append((received, stamp))
            local = time.monotonic()
            if stamp - now <= 500_000_000 and any(
                    self.still_since <= t and local-r <= .25 and abs(now-t) <= 250_000_000
                    for r,t in stopped_samples):
                return True
        return False

    def begin_record(self):
        mode = "SIM" if self.node.get_parameter("use_sim_time").value else "REAL"
        dt = datetime.now(timezone.utc)
        folder = Path("logs/missions")
        folder.mkdir(exist_ok=True, parents=True)
        self.file = folder / f"{mode}_{dt:%Y%m%d_%H%M%S_%f}.json"
        self.started = time.monotonic()
        # Save the requested treatment *before* camera or route preflight.
        # An early stop has no activated scout plan yet, but still counts.
        requested = {"123": "ordered", "1": "scout"}.get(os.getenv("LAB7_SCOUT"), "survey")
        self.data = dict(mode=mode, robot=self.name, started_utc=dt.isoformat(timespec="seconds"),
                         requested_view_policy=requested,
                         target=self.node.target_fruit, signs=[], arrivals=[], track=[], success=False,
                         reason="incomplete", duration_s=None)
        if mode == "SIM" and os.environ.get("LAB7_FILM") == "1":
            self.data["video_origin_monotonic"] = self.started
        context = getattr(self.node, "mission_context", None)
        if isinstance(context, dict):
            self.data.update(start_pose=context["start"], survey=context["survey"])
        self.save()
        self.node.get_logger().info(f"Evidence file {self.file}")

    def camera_unavailable(self, reason):
        # Keep an attempt that never passed camera preflight in the denominator.
        self.begin_record()
        self.data.update(phase="camera_preflight", reason=reason, chosen=None,
                         time_basis="no mission dispatched")
        self.save()

    def start(self):
        self.begin_record()
        if self.data["mode"] == "REAL":
            self.data["planner_route"] = planner_route(self.node) or "unverified"
            if os.environ.get("FIELD_SESSION"):
                if self.data["planner_route"]=="unverified":
                    raise RuntimeError("未读到当前 A*。确认 E 的 nav 已激活、域和路由一致，停车后重新预览")
                if self.data["planner_route"]!=os.environ["LAB7_ROUTE"]:
                    raise RuntimeError(f"当前 A* 为 {self.data['planner_route']}，本轮要求 {os.environ['LAB7_ROUTE']}。"
                                       "停稳后重开本场导航终端")
                verify_controller(self.node,self.name,float(os.environ["REAL_SPEED"]))
            if self.data["planner_route"] == "unverified":
                self.node.get_logger().warning("Could not read active A* method. Keep the Nav2 log.")
            else:
                self.node.get_logger().info("Active Nav2 planner: " + self.data["planner_route"])
        self.save()
        self.await_still()
        if self.data["mode"] == "REAL":
            self.verify_start(self.data["start_pose"])

    def verify_start(self, start):
        x, y, yaw = self.check()
        self.data["measured_start"] = [x, y, yaw]
        delta = start_error(start, self.data["measured_start"], self.node.position_tolerance_m,
                            self.node.heading_tolerance_rad)
        self.data["start_error"] = delta
        if not self.stopped() or not delta["ok"]:
            raise RuntimeError("Start A mismatch. " + describe_start(delta) +
                               "。未发车。确认停稳并核对实车所在位置和车头，校准定位后重新预览")
        print("PASS: " + describe_start(delta), flush=True)

    def await_still(self, *, fresh=False):
        if self.started is None:
            # A read-only survey has no mission file or assigned target.
            self.started = time.monotonic()
            self.data = {"track": []}
        end = time.monotonic() + 8.
        error = "no stationary pose"
        baseline = {k:self.latest.get(k,(0,0))[1] for k in ("scan","odom")}
        if fresh:
            self.still_since = None
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=.05)
            try:
                self.check()
                if self.wall_guard is not None:
                    self.wall_guard.check(self.node.get_clock().now().nanoseconds, before_start=True)
            except RuntimeError as exc:
                if self.reset_seen or (self.wall_guard is not None and self.wall_guard.failure):
                    raise
                error = str(exc)
                continue
            if fresh and not all(self.latest[k][1] > stamp for k,stamp in baseline.items()):
                continue
            if self.stopped():
                self.data.pop("last_stale_pose_ages_s", None)
                return
            error = "robot moving at mission start"
        raise RuntimeError(f"Preflight failed: {error}")

    def seconds(self):
        return round(time.monotonic() - self.started, 3)

    def save(self):
        if self.file is not None:
            temp = self.file.with_suffix(".tmp")
            temp.write_text(json.dumps(self.data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(self.file)
            self.display_sample()

    def display_sample(self):
        if getattr(self,"file",None) is None or not os.environ.get("FIELD_SESSION"):
            return
        try:
            from field_signal import send
            send(self.file, self.data)
        except Exception:
            # The display is optional. Missing listeners, full buffers or a
            # broken UI must never delay or cancel a control/stop command.
            pass

    def check(self, view=None):
        if self.reset_seen:
            raise RuntimeError("检测到新的初始定位。请确认车辆已停，检查 RViz 并重新预览")
        now = self.node.get_clock().now().nanoseconds
        local = time.monotonic()
        for sensor in ("scan", "odom"):
            received, stamp = self.latest.get(sensor, (0., 0))
            if not stamp or local - received > .5 or abs(stamp - now) > 500_000_000:
                # Preserve the original readings before cancellation and the
                # subsequent wheel-stop observation receive further samples.
                self.data["feedback_failure"] = {
                    "sensor": sensor,
                    "age_s": {k: round((now-t)/1e9,4) for k,(_,t) in self.latest.items()},
                    "silence_s": {k: round(local-r,4) for k,(r,_) in self.latest.items()},
                }
                detail = (f"距接收 {local-received:.2f} s，消息时间差 {(now-stamp)/1e9:+.2f} s"
                          if stamp else "没有有效样本")
                raise RuntimeError(f"Lost fresh {sensor} feedback（{detail}）")
        try:
            tf = self.node.tf_buffer.lookup_transform("map", self.node.base_frame, Time())
        except TransformException as error:
            raise RuntimeError("Missing map TF") from error
        stamp = Time.from_msg(tf.header.stamp).nanoseconds
        t, q = tf.transform.translation, tf.transform.rotation
        yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y**2 + q.z**2))
        x, y = t.x, t.y
        if not (stamp and abs(stamp - now) <= 500_000_000 and all(map(math.isfinite, (x, y, yaw)))):
            # Retain per-link ages for diagnosis. A cancellation is still required.
            ages = {k: round((now-t)/1e9, 4) for k, (_, t) in self.latest.items()}
            for parent, child in (("map", f"{self.name}/odom"),
                                  (f"{self.name}/odom", self.node.base_frame)):
                try:
                    tr = self.node.tf_buffer.lookup_transform(parent, child, Time())
                    ns = Time.from_msg(tr.header.stamp).nanoseconds
                    ages[f"{parent}->{child}"] = round((now-ns)/1e9, 4)
                except TransformException:
                    ages[f"{parent}->{child}"] = None
            self.data["last_stale_pose_ages_s"] = ages
            raise RuntimeError("Stale or invalid map pose")
        if self.last_pose is not None:
            last, old_x, old_y = self.last_pose
            dt = (stamp - last) / 1e9
            if dt < 0 or math.hypot(x - old_x, y - old_y) > .12 + .35 * dt:
                raise RuntimeError("Map pose jump; verify localisation")
            if (self.wall_guard is not None and self.last_heading is not None and
                    abs(math.remainder(yaw-self.last_heading, math.tau)) > .22 + 1.2*dt):
                raise RuntimeError("地图朝向突变。确认停车后退出 nav，重新 locate 和预览")
        if self.wall_guard is not None:
            if os.getenv("USE_SIM_TIME") == "false":
                self.check_drive_time(now, stamp)
            self.check_walls(now)
        self.last_heading = yaw
        self.last_pose = (stamp, x, y)
        track = self.data["track"]
        if not track or self.seconds() - track[-1][0] >= .2:
            track.append([self.seconds(), round(x, 4), round(y, 4), round(yaw, 4)])
            self.display_sample()
        if view is not None:
            if (not self.stopped() or math.hypot(x - view[0], y - view[1]) > self.node.position_tolerance_m
                    or abs(math.remainder(yaw-view[2], math.tau)) > self.node.heading_tolerance_rad):
                raise RuntimeError("Robot did not hold the verified view while reading the sign")
        return x, y, yaw

    def arrived(self, target, measured):
        self.data["arrivals"].append(dict(t_s=self.seconds(), requested=target, measured=measured,
                                          odom_stamp_ns=self.latest.get("odom", (0., None))[1]))
        self.save()

    def sign(self, room, marker_id, label, stamps):
        self.data["signs"].append(dict(t_s=self.seconds(), room=room, marker_id=marker_id,
                                       label=label, image_stamps_ns=list(stamps)))
        self.save()

    def finish(self, chosen, reason):
        if self.file is not None:
            self.data.update(success=chosen is not None, chosen=chosen, reason=reason,
                             duration_s=self.seconds(), time_basis="wall seconds from preflight")
            self.save()
