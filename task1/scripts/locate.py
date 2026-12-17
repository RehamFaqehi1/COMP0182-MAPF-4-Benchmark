"""Stationary, map-wide localisation for field.py with an opt-in single-robot pivot.

Use the scan, odometry, measured map, extrinsics and any enabled visual constraints.
A prior AMCL pose is never an input to the estimator. Send a checked, namespaced
initialpose only on apply. A missing reply may request one stationary AMCL update.
Only the explicitly confirmed seek action may turn before taking two new batches.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import cv2
import numpy as np

from field_map import footprint_halves, check_live, occupancy, read_map, square_margin, start_hint, wait_map
from global_localisation import AMBIGUOUS, Atlas, delta, diagonal_geometry, in_map, merge_scans
from scan_fit import project

NS = 1_000_000_000
LAB = Path(__file__).resolve().parents[1]


def pose_of(position, q):
    if (not all(math.isfinite(x) for x in (position.x, position.y, q.x, q.y, q.z, q.w))
            or abs(math.hypot(q.x, q.y, q.z, q.w)-1) > .01):
        raise ValueError("位姿或四元数无效")
    return [position.x, position.y, math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))]


def stamp(msg):
    return msg.header.stamp.sec * NS + msg.header.stamp.nanosec


def configuration():
    slot = os.environ["SESSION"]
    domain = os.environ["ROS_DOMAIN_ID"]
    names = [os.environ["ROBOT_NAME"]]
    if os.getenv("LOCATE_PEER"):
        names.append(os.environ["LOCATE_PEER"])
    path = Path(os.environ["MAP"]).resolve()
    mode = os.getenv("LOCATE_MODE")
    if (not re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,31}", slot) or
            any(not re.fullmatch("tb_[A-Za-z0-9_]+", n) for n in names) or
            len(set(names)) != len(names) or mode not in ("apply", "observe") or
            not domain.isdecimal() or not 0 <= int(domain) <= 232 or
            os.getenv("FIELD_SESSION") != slot or os.getenv("USE_SIM_TIME") != "false" or
            os.getenv("ROS_LOCALHOST_ONLY") != "0"):
        raise ValueError("请通过 field.py 在指定实机场次内使用 locate")
    folder = LAB.parent/"task2/results/field"/slot
    profile = json.loads((folder/"profile.json").read_text())
    if (path != (folder/"arena/map.yaml").resolve() or profile["session"] != slot or
            profile["domain"] != domain or profile["mode"] not in ("one", "pair") or
            any(n not in profile["robots"] for n in names) or
            (len(names) == 2 and names != profile["robots"])):
        raise ValueError("场次、车名、域或地图与本次定位不一致")
    return profile, path, names, mode == "apply"


class WheelLock:
    """Require advancing, near-zero encoder feedback throughout both batches."""
    def __init__(self):
        self.first = self.last = 0
        self.origin = None
        self.frozen = False

    def push(self, t, pose, speed, turn):
        if t <= self.last:
            return
        if not math.isfinite(speed + turn) or speed > .012 or abs(turn) > .035:
            raise RuntimeError("里程计显示车辆未停稳，请停车退出遥控后再定位")
        if self.last and t-self.last > 300_000_000:
            if self.frozen:
                raise RuntimeError(f"定位中里程计时间戳间隔 {(t-self.last)/NS:.3f} s，"
                                   "请检查时钟和链路后重试")
            self.origin = None
        if self.origin is None:
            self.first, self.origin = t, pose
        d, a = delta(pose, self.origin)
        if d > .012 or a > .027:
            raise RuntimeError("定位期间车轮位置发生变化，请保持静止")
        self.last = t

    def ready(self, now):
        return self.last - self.first >= 200_000_000 and abs(self.last-now) <= 350_000_000


def consistent_bay(fits):
    """Only a local stability failure can be remeasured at a declared start.

    Every scan batch, including the failed one, must independently pick
    the same well-separated pose. Never settle a tie by trying more times.
    """
    bay = fits[0].get("bay")
    for i, fit in enumerate(fits):
        if (not bay or fit.get("bay") != bay or fit.get("sign") or fit.get("peer") or
                not fit.get("stability") or fit["reason"] == AMBIGUOUS or
                fit["independent_gap"] < .10 or fit["best"]["score"] < .78):
            return False
        for older in fits[:i]:
            d, a = delta(fit["best"]["pose"], older["best"]["pose"])
            if d > .025 or a > math.radians(2.5):
                return False
    return True


def fresh_solution(first, second, *, previous=()):
    if not first["accepted"] or not second["accepted"]:
        raise RuntimeError(first["reason"] or second["reason"])
    d, a = delta(first["best"]["pose"], second["best"]["pose"])
    if d > .025 or a > math.radians(2.5):
        raise RuntimeError(f"两批雷达定位不一致（{100*d:.1f} cm、{math.degrees(a):.1f}°），保持静止重试")
    if previous and not consistent_bay([*previous,first,second]):
        raise RuntimeError("重测与先前的雷达位置或方向不一致，请核对起点和遮挡")
    if bool(first.get("reciprocal")) != bool(second.get("reciprocal")):
        raise RuntimeError("两批雷达未同时确认对车，保持静止")
    if first.get("sign") or second.get("sign"):
        a, b = first.get("sign"), second.get("sign")
        if (not a or not b or a["stamps_ns"][-1] >= b["stamps_ns"][0] or
                abs(a["bearing"]-b["bearing"]) > .04 or
                abs(a["side_fraction"]-b["side_fraction"]) > .2*a["side_fraction"]):
            raise RuntimeError("两批门牌图像不一致。请保持车身和门牌静止")


def separate(poses):
    if len(poses) == 2 and math.dist(poses[0][:2], poses[1][:2]) < .36:
        raise RuntimeError("双方位置重叠或距离过近，核对两车名称、雷达来源和间距")


class Sensor:
    bay = None  # Optional Task 1 start side. Never a position or a heading.
    pivot = None  # Only the separately confirmed seek command may install one.
    seeking = False
    image_stamp = 0

    def __init__(self, node, name, apply, report, signs=False):
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from nav_msgs.msg import Odometry
        from rclpy.qos import qos_profile_sensor_data as qos
        from sensor_msgs.msg import LaserScan
        self.node, self.name, self.report = node, name, report
        self.base = name+"/base_footprint"
        self.frame = name+"/base_scan"
        self.wheels = WheelLock()
        self.queue = deque(maxlen=12)
        self.extrinsic = None
        self.seen = self.used = self.received = 0
        self.reply = self.pub = None
        self.tracks = []
        self.samples, self.times = [], []
        self.target = None
        self.batches = []
        self.waiting = "尚未收到 /scan"
        self.odom_offset = self.scan_offset = None
        self.signs, self.cue = None, None
        self.optional_signs = signs == "auto"
        self.sign_code = None
        node.create_subscription(Odometry, f"/{name}/odom", self.odom, qos)
        node.create_subscription(LaserScan, f"/{name}/scan", self.scan, qos)
        if signs:
            from ffmpeg_image_transport_msgs.msg import FFMPEGPacket
            from sign_wall import SignFrames
            sys.path.insert(0, str(LAB/"packages/camera_decoder"))
            from decode_camera_h264 import Decoder
            self.signs, self.decoder = SignFrames(), Decoder()
            node.create_subscription(FFMPEGPacket, f"/{name}/camera/video_encoded", self.camera, qos)
        if apply:
            from std_srvs.srv import Empty
            # AMCL can publish just one pose while the car stands still.
            # Request reliable *new* messages, never a retained old pose.
            node.create_subscription(PoseWithCovarianceStamped, f"/{name}/amcl_pose",
                                     self.estimate, 3)
            self.pub = node.create_publisher(PoseWithCovarianceStamped, f"/{name}/initialpose", 1)
            self.update = node.create_client(Empty, f"/{name}/request_nomotion_update")

    def now(self):
        return self.node.get_clock().now().nanoseconds

    def odom(self, msg):
        if msg.header.frame_id != self.name+"/odom" or msg.child_frame_id != self.base:
            raise RuntimeError(f"{self.name} 里程计坐标系或车名不一致")
        t = stamp(msg)
        if t <= 0:
            return
        self.odom_offset = t-self.now()
        if abs(self.odom_offset) > 500_000_000:
            return
        p, v = msg.pose.pose, msg.twist.twist
        try:
            push = self.pivot.odom if self.pivot else self.wheels.push
            push(t, pose_of(p.position, p.orientation),
                 math.hypot(v.linear.x, v.linear.y), v.angular.z)
        except RuntimeError as exc:
            raise RuntimeError(f"{self.name} {exc}") from exc

    def scan(self, msg):
        if msg.header.frame_id != self.frame:
            raise RuntimeError(f"{self.name} 雷达来源不符，收到 {msg.header.frame_id}")
        t = stamp(msg)
        if t <= self.seen:
            return
        self.scan_offset = t-self.now()
        if abs(self.scan_offset) > 500_000_000:
            self.waiting = "雷达时间戳与本机相差超过 0.5 秒，请核对时钟"
            return
        self.seen = t
        self.waiting = ""
        if self.pivot:
            self.pivot.scan(t, msg)
            return
        self.queue.append(msg)

    def estimate(self, msg):
        if self.received and msg.header.frame_id == "map" and stamp(msg) > self.received:
            if (abs(self.now()-stamp(msg)) <= 500_000_000 and
                    (self.reply is None or stamp(msg) > stamp(self.reply))):
                self.reply = msg

    def camera(self, msg):
        if (self.signs is None and not self.seeking) or self.received or self.target is not None:
            return
        if msg.header.frame_id != self.name+"/camera_optical_frame":
            raise RuntimeError(self.name+" 相机坐标系不符")
        for frame, header in self.decoder.decode(msg):
            t = header.stamp.sec*NS + header.stamp.nanosec
            if t<=0 or t<=self.image_stamp or abs(self.now()-t)>=500_000_000:
                continue
            self.image_stamp = t
            if self.signs and not self.pivot and self.wheels.ready(self.now()) and t>=self.wheels.first:
                self.signs.push(frame.to_ndarray(format="gray"), t)

    def select_view(self, elapsed):
        """Choose evidence independently for each robot, before solving.

        Automatic use is opt-in for the measured sign wall. A missing view
        may use unassisted laser tests. Once a reliable sighting is selected,
        do not downgrade on conflict, loss or a change to a different card.
        """
        self.cue = self.signs.cue(self.now(), self.after_camera)
        if self.cue:
            code = self.signs.frames[-1][1]
            if self.sign_code is not None and code != self.sign_code:
                raise RuntimeError(self.name+" 两次看到的门牌不同，保持停车，核对遮挡和相机")
            self.sign_code = code
            self.optional_signs = False
        elif self.optional_signs and elapsed >= 1.25:
            self.signs = None
            self.optional_signs = False
            print(self.name+" 本轮未看清门牌，使用两批雷达。若仍有歧义则不写入。")

    def take(self, minimum):
        from rclpy.time import Time
        from tf2_ros import TransformException
        if not self.wheels.ready(self.now()):
            return
        while self.queue:
            msg = self.queue[0]
            t = stamp(msg)
            if (t <= max(minimum, self.used) or t < self.wheels.first or
                    abs(self.now()-t) > 400_000_000):
                self.queue.popleft()
                continue
            try:
                when = Time.from_msg(msg.header.stamp)
                self.waiting = f"缺 {self.base} 到 {self.frame} 的雷达安装 TF"
                tf = self.node.tf.lookup_transform(self.base, self.frame, when).transform
                # Check the other required link before sending anything to AMCL.
                self.waiting = f"缺 {self.name}/odom 到 {self.base} 的同帧 TF"
                self.node.tf.lookup_transform(self.name+"/odom", self.base, when)
            except TransformException:
                return
            self.queue.popleft()
            if (not 72 <= len(msg.ranges) <= 5000 or
                    not all(map(math.isfinite, (msg.range_min, msg.range_max, msg.angle_increment))) or
                    not 0 <= msg.range_min < msg.range_max or
                    not 4. < abs(msg.angle_increment)*len(msg.ranges) < 6.45):
                raise ValueError(f"{self.name} 雷达角度或量程异常")
            txyz, q = tf.translation, tf.rotation
            ext = [txyz.x, txyz.y, q.x, q.y, q.z, q.w]
            if math.hypot(*ext[:2]) > .20 or abs(1-2*(q.x**2+q.y**2)) < .98:
                raise ValueError(f"{self.name} 雷达安装参数异常")
            if self.extrinsic is not None and math.dist(self.extrinsic, ext) > .001:
                raise RuntimeError(f"{self.name} 雷达外参在采集期间变化")
            self.extrinsic = ext
            self.laser_tf = tf
            pts = project(msg, tf)
            if len(pts) < 72:
                self.waiting = "每帧有效回波少于 72 个"
                continue
            self.waiting = ""
            self.samples.append(pts)
            self.used = t
            self.times.append(t)
            self.wheels.frozen = True
            break

    def graph(self):
        for stream in (("odom", "scan", "camera/video_encoded") if self.signs else ("odom", "scan")):
            topic = f"/{self.name}/{stream}"
            if len(self.node.get_publishers_info_by_topic(topic)) != 1:
                raise RuntimeError(f"{topic} 未确认唯一的数据源，核对车名、域和 Zenoh")
        if self.pub is not None:
            from fit_initial_pose import check_graph
            check_graph(self.node, self.name)
            publishers = self.node.get_publishers_info_by_topic(f"/{self.name}/initialpose")
            if sum(p.node_name.startswith("field_locator_") for p in publishers) > 1:
                raise RuntimeError(self.name+" 有另一条 locate 正在运行，请等它完成")
            sources = self.node.get_publishers_info_by_topic(f"/{self.name}/amcl_pose")
            if (self.pub.get_subscription_count() != 1 or len(sources) != 1 or
                    (sources[0].node_namespace, sources[0].node_name) != ("/"+self.name, "amcl")):
                raise RuntimeError(f"{self.name} 的 AMCL 未就绪或重名。请检查 localise 终端")

    def timing_hint(self):
        """Report the last offsets at receipt, not a claim of absolute clock skew."""
        offsets = [f"{name}比接收时间{'早' if dt < 0 else '晚'} {abs(dt)/NS:.3f} 秒"
                   for name, dt, limit in (("里程计", self.odom_offset, 350_000_000),
                                           ("雷达", self.scan_offset, 400_000_000))
                   if dt is not None and abs(dt) > limit]
        return "，".join(offsets)

    def require_fresh(self):
        now = self.now()
        if (not self.wheels.ready(now) or not self.used or abs(now-self.used) > 500_000_000
                or abs(now-self.seen) > 500_000_000):
            raise RuntimeError(f"{self.name} 的雷达或里程计已经过期。检查时钟和网络后重试")

    def batch(self, atlas):
        # A worker sees only the frozen samples, cue and mounting transform.
        # ROS callbacks can collect new wheel feedback into separate queues.
        laser = np.asarray(self.extrinsic[:2])
        points = merge_scans(self.samples, laser)
        self.batches.append(points)
        start = time.perf_counter()
        fit = atlas.solve(points, laser, sign=self.cue, bay=self.bay)
        fit.update(search_ms=round((time.perf_counter()-start)*1e3, 1),
                   stamps_ns=list(self.times), laser_xy=laser.tolist())
        self.report.setdefault("estimates", []).append(fit)
        return fit

    def print_batch(self, fit, index):
        self.report["method"] = "scan+sign" if self.cue else "scan"
        if fit.get("bay"):
            self.report["method"] += "+bay"
            print(f"按 {fit['bay'].upper()} 核对摆位，排除 {fit['bay_excluded']} 个跨区或反向候选，首选坐标未改。")
        if fit.get("mirror"):
            self.report["method"] = "scan+diagonal"
            print(self.name + " 雷达有两个镜像解，按声明摆位和右下车实物牌核对左上候选。仍须两批一致。")
        if fit.get("peer"):
            reason = ("次选与声明的对角摆位冲突" if fit["peer"].get("diagonal")
                      else "次选与同伴的独立门牌定位重叠")
            print(self.name+" 的首选未变。"+reason+"，已重新检查剩余候选。")
            if fit["peer"].get("solid_wall"):
                print("另一个候选无法解释穿过已知实体墙的长距离回波。")
        if any(e.get("peer") for e in self.report.get("estimates",[])):
            self.report["method"] = "scan+peer"
        if fit.get("reciprocal"):
            proof = fit["reciprocal"]
            self.report["method"] = "scan+reciprocal"
            print(f"{self.name} 双向雷达互见 {proof['rays']} 束，联合分差 {proof['joint_gap']:.3f}，两车原首选均保留。")
        if self.cue:
            print(f"{self.name} 三帧门牌核对，排除 {fit['sign']['excluded']} 个背向标牌墙的候选。"
                  "未按水果推断房间。")
        best = fit["best"]
        x, y, theta = best["pose"]
        stability = fit.get("stability") or {}
        if stability.get("local_fits"):
            print(f"同一位置经局部复核，分区拟合最大偏差 {100*stability['broad_shift_m']:.1f} cm，"
                  f"{stability['local_fits']} 次局部复核最大偏差 {100*stability['max_shift_m']:.1f} cm、"
                  f"{math.degrees(stability['max_yaw_rad']):.1f}°。仍需两批均通过。")
        print(f"{self.name} 第 {index} 批  x={x:.3f} m  y={y:.3f} m  朝向 {math.degrees(theta):+.1f}°"
              f"  贴墙 {best['wall_fraction']:.0%}  与次选分差 {fit['gap']:.3f}"
              f"  {fit['search_ms']:.0f} ms")

    def send(self):
        from fit_initial_pose import initial_message
        # amcl_pose carries the triggering scan's stamp. It can trail the
        # workstation by one network delay. Require progress beyond the last
        # received scan, then separately require post-request scans and TF.
        self.received = self.seen
        self.reply = None
        self.report["write"] = "requested"
        msg = initial_message(self.node, self.target)
        self.report.update(requested_pose=list(self.target), request_ns=stamp(msg))
        self.pub.publish(msg)
        self.report["write"] = "sent_unconfirmed"

    def refresh_missing(self, check):
        """A lost first reply must not require moving the car or reseeding it."""
        if (self.reply is not None or self.report.get("write") != "sent_unconfirmed" or
                self.report.get("refresh_ns") or len(self.times) < 3 or
                self.times[-3] <= max(self.received, self.report["request_ns"]) or
                not self.update.service_is_ready()):
            return
        from std_srvs.srv import Empty
        check()
        self.report["refresh_ns"] = self.now()
        self.update.call_async(Empty.Request())
        print(f"{self.name} 还没有新 AMCL 位姿，已请求一次静止更新，继续等雷达和 TF。")

    def matches_now(self, atlas):
        """A beam set after the last lengthy solve catches a lift with stationary wheels."""
        pts = self.samples[-1]
        laser = np.asarray(self.extrinsic[:2])
        fit = atlas.measure([self.target], pts, laser)[0]
        self.report["last_check"] = dict(stamp_ns=self.times[-1], **fit)
        if atlas.problem(fit) or fit["score"] < self.report["estimates"][-1]["best"]["score"] - .18:
            raise RuntimeError(self.name+" 最新一帧与估计位置不符，确认未挪车，保持静止后重试")

    def verified(self):
        return (self.report.get("write") == "verified" and self.reply is not None and
                self.report["amcl_stamp_ns"] == stamp(self.reply) and
                abs(self.now()-self.report["tf_stamp_ns"]) <= 350_000_000 and
                abs(self.now()-self.report["checked_scan_ns"]) <= 400_000_000)

    def confirm(self, atlas):
        from rclpy.time import Time
        from tf2_ros import TransformException
        if self.reply is None or not self.wheels.ready(self.now()):
            return False
        p = self.reply.pose.pose
        measured = pose_of(p.position, p.orientation)
        diagonal = [self.reply.pose.covariance[i] for i in (0, 7, 35)]
        if (any(not math.isfinite(v) or v < 0 for v in diagonal) or
                max(diagonal[:2]) > .07**2 or diagonal[2] > math.radians(6)**2):
            raise RuntimeError(f"{self.name} AMCL 返回的不确定度过大，保持停车")
        try:
            tr = self.node.tf.lookup_transform("map", self.base, Time())
        except TransformException:
            return False
        t = stamp(tr)
        if (t < max(stamp(self.reply), self.report["request_ns"]) or abs(t-self.now()) > 450_000_000 or
                self.tracks and t <= self.tracks[-1][0]):
            return False
        self.report["write"] = "sent_unconfirmed"
        actual = pose_of(tr.transform.translation, tr.transform.rotation)
        for pose in (measured, actual):
            d, a = delta(pose, self.target)
            if d > .045 or a > math.radians(4):
                self.tracks.clear()
                return False
        d, a = delta(actual, measured)
        if d > .025 or a > math.radians(2.5):
            self.tracks.clear()
            return False
        # Even two individually plausible transforms may jump between
        # opposite sides of the tolerance band while the wheels are still.
        if any(d > .025 or a > math.radians(2.5)
               for d,a in (delta(actual, prev) for _,prev in self.tracks)):
            self.tracks.clear()
        self.tracks.append((t, actual))
        if len(self.tracks) < 3 or t-self.tracks[0][0] < 150_000_000 or len(self.samples) < 3:
            return False
        if (self.times[-3] <= max(self.received, self.report["request_ns"]) or
                not 50_000_000 <= self.times[-1]-self.times[-3] <= 1_350_000_000):
            return False
        laser = np.asarray(self.extrinsic[:2])
        pts = merge_scans(self.samples[-3:], laser)
        quality = atlas.measure([actual], pts, laser)[0]
        problem = atlas.problem(quality)
        if problem:
            raise RuntimeError(f"{self.name} 写入后雷达复核失败。{problem}")
        self.report.update(amcl_pose=measured, covariance=diagonal,
                           checked_scans_ns=list(self.times[-3:]), tf_checks=len(self.tracks),
                           amcl_stamp_ns=stamp(self.reply), tf_stamp_ns=t,
                           checked=quality, checked_scan_ns=self.used, write="verified")
        return True


def collect(node, sensors, n, *, final=False):
    import rclpy
    minimum = {}
    for s in sensors:
        s.after_camera = s.signs.last if s.signs else 0
        s.cue = None
        s.samples = []
        s.times = []
        # Do not let pending callbacks from a long search serve as the last check.
        minimum[s] = max(s.seen, s.now()) if final else s.seen
    start = time.monotonic()
    deadline = start+6.
    while rclpy.ok() and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.04)
        for s in sensors:
            s.take(minimum[s])
            if len(s.times) > n:
                s.times.pop(0)
                s.samples.pop(0)
            if s.signs and not final and len(s.times)==n:
                s.select_view(time.monotonic()-start)
        if all(len(s.times) == n and (final or not s.signs or s.cue) for s in sensors):
            for s in sensors:
                s.require_fresh()
                if not .025*(n-1) <= (s.times[-1]-s.times[0])/NS <= 1.35:
                    raise RuntimeError(f"{s.name} 雷达时间间隔异常，请检查 Wi-Fi 和时钟")
            return
    timing = [f"{s.name} {hint}" for s in sensors if (hint := s.timing_hint())]
    if timing:
        raise RuntimeError("；".join(timing)+"。核对车端、WSL 时间和网络延迟，"
                           "本机可运行 python3 field.py doctor --clock。无需重新采点")
    missing = "；".join(f"{s.name} 雷达 {len(s.times)}/{n} 帧、里程计"
                        + ("正常" if s.wheels.ready(s.now()) else "未就绪")
                        + (f"，{s.waiting}" if s.waiting and len(s.times)<n else "")
                        for s in sensors)
    unseen = [s.name for s in sensors if s.signs and not final and not s.cue]
    if unseen:
        raise RuntimeError("、".join(unseen)+" 没有连续看清三帧实物门牌。核对相机和遮挡，"
                           "看不到时可去掉 --signs 只用雷达。"+missing)
    raise RuntimeError(f"收不齐新帧（{missing}）。检查 check、Zenoh、时钟和 base_scan 的 TF")


def mirror_anchor(atlas, first, second):
    """Called only for the declared diagonal, with time-matched observations."""
    from global_localisation import opposed_pair
    if (not first["accepted"] or first.get("peer") or first.get("bay") != "a1" or
            not (first.get("sign") or {}).get("laser_support") or
            first["best"]["score"] < .82 or first["best"]["wall_fraction"] < .90 or
            second["accepted"] or second["reason"] != AMBIGUOUS or second.get("sign")):
        return None
    a = first["best"]["pose"]
    if opposed_pair(atlas.centre, a, [second["best"], *second["alternatives"]]):
        return a
    return None


def diagonal_check(fits):
    """Check the final pair and explain any remaining wrong-side estimates."""
    if len(fits) != 2 or not (fits[0].get("sign") or {}).get("laser_support"):
        raise RuntimeError("对角模式需要第一辆车看清原墙实物牌。请检查遮挡和两车顺序")
    a, b = fits
    if not a["accepted"]:
        raise RuntimeError("右下车定位未通过，" + a["reason"])
    anchor = a["best"]["pose"]
    if diagonal_geometry(anchor, b["best"]["pose"]):
        return
    from global_localisation import same_bay_alias
    for candidate in b.get("alternatives", []):
        pose = candidate["pose"]
        if (diagonal_geometry(anchor, pose) and
                same_bay_alias(b["best"]["pose"], pose, anchor[:2])):
            raise RuntimeError("左上车雷达把两车匹配到了同一侧，另有对角候选。"
                               "先核对车号与朝向，用 RViz 核对左上车和墙角，不用反复挪右下车。未换用次选")
    raise RuntimeError("雷达首选与两车对角朝内的摆位不符。核对车号、车头朝向，未换用次选")


def solve_while_listening(node, sensors, atlas, index, *, diagonal=False, anchor_atlas=None):
    """A long fit must not starve the limited sensor QoS queues.

    Only the main thread services ROS. It checks motion and records fresh
    scan stamps during the CPU work, without consuming any of the new scans.
    No result can trigger publication from a worker.
    """
    import rclpy
    with ThreadPoolExecutor(max_workers=len(sensors)) as pool:
        jobs = [pool.submit(s.batch, anchor_atlas if i == 0 and anchor_atlas is not None else atlas)
                for i, s in enumerate(sensors)]
        while not all(job.done() for job in jobs):
            if not rclpy.ok():
                raise RuntimeError("定位期间 ROS 已关闭")
            rclpy.spin_once(node, timeout_sec=.01)
        fits = [job.result() for job in jobs]
        if len(sensors) == 2:
            from global_localisation import paired_anchor
            for i,s in enumerate(sensors):
                before = fits[i]
                peer = paired_anchor(before, fits[1-i],diagonal=diagonal)
                anchor = mirror_anchor(atlas, *fits) if diagonal and i == 1 and not peer else None
                if not peer and anchor is None:
                    continue
                source = sensors[1-i]
                if abs(s.times[-1]-source.times[-1]) > 250_000_000:
                    continue
                start = time.perf_counter()
                solver = anchor_atlas if anchor is not None else atlas
                retry = pool.submit(solver.solve, s.batches[-1], before["laser_xy"], peer_xy=peer,
                                    diagonal=diagonal, opposed_to=anchor)
                while not retry.done():
                    if not rclpy.ok():
                        raise RuntimeError("定位期间 ROS 已关闭")
                    rclpy.spin_once(node, timeout_sec=.01)
                fit = retry.result()
                if anchor is not None:
                    if not fit.get("mirror") or not any(
                        delta(fit["best"]["pose"], c["pose"])[0] <= .025 and
                        delta(fit["best"]["pose"], c["pose"])[1] <= math.radians(2.5)
                        for c in [before["best"], before["alternatives"][0]]
                    ):
                        raise RuntimeError("对角复核与原雷达候选不一致，保持静止")
                    fit["mirror"].update(robot=source.name, original_gap=before["gap"])
                else:
                    if fit["best"] != before["best"]:
                        raise RuntimeError("同伴复核不能改动首选位置，保持停车")
                    fit["peer"].update(robot=source.name, original_gap=before["gap"],
                                        original_independent_gap=before["independent_gap"])
                fit.update(search_ms=before["search_ms"]+round((time.perf_counter()-start)*1e3,1),
                           stamps_ns=before["stamps_ns"],laser_xy=before["laser_xy"])
                fits[i] = s.report["estimates"][-1] = fit
                break
        if len(sensors)==2 and not diagonal and all(s.seeking for s in sensors):
            from global_localisation import reciprocal_check
            job = pool.submit(reciprocal_check, atlas, fits, [s.batches[-1] for s in sensors])
            while not job.done():
                if not rclpy.ok():
                    raise RuntimeError("双车定位中断")
                rclpy.spin_once(node, timeout_sec=.01)
            evidence = job.result()
            if evidence:
                for i, (fit, proof) in enumerate(zip(fits,evidence)):
                    fit.update(reciprocal=dict(proof, robot=sensors[1-i].name,original=fit["reason"]),
                               accepted=True, reason="", stability=proof["stability"])
        if diagonal:
            diagonal_check(fits)
        for sensor, fit in zip(sensors, fits):
            sensor.print_batch(fit, index)


def retire_reviews(session_dir, out):
    """Archive only permissions to use old previews. Preserve plans, poses and logs."""
    slot = session_dir.name
    reviews = [session_dir/"mission_review.json", *session_dir.glob("*.review")]
    leg = LAB/"logs/first_leg"/("REAL_"+slot)
    folders = sorted(d for d in leg.glob("*") if d.is_dir())
    if folders:
        reviews.append(folders[-1]/"ticket.json")
    for ticket in reviews:
        if ticket.is_file():
            dest = out/"old_reviews"
            dest.mkdir(exist_ok=True)
            ticket.rename(dest/ticket.name)


def observe_before_turn(node, sensor, atlas, path, out, apply, check):
    """Use the pre-turn laser check to catch a late sign without moving.

    A recovered cue is only a reason to stay put. Require two independent
    signed fits afterwards. Losing the cue never authorises a blind pivot.
    """
    from active_view import candidates
    from sign_wall import SignFrames
    initial = sensor.report["estimates"][-1]
    sensor.signs = SignFrames()
    sensor.optional_signs = False
    cutoff = max(sensor.now(), sensor.image_stamp)
    peer = getattr(sensor,"waiting_peer",None)
    collect(node, [sensor,peer] if peer else [sensor], 3, final=True)
    check()
    sensor.after_camera = cutoff
    sensor.select_view(0.)
    if not sensor.cue:
        sensor.signs = None
        look_once(sensor, atlas, path, out, apply)
        return
    sensor.report["stationary_retry"] = dict(
        poses=[c["pose"] for c in candidates(initial)], measured_yaw=0.,
        stamps_ns=sensor.cue["stamps_ns"], initial_batches=len(sensor.batches))
    print("转向前已连续看清门牌，保持原地。重新采两批雷达和图像核对。")


def look_once(sensor, atlas, path, out, apply):
    from active_view import plan, turn
    from sign_wall import SignFrames
    fit = sensor.report["estimates"][-1]
    view = sensor.report["view"] = plan(atlas, fit, sensor.batches[-1])
    peer=getattr(sensor,"waiting_peer",None)
    if peer is not None:
        centre=peer.report["waiting_pose"][:2]
        if any(math.dist(p[:2],centre)<.60 for p in view["poses"]):
            raise RuntimeError("观察候选离同伴过近，不转向")
        view["waiting_robot"]=peer.name
    print(f"{sensor.name} 门牌墙方向可区分候选。建议原地{'左' if view['yaw']>0 else '右'}转"
          f" {abs(math.degrees(view['yaw'])):.1f}°，墙面支持 {view['wall_hits']} 束。")
    if not apply:
        raise RuntimeError("只读角度建议，仍有歧义。未检查实时转动条件，未转向或写入")
    if not sensor.image_stamp or abs(sensor.now()-sensor.image_stamp)>450_000_000:
        raise RuntimeError("没收到新解码画面，不转向。请先检查 camera")
    laser = np.asarray(fit["laser_xy"])
    latest = merge_scans(sensor.samples,laser)
    check = atlas.measure([fit["best"]["pose"]],latest,laser)[0]
    if (check["score"]<.78 or check["wall_fraction"]<.83 or
            abs(check["score"]-fit["best"]["score"])>.065):
        raise RuntimeError("准备转向前雷达已与原候选不符。保持停车，重新检查")
    if abs(plan(atlas,fit,latest)["yaw"]-view["yaw"])>.03:
        raise RuntimeError("准备转向前门牌视线发生变化。保持停车，重新检查")
    # Leave separate replay evidence before changing the reference heading.
    before = out/"before"
    before.mkdir()
    save_scan(before,sensor,atlas,passed=False,apply=False)
    retire_reviews(path.parent.parent, out)
    try:
        turn(sensor,view)
    finally:
        # Even a cancelled turn can change heading. In that case only
        # before/ may contain the original stationary evidence.
        if view.get("commanded"):
            view["before"] = sensor.report.pop("estimates")
            sensor.batches.clear()
    sensor.signs = SignFrames()
    sensor.optional_signs = False
    sensor.sign_code = sensor.cue = None


def run(node, sensors, atlas, path, profile, apply, out, info, pixels, *, diagonal=False,
        seek=False):
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from nav_msgs.msg import OccupancyGrid
    from tf2_ros import Buffer, TransformListener
    node.tf = Buffer()
    node.listener = TransformListener(node.tf, node)
    key = profile["map_sha256"]
    def live(msg):
        if check_live(msg, path) != key:
            raise RuntimeError("定位中场次地图发生变化，请重新核对场次")
    node.create_subscription(OccupancyGrid, "/map", live,
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    if wait_map(node, path) != key:
        raise RuntimeError("地图与场次不符")
    def check():
        if len(node.get_publishers_info_by_topic("/map")) != 1:
            raise RuntimeError("需要唯一 /map，请保留本场 localise")
        for s in sensors:
            s.graph()
            s.require_fresh()
    if seek:
        if diagonal or len(sensors) not in (1,2) or not all(s.optional_signs for s in sensors):
            raise RuntimeError("主动观察只在自动门牌模式下使用")
        for s in sensors:
            s.seeking = True
    anchor_atlas = None
    if diagonal:
        # Only the declared sign-facing car uses the existing signed A1
        # recheck. B starts with an independent full-map search.
        sensors[0].bay = "a1"
        sensors[0].report["signed_recheck"] = True
        anchor_atlas = Atlas(info, occupancy(info, pixels), signed_recheck=True)
    index = 1
    rescan = False
    while index<=2:
        # On a single noisy placement allow one fresh pair. Finish with
        # five scans again so the estimate sent to AMCL always uses five.
        n = ((3,5) if rescan else (5,3))[index-1]
        collect(node, sensors, n)
        check()
        solve_while_listening(node, sensors, atlas, index, diagonal=diagonal, anchor_atlas=anchor_atlas)
        if seek:
            from active_view import compatible
            observed = False
            for s in sensors:
                fit = s.report["estimates"][-1]
                prior = s.report.get("view") or s.report.get("stationary_retry")
                if prior:
                    compatible(prior,fit)
                    observed = True
                if "waiting_pose" in s.report:
                    d,a = delta(s.report["waiting_pose"],fit["best"]["pose"])
                    if not fit["accepted"] or d>.025 or a>math.radians(2.5):
                        raise RuntimeError(s.name+" 等待观察期间定位不一致，保持停车")
            unclear = [s for s in sensors if not s.report["estimates"][-1]["accepted"]]
            if not observed and len(unclear)==1:
                s=unclear[0]
                fit=s.report["estimates"][-1]
                if fit["reason"]==AMBIGUOUS and not fit.get("sign"):
                    peer=next((q for q in sensors if q is not s),None)
                    if peer is not None:
                        fixed=peer.report["estimates"][-1]
                        if fixed.get("peer") or fixed.get("reciprocal"):
                            raise RuntimeError("等待车没有独立定位，不转向")
                        peer.report.update(waiting_pose=fixed["best"]["pose"],
                                           waiting_batches=len(peer.batches))
                        s.waiting_peer=peer
                    observe_before_turn(node,s,atlas,path,out,apply,check)
                    index=1
                    continue
        if len(sensors)==1 and not rescan and not seek:
            s = sensors[0]
            fits = s.report["estimates"]
            if s.bay and not s.signs and not fits[-1]["accepted"] and consistent_bay(fits):
                s.report["rescan_after"] = len(fits)
                print("已分清起点侧，局部雷达不稳。保持静止，自动重测一次，尚未写入定位。")
                rescan, index = True, 1
                continue
        for s in sensors:
            fits = s.report["estimates"]
            fit = fits[-1]
            if not fit["accepted"]:
                raise RuntimeError(s.name+" "+fit["reason"])
            if index == 2:
                # A late sign starts a new signed pair. Earlier ambiguous
                # batches constrain compatible() and remain in the replay.
                first = s.report.get("stationary_retry", {}).get("initial_batches", s.report.get("waiting_batches",0))
                fresh_solution(*fits[-2:], previous=fits[first:-2])
                s.target = fits[-1 if rescan else -2]["best"]["pose"]
                half, padded = footprint_halves()
                if square_margin(info, pixels, s.target, half) <= 0:
                    hint = start_hint(info,pixels,s.target) if s.bay else ""
                    raise RuntimeError(s.name+" 估计车身与地图障碍重叠，请核对现场和地图。"+hint)
                s.report["padded_margin_m"] = square_margin(info, pixels, s.target, padded)
        index += 1
    separate([s.target for s in sensors])
    collect(node, sensors, 1, final=True)
    for s in sensors:
        s.matches_now(atlas)
    check()
    if not apply:
        print("PASS  只读定位，两批结果一致。没有写入 AMCL，也没有发车。")
        return
    # Invalidate prior approvals exactly once, only when both robots are ready.
    retire_reviews(path.parent.parent, out)
    check()
    for s in sensors:
        s.send()
    print("已发送初始位姿，等待 AMCL、新 TF 和雷达复核。保持静止。")
    sent = time.monotonic()
    deadline = sent+6.
    for s in sensors:
        s.times, s.samples = [], []
    while rclpy.ok() and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.04)
        for s in sensors:
            s.take(max(s.received, s.report["request_ns"]))
            if time.monotonic()-sent >= 1.2:
                s.refresh_missing(check)
            s.confirm(atlas)
        if all(s.verified() for s in sensors):
            check()
            separate([s.report["checked"]["pose"] for s in sensors])
            if diagonal and not diagonal_geometry(*(s.report["checked"]["pose"] for s in sensors)):
                raise RuntimeError("AMCL 结果与对角车位不符，请保持停车")
            for s in sensors:
                x, y, a = s.report["checked"]["pose"]
                print(f"PASS  {s.name}  AMCL + TF + 雷达复核通过  x={x:.3f} m  y={y:.3f} m"
                      f"  朝向 {math.degrees(a):+.1f}°（{a:+.4f} rad）")
                if s.report["padded_margin_m"] <= 0:
                    print("位置靠近墙或未知区域，导航余量不足。保持停车，先核对场地。")
            if any(s.report.get("view",{}).get("commanded") for s in sensors):
                print("车头停在观察方向，未自动转回。核对实际位置和车头，再重录", "S1、S2" if len(sensors)==2 else "A")
            else:
                print("没有更改采点或发车。换起点时重录起点，再做路线预览。")
            return
    missing = ", ".join(s.name + (" 无新 AMCL 回复" if s.reply is None else " TF 与估计不一致")
                        for s in sensors if not s.verified())
    raise RuntimeError(missing+"。检查 localise，停稳后重新定位")


def save_scan(out, sensor, atlas, *, passed, apply):
    """Keep anonymous XY evidence for replay; no camera frames or network settings."""
    if not sensor.batches:
        return
    np.savez_compressed(out/(sensor.name+".npz"), laser=sensor.extrinsic[:2],
                        **{f"batch_{i}": p for i, p in enumerate(sensor.batches, 1)})
    estimates = sensor.report.get("estimates", [])
    if not estimates or len(estimates) != len(sensor.batches):
        return
    fit = estimates[-1]
    cells = atlas.cells
    scale = max(1, min(10, 760 // max(cells.shape)))
    img = np.empty((*cells.shape, 3), dtype=np.uint8)
    img[:] = (220, 214, 208)
    img[cells == 0] = (251, 251, 251)
    img[cells == 100] = (64, 44, 25)
    image = cv2.resize(img[::-1], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    def xy(point):
        pt = np.floor((point-atlas.origin)/atlas.r*scale).astype(int)
        return int(pt[0]), int(image.shape[0]-1-pt[1])
    plates = []
    alternative = next(iter(fit["alternatives"]), None)
    caption2 = "Alternative"
    if fit["sign"]:
        raw = fit["sign"]["pure_laser_best"]
        if raw["pose"] != fit["best"]["pose"]:
            alternative, caption2 = raw, "Rejected by wall sign"
    state = ("AMCL VERIFIED" if apply else "DRY RUN") if passed else "HOLD - NOT VALIDATED"
    first = sensor.report["checked"] if passed and apply else fit["best"]
    for label, entry, color in ((state, first, (119, 119, 0) if passed else (28, 69, 199)),
                                (caption2, alternative, (28, 94, 196))):
        if entry is None:
            continue
        panel = image.copy()
        pose = entry["pose"]
        for point in in_map(sensor.batches[-1], pose):
            cv2.circle(panel, xy(point), 2, color, -1)
        start, end = in_map([[0., 0.], [.23, 0.]], pose)
        cv2.arrowedLine(panel, xy(start), xy(end), (214, 79, 2), 4, tipLength=.4)
        header = np.full((86, panel.shape[1], 3), (246,246,246), np.uint8)
        text = (f"{sensor.name}    {label}",
                f"x {pose[0]:+.3f} m    y {pose[1]:+.3f} m    yaw {math.degrees(pose[2]):+.1f} deg",
                f"Wall match {entry['wall_fraction']:.0%}    score {entry['score']:.3f}    {out.name[:15]} UTC")
        for i, line in enumerate(text):
            cv2.putText(header, line, (12, 24+25*i), cv2.FONT_HERSHEY_SIMPLEX,
                        .58 if i<2 else .46, color if not i else (64, 44, 25),
                        2 if not i else 1, cv2.LINE_AA)
        panel = np.vstack([header, panel])
        plates.append(panel)
    if not cv2.imwrite(str(out/(sensor.name+".png")), np.hstack(plates)):
        raise OSError("定位诊断图未能保存")


def replay_estimates(path, folder, name, data, *, single=False):
    """Numerical replay for diagnosis only. No ROS imports or write path."""
    if not data.get("estimates") or not (folder/(name+".npz")).is_file():
        print("本次未留足雷达点集，无法复算。")
        return
    info, pixels, _ = read_map(path)
    atlas = Atlas(info, occupancy(info, pixels), signed_recheck=single or data.get("signed_recheck", False))
    with np.load(folder/(name+".npz"), allow_pickle=False) as stored:
        for i, old in enumerate(data["estimates"], 1):
            if old.get("reciprocal"):
                print("本批曾用两车互见和联合分差消歧。此处只复算单车，未复算双车证据。")
            cue = old.get("sign")
            if cue:
                cue = {k:cue[k] for k in ("bearing", "side_fraction", "stamps_ns")}
            mirror = old.get("mirror")
            solver = Atlas(info, occupancy(info, pixels), signed_recheck=True) if mirror else atlas
            fit = solver.solve(stored[f"batch_{i}"], stored["laser"], sign=cue, bay=old.get("bay"),
                              opposed_to=mirror["anchor"] if mirror else None,
                              peer_xy=(old.get("peer") or {}).get("xy"),
                              diagonal=bool(mirror or (old.get("peer") or {}).get("diagonal")))
            d, a = delta(fit["best"]["pose"], old["best"]["pose"])
            x, y, heading = fit["best"]["pose"]
            print(f"第 {i} 批离线复算  x={x:.3f}  y={y:.3f} m  朝向 {math.degrees(heading):+.1f}°"
                  f"  与原估计差 {d*100:.2f} cm、{math.degrees(a):.2f}°  "
                  + ("单批通过" if fit["accepted"] else fit["reason"]))
    print("离线复算沿用当时的雷达点、可选门牌方向和同伴记录。未复核当前 AMCL，也不会发车。")


def main():
    import rclpy
    if sys.argv[1:] not in ([],["--seek"]):
        raise ValueError("请从 field.py 进入定位")
    seek = sys.argv[1:]==["--seek"]
    profile, path, names, apply = configuration()
    info, pixels, key = read_map(path)
    if key != profile["map_sha256"]:
        raise ValueError("本场地图有变动")
    cells = occupancy(info, pixels)
    setting = os.getenv("LOCATE_SIGNS","0")
    bay = os.getenv("LOCATE_BAY") or None
    if bay and (bay not in ("a1", "a2") or seek or profile["mode"] != "one"):
        raise ValueError("A1、A2 提示只用于单车静止定位")
    if setting not in ("0","1","auto","diagonal"):
        raise ValueError("请通过 field.py 使用 locate 的门牌选项")
    diagonal = setting=="diagonal"
    if diagonal and (len(names)!=2 or profile["mode"]!="pair"):
        raise ValueError("对角模式仅用于两台车同时定位")
    signs = "auto" if setting in ("auto","diagonal") else setting=="1"
    if seek and (setting!="auto" or names!=profile["robots"] or len(names)!=(2 if profile["mode"]=="pair" else 1)):
        raise ValueError("seek 需要本场全部车辆和原标牌墙")
    if signs:
        from sign_wall import team_grid
        if not team_grid(info, cells):
            raise ValueError("门牌墙仅在本组实测地图上标定过。换图请去掉门牌选项，只用 locate")
        print("启用门牌方向核对。三张任务牌须都在原来那一面墙上，不能用手机、手持牌或另贴的牌。")
        if diagonal:
            print("使用对角摆位条件。第一辆在右下、第二辆在左上，两车都正对出口。未知起点用 locate --auto-signs。")
        elif signs == "auto":
            print("各车自动选择。首批有稳定门牌就要求两批都看到同一张，否则独立使用雷达。")
    if seek and apply:
        print(f"允许 {'、'.join(names)} 域 {profile['domain']} 在歧义时最多一辆车原地转一次，最多 100°，不会转回。"
              "退出 nav 和遥控。确认整圈无遮挡、底盘失联停车有效，有人看守并能立即断电。")
        if not sys.stdin.isatty() or input(f"现场获准后输入场次名 {profile['session']}，回车取消 > ").strip()!=profile["session"]:
            raise RuntimeError("已取消，未转向")
    cv2.setNumThreads(1)
    atlas = Atlas(info, cells, signed_recheck=profile["mode"]=="one" and not seek)
    when = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out = Path("logs/locate")/("REAL_"+profile["session"])/when
    out.mkdir(parents=True, exist_ok=False)
    report = dict(session=profile["session"], map_sha256=key, domain=profile["domain"],
                  signs=signs, bay=bay, diagonal=diagonal, seek=seek, utc=when,
                  apply=apply, passed=False, robots={n:dict(write="none") for n in names})
    started = time.monotonic()
    wall = time.time()
    print("全图自主定位。保持车轮静止，保留 localise，退出遥控和 nav。" if apply else
          "只读全图估算。请保持静止，不写入 AMCL。")
    if seek and apply:
        import signal
        from rclpy.signals import SignalHandlerOptions
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    else:
        rclpy.init(args=[])
    node = rclpy.create_node("field_locator_"+str(os.getpid()))
    sensors = []
    try:
        sensors = [Sensor(node, name, apply, report["robots"][name], signs) for name in names]
        if bay:
            sensors[0].bay = bay
            print(f"起点提示 {bay.upper()}，车头应朝三张牌。坐标和角度仍由雷达实测。")
        run(node, sensors, atlas, path, profile, apply, out, info, pixels,diagonal=diagonal,seek=seek)
        report["passed"] = True
        if apply:
            if profile["mode"] == "pair" and len(names) == 1:
                print("本次只复核了 "+names[0]+"，另一辆也需单独核对。")
            if os.getenv("FIELD_START") != "1":
                print(f'确认车头方向和墙角后检查链路  python3 field.py {profile["session"]} ready')
    except (Exception, KeyboardInterrupt) as exc:
        report["reason"] = str(exc) or "已中断"
        shift = (time.time()-wall) - (time.monotonic()-started)
        if abs(shift) > .15:
            report["local_clock_shift_s"] = round(shift, 4)
            print(f"本机系统时间相对计时器跳变 {shift:+.3f} s。请先核对时钟，停稳后重新定位。")
        sent = [name for name, r in report["robots"].items() if r["write"] != "none"]
        if any(r.get("view",{}).get("commanded") for r in report["robots"].values()):
            print("已尝试观察转向，立即确认停稳。朝向可能改变，不能沿用原定位或旧路线。")
        if sent:
            print("注意，已尝试写入 "+", ".join(sent)+"，整轮未复核成功。保持停车，重新定位后再预览。")
        else:
            print("未向 AMCL 写入本轮定位。")
            if not signs and "多个位置或朝向" in report["reason"]:
                from sign_wall import team_grid
                if team_grid(info,cells):
                    suffix = "" if len(names)==2 or profile["mode"]=="one" else (
                        "-a" if names[0]==profile["robots"][0] else "-b")
                    print("若三张任务牌都在实测图原来那面墙上，且所选车辆能正面看到其中一张，"
                          f'可用  python3 field.py {profile["session"]} locate{suffix} --signs'
                          + ("" if apply else " --dry-run"))
        raise
    finally:
        report["elapsed_s"] = round(time.monotonic()-started, 3)
        node.destroy_node()
        rclpy.try_shutdown()
        (out/"result.json").write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                                  allow_nan=False)+"\n", encoding="utf-8")
        print(f"定位记录  7/{out}  {report['elapsed_s']:.2f} s")
        for sensor in sensors:
            try:
                save_scan(out, sensor, atlas, passed=report["passed"], apply=apply)
            except (OSError, cv2.error, ValueError) as exc:
                print("无法保存离线定位图和点集，定位结果请以上方输出为准。", exc)
        if any(s.batches or s.report.get("view", {}).get("commanded") for s in sensors):
            print(f'离线查看这次定位  python3 field.py {profile["session"]} locate-view')


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError, ImportError, KeyboardInterrupt) as exc:
        sys.exit("STOP  "+(str(exc) or "已取消")+
                 ("。请立即确认停车。" if "--seek" in sys.argv else "。未发运动指令。"))
