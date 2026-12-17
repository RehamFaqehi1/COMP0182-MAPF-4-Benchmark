"""Observe one ROS domain from the laptop, without publishing any motion commands.

This checks delivery to this subscriber. It cannot tell Wi-Fi packet loss from
a loaded computer, a stopped broadcaster or clock disagreement.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real_robots import real_robot_names


class Window:
    def __init__(self):
        self.last = 0
        self.samples = []
        self.old = 0

    def add(self, stamp, wall, clock):
        if stamp <= self.last:
            self.old += 1
            return
        self.last = stamp
        self.samples.append((wall, (clock-stamp)/1e9))

    def summary(self, robot, stream, start, end):
        # Include silence before the first sample and after the last sample.
        arrivals = [start]+[s[0] for s in self.samples]+[end]
        gaps = sorted(t-u for u,t in zip(arrivals, arrivals[1:]))
        lag = [s[1] for s in self.samples]
        limit = 1.0 if stream == "camera" else .45
        # AMCL normally dates map->odom into the future by transform_tolerance.
        max_age = max(lag) if lag and stream=="map_tf" else max(map(abs,lag),default=None)
        bad = len(lag) < 2 or gaps[-1] > limit or max_age > limit
        return dict(robot=robot, stream=stream, status="CHECK" if bad else "OK",
                    samples=len(lag), rate_hz=len(lag)/(end-start), max_gap_s=gaps[-1],
                    over_limit_gaps=sum(g>limit for g in gaps), warning_s=limit,
                    median_age_s=statistics.median(lag) if lag else None,
                    min_age_s=min(lag,default=None), max_age_s=max(lag,default=None), nonadvancing=self.old)


def issue(row):
    """A healthy receive rate can hide old or future-dated samples."""
    limit = row["warning_s"]
    causes = []
    if row["samples"] < 2:
        causes.append("有效的新数据不足两帧")
    if row["max_gap_s"] > limit:
        causes.append(f"到达间隔超过 {limit:g} s")
    if row["samples"]:
        if row["max_age_s"] > limit:
            causes.append(f"消息最多晚 {row['max_age_s']:.3f} s 到达")
        if row["stream"] != "map_tf" and row["min_age_s"] < -limit:
            causes.append(f"消息时间超前 {-row['min_age_s']:.3f} s")
    return "，".join(causes)


def heading_change(samples):
    """Advisory only. Odom alone cannot distinguish real turning from drift."""
    if len(samples) < 2:
        return None
    x, y, yaw = samples[0]
    if any(not all(map(math.isfinite, p)) or math.hypot(p[0]-x, p[1]-y) > .01 for p in samples):
        return None
    return math.degrees(math.remainder(samples[-1][2]-yaw, math.tau))


def observe(robots, seconds, sim, camera):
    import rclpy
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan
    from nav_msgs.msg import Odometry
    from std_msgs.msg import String
    from tf2_msgs.msg import TFMessage

    rclpy.init(args=[])
    node = rclpy.create_node("lab_link_observer",
             parameter_overrides=[Parameter("use_sim_time", value=sim)])
    fields = ["scan", "odom", "drive_tf", "map_tf"] + (["camera"] if camera else [])
    windows = {(name,topic): Window() for name in robots for topic in fields}

    def push(key, stamp):
        windows[key].add(stamp, time.monotonic(), node.get_clock().now().nanoseconds)

    def ns(m):
        t = m.header.stamp
        return t.sec*10**9+t.nanosec

    def vision(name, m):
        try:
            data = json.loads(m.data)
        except (ValueError, TypeError):
            return
        if (isinstance(data,dict) and data.get("status") in ("LIVE","NO_MARKER")
                and type(data.get("source_stamp_ns")) is int):
            push((name,"camera"),data["source_stamp_ns"])

    frames = {}
    for name in robots:
        frames[(name+"/odom",name+"/base_footprint")] = (name,"drive_tf")
        frames[("map",name+"/odom")] = (name,"map_tf")

    def transform(m):
        for t in m.transforms:
            key = frames.get((t.header.frame_id,t.child_frame_id))
            if key:
                push(key, ns(t))

    headings = {name: [] for name in robots}

    def odom(n,m):
        if m.header.frame_id==n+"/odom" and m.child_frame_id==n+"/base_footprint":
            if ns(m) > windows[n,"odom"].last:
                p, q = m.pose.pose.position, m.pose.pose.orientation
                yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y + q.z*q.z))
                headings[n].append((p.x, p.y, yaw))
            push((n,"odom"),ns(m))

    def scan(n,m):
        if (m.header.frame_id==n+"/base_scan" and
                any(math.isfinite(x) and 0<x and m.range_min<=x<=m.range_max for x in m.ranges)):
            push((n,"scan"),ns(m))

    executor = rclpy.get_global_executor()
    try:
        node.create_subscription(TFMessage, "/tf", transform, 100)
        for name in robots:
            node.create_subscription(Odometry, f"/{name}/odom", lambda m,n=name: odom(n,m), qos_profile_sensor_data)
            node.create_subscription(LaserScan, f"/{name}/scan", lambda m,n=name: scan(n,m), qos_profile_sensor_data)
            if camera:
                node.create_subscription(String, f"/{name}/vision/observations", lambda m,n=name: vision(n,m), 10)
        executor.add_node(node)
        limit = time.monotonic()+4.
        while time.monotonic() < limit and not all(w.samples for w in windows.values()):
            executor.spin_once(timeout_sec=.05)
        for w in windows.values():
            w.samples.clear()
            w.old = 0
        for values in headings.values():
            values.clear()
        start = time.monotonic()
        wall = time.time()
        while time.monotonic() < start+seconds:
            executor.spin_once(timeout_sec=.03)
        end = time.monotonic()
        shift = (time.time() - wall) - (end - start)
        if not sim and abs(shift) > .15:
            print(f"本机系统时间相对计时器跳变 {shift:+.3f} s。"
                  "检查 WSL 与车端时钟，稳定后重测。消息时间差不能直接当作无线延迟。")
        rows = [w.summary(*key,start,end) for key,w in windows.items()]
        for row in rows:
            change = heading_change(headings[row["robot"]]) if row["stream"] == "odom" else None
            row["odom_yaw_change_deg"] = change
            if change is not None and abs(change) >= .5:
                print(f"{row['robot']} 在 {seconds} s 内里程计位置变化不超过 1 cm，朝向变化 {change:+.2f}°。"
                      "若实车静止，留意角度漂移，发车前核对门边余量。")
        return rows
    finally:
        executor.remove_node(node)
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robots-file", default="")
    p.add_argument("--robot-name", default="")
    p.add_argument("--seconds", type=int, default=15, choices=range(2,121), metavar="2..120")
    p.add_argument("--camera", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/links"))
    args = p.parse_args()
    sim = os.environ.get("USE_SIM_TIME")
    if sim == "true" and args.robots_file and not args.robot_name:
        import yaml
        entries = yaml.safe_load(Path(args.robots_file).read_text(encoding="utf-8"))
        robots = [real_robot_names(robot_name=item["robot_name"])[0] for item in entries]
        if not robots or len(set(robots)) != len(robots):
            p.error("Expected distinct SIM names")
    else:
        robots = real_robot_names(args.robots_file,args.robot_name)
    domain = os.environ.get("ROS_DOMAIN_ID","")
    if sim not in ("true","false") or not domain.isdecimal() or not 0<=int(domain)<=232:
        p.error("Set USE_SIM_TIME and ROS_DOMAIN_ID")
    if os.environ.get("ROS_LOCALHOST_ONLY") != ("1" if sim=="true" else "0"):
        p.error("Use ROS_LOCALHOST_ONLY=1 for SIM or 0 for REAL")
    mode = "SIM" if sim=="true" else "REAL"
    print(f"{mode} | domain {domain} | observing {', '.join(robots)} for {args.seconds} s after discovery")
    now = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    rows = observe(robots,args.seconds,sim=="true",args.camera)
    args.out.mkdir(parents=True,exist_ok=True)
    dest = args.out/f"{mode}_{now}.csv"
    with dest.open("x",newline="",encoding="utf-8-sig") as stream:
        out = csv.DictWriter(stream,fieldnames=["mode","domain","window_s",*rows[0]])
        out.writeheader()
        for r in rows:
            out.writerow(dict(mode=mode,domain=domain,window_s=args.seconds,
                              **{k:round(v,5) if isinstance(v,float) else v for k,v in r.items()}))
            print("{robot} {stream:9} {status:5} {rate_hz:5.1f} Hz   max gap {max_gap_s:.3f} s".format(**r))
            if r["status"] != "OK":
                print("  " + issue(r) + "。停车检查设备、时钟和链路后重测。")
    print(dest)
    print("Receipt gaps and clock ages only. This does not certify localisation, camera accuracy or stopping.")
    return int(any(r["status"]!="OK" for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
