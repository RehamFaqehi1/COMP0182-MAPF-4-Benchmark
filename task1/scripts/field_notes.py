"""Read-only station capture. Never publishes a goal or edits the mission config."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
from datetime import datetime, timezone

import yaml

LAB = Path(__file__).resolve().parents[1]
STOPS = ("A", "B1", "P1", "B2", "P2", "B3", "P3")
REFERENCE_FILE = "room_reference.json"


def room_reference(folder, expected):
    """Resolve an explicit, frozen REAL survey. Only geometry can cross sessions."""
    path = folder / REFERENCE_FILE
    if expected.get("mode") != "REAL" or not path.is_file():
        return {}, None
    ref = json.loads(path.read_text())
    if ref["target"] != dict(expected, session=folder.name.removeprefix("REAL_")):
        raise ValueError("参考点绑定的车、场次、域或地图已变化")
    source = ref["source"]
    slot = source["session"]
    stamp = source["stamp"]
    if (not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,31}", slot)
            or not re.fullmatch(r"\d{8}_\d{6}_\d{6}", stamp)
            or folder.name == "REAL_" + slot):
        raise ValueError("无效的参考场次")
    raw = (folder.parent / ("REAL_" + slot) / stamp / "real_mission.yaml").read_bytes()
    if hashlib.sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError("原始点位任务文件已更改，请核实来源")
    original = yaml.safe_load(raw)
    if original.get("room_reference") or original["survey"] != dict(
            robot=source["robot"], domain=source["domain"], session=slot,
            map_sha256=expected["map_sha256"]):
        raise ValueError("仅可复用同图、直接实测的单车点位")
    poses = {}
    for stop in STOPS[1:]:
        room = original["rooms"]["room_" + stop[1]]
        pose = room["view_pose" if stop.startswith("B") else "goal_pose"]
        if not isinstance(pose, list) or len(pose) != 3 or not all(
                type(v) in (int, float) and math.isfinite(v) for v in pose):
            raise ValueError(f"无效的参考坐标 {stop}")
        poses[stop] = pose
    return poses, source


def map_key(path):
    metadata = path.read_bytes()
    image = path.parent / yaml.safe_load(metadata)["image"]
    return hashlib.sha256(metadata + b"\0" + image.read_bytes()).hexdigest()


def centre(values):
    """Aggregate steady map estimates, respecting angle wraparound at ±pi."""
    if len(values) < 5 or not all(len(p) == 3 and all(map(math.isfinite, p)) for p in values):
        raise ValueError("Need five finite map poses")
    x, y, yaw = zip(*values)
    mx, my = statistics.median(x), statistics.median(y)
    a = math.atan2(sum(map(math.sin, yaw)), sum(map(math.cos, yaw)))
    if any(math.hypot(u-mx, v-my) > .03 or abs(math.remainder(b-a, math.tau)) > .08
           for u, v, b in values):
        raise ValueError("Pose is drifting. Check AMCL, wait, then repeat this stop")
    return [round(n, 4) for n in (mx, my, a)]


def watch_camera(node, robot, sim):
    """Reuse the standalone three-frame check while TF and scans settle."""
    from std_msgs.msg import String
    from aruco import ObservationCheck
    check = ObservationCheck(sim)
    def receive(msg):
        check.receive(msg.data, time.monotonic(), node.get_clock().now().nanoseconds)
    node.create_subscription(String, f"/{robot}/vision/observations", receive, 5)
    return check


def live_camera(check, now):
    return len(check.frames) == 3 and now-check.frames[-1][2] <= 1.


def capture(robot, sim, at, labels, *, starting=False):
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from tf2_ros import Buffer, TransformListener
    from mission.field_check import FieldCheck
    from mission.marker_reader import MarkerReader

    own_context = not rclpy.ok()
    if own_context:
        rclpy.init(args=[])
    node = Node("capture_station", parameter_overrides=[Parameter("use_sim_time", value=sim)])
    try:
        node.base_frame = f"{robot}/base_footprint"
        node.position_tolerance_m = .04
        node.heading_tolerance_rad = .10
        node.tf_buffer = Buffer()
        node.tf_listener = TransformListener(node.tf_buffer, node)
        field = node.field = FieldCheck(node)
        camera = watch_camera(node, robot, sim) if starting else None
        if starting or (at == "A" and not sim and os.getenv("FIELD_SESSION")):
            # A stable but misplaced TF should not become the reference start.
            field.watch_resets()
        reader = MarkerReader(node, robot, expected=labels) if at.startswith("B") else None
        if starting:
            # The existing subscriptions can warm up during map discovery.
            # Do this in the same graph as the A measurement, including in SIM.
            from field_map import wait_map
            wait_map(node, Path(os.environ["MAP"]))
        field.await_still()
        samples = {}
        deadline = time.monotonic()+6.
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.05)
            pose = field.check()
            if not field.stopped():
                raise RuntimeError("Robot moved during capture")
            stamp = field.last_pose[0]
            samples[stamp] = pose
            if (len(samples) >= 5 and stamp-min(samples) >= 600_000_000 and
                    (not starting or live_camera(camera,time.monotonic()) and
                     field.wall_guard is not None and field.wall_guard.report["samples"] >= 5)):
                break
        else:
            if starting and not live_camera(camera,time.monotonic()):
                raise RuntimeError("未收到三帧新画面。在 C 窗口勾选 CameraStream 和 Enable ArUco，再重试 start")
            raise RuntimeError("未收齐连续变化的 TF 和雷达数据。核对定位、两端时钟和网络")
        if field.wall_guard is not None:
            field.wall_guard.check(node.get_clock().now().nanoseconds, before_start=True)
        if starting:
            from fit_initial_pose import check_graph
            check_graph(node, robot, watching_resets=True)
        position = centre(list(samples.values()))
        result = dict(pose=position, tf_samples=len(samples), tf_span_s=round((max(samples)-min(samples))/1e9, 3))
        if starting:
            result.update(camera_stamps_ns=[s[0] for s in camera.frames], localisation=field.wall_guard.report)
            print(f"PASS  已停稳，{field.wall_guard.report['samples']} 帧雷达对图、里程计、TF 和三帧相机均已核对")
        if reader:
            reader.monitor = lambda: field.check(position)
            sign = reader.read_marker()
            if sign is None:
                raise RuntimeError("No unambiguous sign. Check the view and RViz CameraStream")
            field.check(position)
            result.update(marker_id=sign[0], label=sign[1], image_stamps_ns=reader.stamps)
        return result
    finally:
        node.destroy_node()
        if own_context:
            rclpy.try_shutdown()


def candidate(notes, fruit, labels, *, reference=None):
    # Referenced positions are not captures. Never invent marker evidence.
    reference = reference or {}
    if (reference and ("A" not in notes or not set(reference) <= set(STOPS[1:])
                       or set(notes) & set(reference)
                       or any(n["mode"] != "REAL" for n in notes.values()))):
        raise ValueError("只有本场实测起点和缺少的房间坐标可以组合")
    if (set(notes) | set(reference)) != set(STOPS) or not all(n["success"] for n in notes.values()):
        raise ValueError("Need successful A, B1, P1, B2, P2, B3 and P3 captures")
    if any(len({r[k] for r in notes.values()}) != 1 for k in ("map_sha256", "robot", "domain", "mode")):
        raise ValueError("Mixed maps, robots, domains or modes. Do not merge surveys")
    if fruit not in labels.values():
        raise ValueError("Check the assigned target fruit")
    ids = set()
    for i in (1, 2, 3):
        if f"B{i}" in reference:
            continue
        view = notes[f"B{i}"]
        marker = view["marker_id"]
        stamps = view["image_stamps_ns"]
        if (marker in ids or labels.get(marker) != view["label"] or len(stamps) < 3
                or stamps != sorted(set(stamps)) or stamps[0] <= 0):
            raise ValueError(f"B{i}: check repeated sign, label or image timestamps")
        ids.add(marker)
    poses = {**reference, **{k: v["pose"] for k, v in notes.items()}}
    rooms = {}
    for i in (1, 2, 3):
        view, goal = poses[f"B{i}"], poses[f"P{i}"]
        if math.dist(view[:2], goal[:2]) < .30:
            raise ValueError(f"B{i} and P{i} must be at least 0.30 m apart")
        rooms[f"room_{i}"] = dict(view_pose=view, goal_pose=goal)
    if len(ids) == 3 and sum(labels[i] == fruit for i in ids) != 1:
        raise ValueError("Target was not uniquely observed during the survey")
    return dict(start_pose=notes["A"]["pose"], target_fruit=fruit, rooms=rooms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["capture", "assemble"])
    parser.add_argument("--session", required=True)
    parser.add_argument("--at", choices=(*STOPS, "S1", "S2"))
    parser.add_argument("--fruit")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,50}", args.session):
        parser.error("Set a short, new SESSION for this map and robot, e.g. slot1")
    if os.environ.get("USE_SIM_TIME") not in ("true", "false"):
        parser.error("Choose USE_SIM_TIME=true or false")
    sim = os.environ["USE_SIM_TIME"] == "true"
    mode = "SIM" if sim else "REAL"
    robot, domain = os.environ.get("ROBOT_NAME"), os.environ.get("ROS_DOMAIN_ID")
    if os.environ.get("ROS_LOCALHOST_ONLY") != ("1" if sim else "0"):
        parser.error("Use ROS_LOCALHOST_ONLY=1 for SIM or 0 for REAL")
    key = map_key(Path(os.environ["MAP"]))
    if not sim and key == map_key(LAB / "maps/arena.yaml"):
        parser.error("Select the approved physical map for REAL")
    folder = LAB / "logs/poses" / f"{mode}_{args.session}"
    config = (LAB / "config") / ("static/sim_task.yaml" if sim else "real_mission.yaml")
    template = yaml.safe_load(config.read_text())
    labels = {int(k): v for k, v in template["marker_id_to_fruit"].items()}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    if args.action == "capture":
        if not args.at or not re.fullmatch(r"tb_[A-Za-z0-9_]+", robot or ""):
            parser.error("Provide the robot name and AT=A, B1, P1, B2, P2, B3, P3, S1 or S2")
        folder.mkdir(exist_ok=True, parents=True)
        dest = folder / f"{args.at}_{stamp}.json"
        note = dict(mode=mode, robot=robot, domain=domain, map_sha256=key, station=args.at,
                    utc=stamp, success=False, reason="interrupted")
        try:
            measured = capture(robot, sim, args.at, labels, starting=(
                args.at=="A" and not sim and os.getenv("FIELD_START")=="1"))
            if not sim and os.environ.get("FIELD_SESSION"):
                from field_map import station_clearance
                ok = station_clearance(Path(os.environ["MAP"]), {args.at: measured["pose"]})[args.at]
                measured["map_footprint_clear"] = ok
                if not ok:
                    print(f"CHECK {args.at} 带余量的车身与已知墙或未知区域重叠。保留采点记录，"
                          "停车核对地图、车头方向和实际位置。请勿直接发车。")
                    if args.at in ("S1", "S2"):
                        print("这里按常规车身提示。双车直行过门会按实测朝向和进出路线另算，先看过门预览。")
                    if args.at == "A":
                        from field_map import read_map, start_hint
                        info, pixels, _ = read_map(Path(os.environ["MAP"]))
                        hint = start_hint(info, pixels, measured["pose"])
                        if hint:
                            print(hint)
                if args.at.startswith("B"):
                    from field_map import reading_hint
                    for line in reading_hint(Path(os.environ["MAP"]),{args.at:measured["pose"]}):
                        print(line)
            note.update(**measured, success=True, reason="")
            p = note["pose"][:2] if args.at.startswith("S") else note["pose"]
            print(args.at, p, note.get("marker_id", ""), note.get("label", ""))
        except (RuntimeError, ValueError) as error:
            note["reason"] = str(error)
            raise
        finally:
            with dest.open("x") as f:
                json.dump(note, f, indent=2, allow_nan=False)
            print("Saved", dest)
    else:
        from mission.node import mission_goals
        notes = {}
        expected = dict(robot=robot, domain=domain, map_sha256=key, mode=mode)
        available, source = room_reference(folder, expected)
        borrowed = {}
        for at in STOPS:
            records = sorted(folder.glob(f"{at}_*.json"))
            if not records:
                if at in available:
                    borrowed[at] = available[at]
                    continue
                parser.error(f"Missing AT={at}")
            note = json.loads(records[-1].read_text())
            if (not note["success"] or note["station"] != at or note["mode"] != mode
                    or note["map_sha256"] != key or note["robot"] != robot or note["domain"] != domain):
                parser.error(f"Check {at} for the selected map, robot and domain. Repeat that stop if needed")
            notes[at] = note
        proposed = {} if sim else dict(template)
        proposed.update(candidate(notes, args.fruit, labels, reference=borrowed))
        if borrowed:
            from field_map import station_clearance
            if not all(station_clearance(Path(os.environ["MAP"]), borrowed).values()):
                parser.error("参考点与当前带余量的车身冲突，请核对地图和点位")
            proposed["room_reference"] = dict(source=source, stations=sorted(borrowed))
            print("复用坐标", source["session"], *sorted(borrowed), "。目标按本轮指定，门牌由本车重读。")
        if not sim:
            proposed["survey"] = dict(robot=robot, domain=domain, map_sha256=key, session=args.session)
        new = folder / stamp
        new.mkdir()
        target = new / ("sim_mission.yaml" if sim else "real_mission.yaml")
        target.write_text(yaml.safe_dump(proposed, sort_keys=False), encoding="utf-8")
        mission_goals(new, sim=sim)
        print(f"Review {target}. The active configuration is unchanged.")
        if not sim:
            print(f"Use MISSION_DIR={new.relative_to(LAB)} in the configuration check and mission commands.")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, OSError, RuntimeError, yaml.YAMLError) as exc:
        raise SystemExit(str(exc)) from exc
