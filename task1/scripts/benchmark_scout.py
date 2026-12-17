"""Gazebo on a measured-map replica. No ROS traffic leaves the private namespace.

The judge records independent Gazebo ground truth. Only the world receives
the sign permutation and start. AMCL is initially unseeded. The mission sees
a pose from perception, ordinary survey poses and the requested fruit.
"""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import yaml

from benchmark_gazebo_locate import (
    LAB,
    CAR,
    DEFAULT,
    stage,
    partitions,
    start_cases,
    SimLaunch,
    amcl_trial,
    private_gazebo,
    simulation_routers,
    check_isolation,
)
from field_map import occupancy, read_map, subdivide, track_margins, footprint_halves
from global_localisation import Atlas, delta
from benchmark_localisation import BOXES, CENTRE, FRAME, ROTATION

PADDED_HALF = footprint_halves()[1]


def world_margin(track, half=PADDED_HALF, *, shift_cm=0):
    """Smallest sampled separating-axis gap to Gazebo boxes for a padded square.

    Signed lower bound, not a continuous collision test. Depends only on the
    physics world and the independent judge, never on AMCL or the map raster.
    """
    t = np.asarray(track)
    xy = (t[:, 1:3] - CENTRE) @ FRAME
    a = t[:, 3] - ROTATION
    c, s = np.cos(a), np.sin(a)
    footprint = half * (abs(c) + abs(s))
    low, high = BOXES[0, :2], BOXES[0, 2:]
    spare = np.min(np.minimum(xy - low, high - xy), axis=1) - footprint
    for x0, y0, x1, y1 in partitions(shift_cm):
        dx, dy = (xy - [(x0 + x1) / 2, (y0 + y1) / 2]).T
        w, h = (x1 - x0) / 2, (y1 - y0) / 2
        gap = np.maximum.reduce(
            [
                abs(dx) - w - footprint,
                abs(dy) - h - footprint,
                abs(dx * c + dy * s) - half - w * abs(c) - h * abs(s),
                abs(dx * s - dy * c) - half - w * abs(s) - h * abs(c),
            ]
        )
        spare = np.minimum(spare, gap)
    return float(spare.min())


def place_start(base, offset_cm):
    """Change the private world's initial pose only, in forward/left axes."""
    x, y, a = base
    f, l = (v / 100 for v in offset_cm)
    return [x+f*math.cos(a)-l*math.sin(a), y+f*math.sin(a)+l*math.cos(a), a]


def setup(box, args):
    stage(box, True, shift_cm=args.shift_cm)
    path = subdivide(DEFAULT, box / "arena", 3)
    info, pixels, key = read_map(path)
    survey = yaml.safe_load(args.survey.read_text())
    if survey["survey"]["map_sha256"] != key:
        raise ValueError("采点和仿真使用的组内地图不一致")
    task_path = box / "config/static/sim_task.yaml"
    task = yaml.safe_load(task_path.read_text())
    base = [0.68 if args.side == "right" else -0.63, -0.96, math.pi / 2]
    if args.jitter is not None:
        starts = start_cases(info, pixels, np.random.default_rng(args.jitter), 2, pair=False)
        p = next(p for name, p in starts if name.startswith(args.side))
        base = [*((p[:2]-CENTRE)@FRAME).tolist(), p[2]-ROTATION]
    if args.place_cm:
        base = place_start(base, args.place_cm)
        if world_margin([[0., *(CENTRE + FRAME @ base[:2]), base[2]+ROTATION]],
                        shift_cm=args.shift_cm) <= 0:
            raise ValueError("仿真摆位与隔板重叠，未生成任务")
    task["start"]["pose_arena"] = base
    placements = task["markers"]["placements"]
    ids = [placements["B" + i]["id"] for i in args.order]
    for i, marker in enumerate(ids, 1):
        placements[f"B{i}"]["id"] = marker
    task_path.write_text(yaml.safe_dump(task))
    expected = "room_" + str(1 + [task["marker_id_to_fruit"][k] for k in ids].index(args.fruit))
    scenario = dict(
        engine="Gazebo Classic",
        world="team-wall approximation",
        side=args.side,
        shift_cm=args.shift_cm,
        jitter=args.jitter,
        place_cm=args.place_cm,
        policy="survey" if args.baseline else "ordered" if args.scout_123 else "scout",
        map_sha256=key,
        expected_ids=ids,
        expected_room=expected,
        target=args.fruit,
        turns=args.turns,
    )
    if args.b1:
        scenario.update(policy="b1", expected_room="B1", target=None)
    (box / "scenario.json").write_text(json.dumps(scenario, indent=2))
    (box / "exercises").symlink_to(LAB / "exercises", target_is_directory=True)
    return path, info, pixels, scenario, survey["rooms"]


def short_leg(box, estimate, b1, key):
    """Run Lab 9's actual preview and drive, with SIM inputs in this run only."""
    # first_leg derives its log root from field_notes.__file__. Keep both
    # scripts and the two SIM inputs private, even for concurrent rehearsals.
    leg = box / "short"
    (leg / "scripts").mkdir(parents=True)
    for name in ("field_notes.py", "first_leg.py"):
        shutil.copy2(LAB / "scripts" / name, leg / "scripts" / name)
    (leg / "config/static").mkdir(parents=True)
    for name in ("nav_tuning.yaml", "static/sim_task.yaml"):
        shutil.copy2(LAB / "config" / name, leg / "config" / name)
    poses = leg / "logs/poses/SIM_arena"
    poses.mkdir(parents=True)
    for station, pose, source in (("A", estimate, "localisation"), ("B1", b1, "survey")):
        sample = dict(
            mode="SIM",
            robot=CAR,
            domain=os.environ["ROS_DOMAIN_ID"],
            map_sha256=key,
            session="arena",
            station=station,
            pose=pose,
            source=source,
            success=True,
        )
        (poses / f"{station}_input.json").write_text(json.dumps(sample, allow_nan=False))
    return [
        "bash",
        "-ec",
        'python3 "$1" preview --session arena && exec python3 "$1" drive --session arena',
        "sim-b1",
        str(leg / "scripts/first_leg.py"),
    ]


def evaluate(box, report, states, info, pixels, rooms):
    short = report["policy"] == "b1"
    files = sorted(
        box.glob("short/logs/first_leg/SIM_arena/*/attempt.json" if short else "logs/missions/SIM_*.json")
    )
    if not files:
        raise RuntimeError("没有本轮任务记录")
    data = json.loads(files[-1].read_text())
    guard = data.get("localisation", {})
    signs = data["signs"]
    times = [t for sign in signs for t in sign["image_stamps_ns"]]
    by_room = {s["room"]: s["marker_id"] for s in signs}
    correct = {f"room_{i}": marker for i, marker in enumerate(report["expected_ids"], 1)}
    if short:
        correct = {"B1": report["expected_ids"][0]}
    final = states[-1][1:]
    goal = rooms["room_1"]["view_pose"] if short else rooms[report["expected_room"]]["goal_pose"]
    err, yaw = delta(final, goal)
    margin = min(track_margins(info, pixels, (p[1:] for p in states), PADDED_HALF))
    report.update(
        signs=by_room,
        wall_checks=guard.get("samples", 0),
        chosen=data.get("chosen"),
        duration_s=data.get("duration_s"),
        min_world_margin_m=world_margin(states,shift_cm=report.get("shift_cm",0)),
        max_truth_gap_s=max(np.diff(np.array(states)[:, 0]), default=0.0),
        end_error_m=err,
        end_error_deg=math.degrees(yaw),
        min_map_margin_m=margin,
        elapsed_sim_s=states[-1][0] - states[0][0],
        evidence=str(files[-1].relative_to(box)),
        path_length_m=sum(math.dist(a[1:3], b[1:3]) for a, b in zip(states, states[1:])),
    )
    if not data["success"]:
        raise RuntimeError(data.get("reason") or "任务未完成")
    if (
        data["mode"] != "SIM"
        or report["wall_checks"] < 2
        or guard.get("failure")
        or len(signs) != len(correct)
        or by_room != correct
        or report["min_world_margin_m"] <= 0
        or report["max_truth_gap_s"] > 0.55
        or any(len(s["image_stamps_ns"]) < 3 for s in signs)
        or times != sorted(set(times))
        or not times
        or times[0] <= 0
        or data.get("chosen") != report["expected_room"]
        or len(data["arrivals"]) != (1 if short else 4)
        or ("scout" in data) != (report["policy"] in ("ordered", "scout"))
        or err > 0.15
        or yaw > (0.25 if short else 0.35)
        or (report["policy"] != "scout" and [s["room"] for s in signs] != list(correct))
    ):
        raise RuntimeError("读牌、停车结果或仿真真值复核未通过")
    report["success"] = True


def inject_slip(sim, proc, node, states, report, info, pixels):
    """One discontinuous displacement of the Gazebo model, in the private judge only."""
    check_isolation()
    import rclpy
    from gazebo_msgs.srv import SetEntityState

    service = node.create_client(SetEntityState, "/judge/set_entity_state")
    if not service.wait_for_service(timeout_sec=5):
        raise RuntimeError("仿真评测服务未启动")
    sim.wait(lambda: len(states) >= 2, "已取得仿真起点")
    origin = states[0][1:3]
    sim.wait(
        lambda: proc.poll() is not None or math.dist(states[-1][1:3], origin) >= 0.14,
        "检查故障注入位置",
        90,
    )
    t, x, y, yaw = states[-1]
    if proc.poll() is not None:
        # Preserve the actual cause of an earlier launch/goal failure in evaluate().
        return
    if math.dist((x, y), origin) > 0.19:
        raise RuntimeError("未在预期位置出发，取消故障演练")
    points = [(x - s * math.cos(yaw), y - s * math.sin(yaw), yaw) for s in np.linspace(0.0, 0.12, 13)]
    if world_margin([[t, *p] for p in points]) <= 0 or min(track_margins(info, pixels, points, PADDED_HALF)) <= 0:
        raise RuntimeError("仿真瞬移区间墙距不足，中止本轮")
    request = SetEntityState.Request()
    request.state.name, request.state.reference_frame = CAR, "world"
    pose = request.state.pose
    pose.position.x, pose.position.y, pose.position.z = *points[-1][:2], 0.012
    pose.orientation.z, pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    check_isolation()
    reply = service.call_async(request)
    rclpy.spin_until_future_complete(node, reply, timeout_sec=4.0)
    if not reply.done() or not reply.result().success:
        raise RuntimeError("Gazebo 未确认位移")
    report["slip"] = dict(before_s=t, jump_m=-0.12)
    print("仅在 Gazebo 将模型向后平移 12 cm。定位和导航节点不接收真值。", flush=True)


def check_interruption(data, report, states):
    """Reject missed jumps, unrelated navigation errors and unverified stops."""
    guard = data.get("localisation", {})
    slip = report["slip"]
    jumps = [b[0] for a, b in zip(states, states[1:]) if 0.09 < math.dist(a[1:3], b[1:3]) < 0.15]
    stamp = guard.get("stamp_ns", 0) / 1e9
    if (
        data["mode"] != "SIM"
        or data["success"]
        or data["arrivals"]
        or data["signs"]
        or not guard.get("failure")
        or max(guard.get("longest_drift", 0), guard.get("worst_streak", 0)) < 4
        or data.get("cancel_acknowledged") is not True
        or data.get("stop_observed") is not True
        or len(jumps) != 1
        or not slip["before_s"] < jumps[0] <= stamp <= states[-1][0]
        or report["max_truth_gap_s"] > 0.55
        or report["min_world_margin_m"] <= 0
    ):
        raise RuntimeError("未核实位移、雷达告警、取消回执和停稳反馈，请检查任务日志")
    slip.update(observed_s=jumps[0], alarm_s=stamp, alarm_delay_s=round(stamp - jumps[0], 3))


def recover(sim, box, report, states, atlas, path, info, pixels):
    check_isolation()
    data = json.loads((box / report["evidence"]).read_text())
    check_interruption(data, report, states)
    from concurrent.futures import ThreadPoolExecutor
    from rclpy.executors import SingleThreadedExecutor

    # Keep the independent observer alive throughout shutdown and localisation.
    # No truth coordinates are passed to the locating node.
    stopped = states[-1]
    observer = SingleThreadedExecutor()
    observer.add_node(sim.node)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            close = pool.submit(sim.stop, "nav")
            while not close.done():
                observer.spin_once(timeout_sec=0.04)
            close.result()
            fit = pool.submit(amcl_trial, box, 1, atlas, path, report["map_sha256"], info, pixels, "auto")
            while not fit.done():
                observer.spin_once(timeout_sec=0.04)
            attempt = fit.result()
    finally:
        observer.remove_node(sim.node)
        observer.shutdown()
    (box / "recovery.json").write_text(json.dumps(attempt, indent=2, ensure_ascii=False))
    last_sample = states[-1][0]
    sim.wait(lambda: states[-1][0] >= last_sample + 0.6, "复查停车位置")
    report["max_truth_gap_s"] = float(np.diff([s[0] for s in states]).max())
    report["min_world_margin_m"] = world_margin(states)
    if report["max_truth_gap_s"] > 0.55 or report["min_world_margin_m"] <= 0:
        raise RuntimeError("恢复期间缺少连续的仿真真值或墙距不足")
    if not attempt["accepted"]:
        raise RuntimeError("已取消导航，重新定位未通过。" + attempt.get("reason", ""))
    if any(
        e > 0.01 or yaw > math.radians(2)
        for e, yaw in (delta(row[1:], stopped[1:]) for row in states if row[0] >= stopped[0])
    ):
        raise RuntimeError("恢复定位期间仿真车未保持静止")
    error, yaw = delta(attempt["checked"]["pose"], states[-1][1:])
    if error > 0.05 or yaw > math.radians(5):
        raise RuntimeError("重新定位超出仿真验收范围")
    report["slip"].update(
        verified=True,
        stop_confirmed_by_s=stopped[0],
        recovery_checked_s=states[-1][0],
        error_m=error,
        error_deg=math.degrees(yaw),
        locate_s=attempt["elapsed_s"],
    )
    report["reason"] = data["reason"]
    print("PASS  取消导航、停车、重新定位通过。没有自动续跑，未记为 B1 达成。", flush=True)


def review_window(sim, step, path, message, action):
    """Pause this SIM only. A closed window or timeout never starts a drive."""
    check_isolation()
    import tkinter as tk
    from PIL import Image, ImageTk

    try:
        window = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError("请在可打开图形窗口的 WSL 内运行分步演练") from exc
    decided = []
    try:
        window.title(f"Gazebo | {CAR} | {step} / 2")
        window.configure(bg="white")
        width = min(1080, window.winfo_screenwidth()-50)
        height = max(180, window.winfo_screenheight()-275)
        with Image.open(path) as source:
            source.thumbnail((width, height), Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS)
            photo = ImageTk.PhotoImage(source)
        font = ("Droid Sans Fallback", 11)
        heading = ("定位", "路线")[step-1]
        title = f"隔离仿真   /   第 {step} 步，共 2 步     核对{heading}     ·     未连接真车"
        tk.Label(window, text=title, anchor="w", font=font, bg="#123745", fg="white",
                 padx=18, pady=9).pack(fill="x")
        tk.Label(window, image=photo, bg="white").pack()
        tk.Label(window, text=message, anchor="w", justify="left", wraplength=min(width-38,850),
                 font=font, bg="white", fg="#123745", padx=18, pady=6).pack(fill="x")
        bar = tk.Frame(window, bg="#eef4f4", padx=14, pady=10)
        bar.pack(fill="x")
        def cancel(*_):
            decided.append(False)
        window.bind("<Escape>", cancel)
        window.protocol("WM_DELETE_WINDOW", cancel)
        tk.Button(bar, text="退出练习   Esc", command=cancel, font=font,
                  relief="flat", padx=12, pady=5, bg="#dde7e9", fg="#123745").pack(side="left")
        if action:
            tk.Button(bar, text=action, command=lambda: decided.append(True), font=font,
                      relief="flat", padx=15, pady=5, bg="#086b59", fg="white",
                      activebackground="#0a594b", activeforeground="white").pack(side="right")
        window.update_idletasks()
        window.geometry(f"+{max(0,(window.winfo_screenwidth()-window.winfo_reqwidth())//2)}"
                        f"+{max(0,(window.winfo_screenheight()-window.winfo_reqheight())//2-20)}")
        window.lift()
        print(f"演练 {step}/2 · {message}  看图后点击按钮继续。关闭、Esc 或等待五分钟会退出。",flush=True)
        def answered():
            window.update()
            return bool(decided)
        sim.wait(answered, heading+"窗口已关闭", timeout=300)
        if not decided[0]:
            raise RuntimeError("本次练习已退出，未发送导航目标")
    finally:
        window.destroy()


def sim_observer(node, start, settings, *, first_only, scout=False):
    """Use the field's five-scan sampler and unmodified live simulated costmap."""
    from check_mission_config import read_grid
    from scan_fit import sampler
    from route_watch import stationary_preview

    source = Path(os.environ["MAP"])
    sample = sampler(node, CAR, source, watch_resets=True)
    plan = stationary_preview(settings, {"start": start}, "corridor",
                              first_only=first_only, scout=scout)
    def observe():
        obs = {}
        pose, hits, ts = sample(obs)
        grid = read_grid(node,CAR)
        header = grid.header.stamp
        obs.update(pose=pose, hits=hits, stamps=ts, map_ns=header.sec*10**9+header.nanosec)
        result = plan(grid, obs)
        result.update(robot=CAR, mode="SIM")
        return grid, result, obs
    return observe


def guided_route(box, sim, node, start, rooms, args):
    from check_mission_config import save_preview
    from route_watch import watch, advice, recent
    import time

    settings = (args.fruit, {k:v["view_pose"] for k,v in rooms.items()},
                {k:v["goal_pose"] for k,v in rooms.items()})
    take = sim_observer(node, start, settings, first_only=args.b1, scout=not (args.b1 or args.baseline))
    start_time = time.monotonic()
    grid,result,obs = watch(take, Path(os.environ["MAP"]))
    recent(obs,node.get_clock().now().nanoseconds,time.monotonic()-start_time)
    folder=box/"guided"
    save_preview(grid,result,folder,observation=obs)
    print("\n".join(advice(result["watch"])),flush=True)
    text = ("看 A 到 B1 能否穿过门口，箭头是否对着牌。只开到 B1，读牌后停车。"
            if args.b1 else f"目标 {args.fruit}。左图是读牌顺序，右图是停车备选。认完三张牌后只进一个房间。")
    if not result["ready"]:
        text = "这次预览未通过。请看图和终端里的受阻原因。"
    review_window(sim,2,folder/"routes.png",text,
                  "核对完毕，复核并启动仿真车" if result["ready"] else None)
    if not result["ready"]:
        raise RuntimeError("仿真预览未通过，不发车")
    os.environ["LAB7_SIM_REVIEW"]="1"


def door_test(box, sim, node, states, report, start, b1):
    """The judge changes one physical Gazebo object. Never edit a grid or dispatch a goal."""
    check_isolation()
    from gazebo_msgs.srv import SpawnEntity, DeleteEntity
    from check_mission_config import save_preview
    from route_watch import watch, advice, recent
    import time

    source = Path(os.environ["MAP"])
    observe = sim_observer(node, start, (None,{"room_1":b1}), first_only=True)
    here = CENTRE + FRAME @ [.69, -.48]
    part = "<geometry><box><size>0.18 0.18 0.30</size></box></geometry>"
    create = SpawnEntity.Request()
    create.name = "practice_block"
    create.xml = (
        f"<sdf version='1.6'><model name='practice_block'><static>true</static><link name='box'>"
        f"<collision name='body'>{part}</collision><visual name='body'>{part}</visual>"
        "</link></model></sdf>"
    )
    pose = create.initial_pose
    pose.position.x, pose.position.y, pose.position.z = *here, .15
    pose.orientation.z, pose.orientation.w = math.sin(ROTATION/2), math.cos(ROTATION/2)

    def change(service, name, request):
        client = node.create_client(service, "/"+name)
        try:
            if not client.wait_for_service(timeout_sec=4.):
                raise RuntimeError("仿真缺少服务 "+name)
            reply = client.call_async(request)
            sim.wait(reply.done, "Gazebo "+name, 8)
            if not reply.result().success:
                raise RuntimeError("改变仿真物体失败 "+reply.result().status_message)
        finally:
            node.destroy_client(client)

    report.update(policy="stationary_obstruction", no_dispatch=True, checks={})
    images = {}
    for label in ("clear", "blocked", "recovery"):
        if label=="blocked":
            change(SpawnEntity,"spawn_entity",create)
        count=0
        def take():
            nonlocal count
            if label=="recovery" and count==1:
                change(DeleteEntity,"delete_entity",DeleteEntity.Request(name=create.name))
            count+=1
            return observe()
        began = time.monotonic()
        grid, result, obs = watch(take,source)
        recent(obs,node.get_clock().now().nanoseconds,time.monotonic()-began)
        images[label]=(grid,result,obs)
        checks = result["watch"]
        report["checks"][label]=[s["solved"] for s in checks["samples"]]
        for line in advice(checks):
            print(line, flush=True)
    if not states:
        raise RuntimeError("没有收到 Gazebo 位置")
    report["drift_m"] = max(math.dist(p[1:3],states[0][1:3]) for p in states)
    for label, (grid,result,obs) in images.items():
        save_preview(grid,result,box/label,observation=obs)
        print(label,box/label/"routes.png")
    block = images["blocked"][1]["watch"]
    recovered = images["recovery"][1]["watch"]
    evidence=[m for s in block["samples"] for m in s["marks"] if m["hits"]>=3]
    report["marked_m"] = min((math.dist(m["xy"],here) for m in evidence),default=None)
    if not (images["clear"][1]["ready"] and not block["accepted"] and
            not any(report["checks"]["blocked"]) and evidence and report["marked_m"]<.16 and
            recovered["accepted"] and not report["checks"]["recovery"][0] and report["drift_m"]<.01):
        raise RuntimeError("未同时证实原路可通、实物阻塞、撤出后连续两次恢复和全程静止")
    report.update(success=True,reason="")


def exercise(box, args, report):
    check_isolation()
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data
    from gazebo_msgs.msg import ModelStates

    path, info, pixels, scenario, rooms = setup(box, args)
    report.update(scenario)
    os.environ.update(
        ROS_LOG_DIR=str(box / "ros"),
        MAP=str(path),
        LAB7_ARENA_SIM="1",
        LAB7_ANGLED_CORRIDOR="1",
        LAB7_ROUTE="corridor",
        REAL_SPEED="0.07",
        USE_SIM_TIME="true",
        ROBOT_NAME=CAR,
        LAB7_TURN_PROGRESS=str(int(args.turns)),
        LAB7_SCOUT="123" if args.scout_123 else str(int(not (args.baseline or args.b1))),
    )
    os.environ["PYTHONPATH"] = str(LAB / "scripts") + os.pathsep + os.environ.get("PYTHONPATH", "")
    rclpy.init(args=[])
    node = Node("search_judge", parameter_overrides=[Parameter("use_sim_time", value=True)])
    states = []

    def receive(msg):
        if CAR not in msg.name:
            return
        t = node.get_clock().now().nanoseconds / 1e9
        if t <= 0 or (states and t - states[-1][0] < 0.09):
            return
        p = msg.pose[msg.name.index(CAR)]
        q = p.orientation
        states.append(
            [
                t,
                p.position.x,
                p.position.y,
                math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)),
            ]
        )

    node.create_subscription(ModelStates, "/judge/model_states", receive, qos_profile_sensor_data)
    sim = SimLaunch(box, node)
    start, wait, active = sim.start, sim.wait, sim.active
    try:
        start(
            "gazebo",
            [
                "ros2",
                "launch",
                "./launch/sim.launch.py",
                "robot_name:=" + CAR,
                "gui:=false",
                "camera_transport:=h264",
            ],
            box,
        )
        wait(lambda: len(states) >= 10, "仿真车已就位")
        start(
            "amcl",
            [
                "ros2",
                "launch",
                "./launch/amcl.launch.py",
                "robot_name:=" + CAR,
                "map_file:=" + str(path),
                "use_sim_time:=true",
                "seed_start:=false",
            ],
        )
        active("amcl")
        atlas = Atlas(info, occupancy(info, pixels), signed_recheck=True)
        bay = ("a1" if args.side == "right" else "a2") if args.bay_hint else None
        report["bay"] = bay
        fit = amcl_trial(box, 0, atlas, path, scenario["map_sha256"], info, pixels,
                         False if bay else "auto", bay=bay)
        (box / "locate.json").write_text(json.dumps(fit, indent=2, ensure_ascii=False))
        if not fit.get("accepted"):
            raise RuntimeError("未能自主定位。" + fit.get("reason", ""))
        guessed = fit["checked"]["pose"]
        # Robot begins from the sensor estimate. Never feed back judge data.
        (box / "config/sim_mission.yaml").write_text(
            yaml.safe_dump(dict(start_pose=guessed, target_fruit=args.fruit, rooms=rooms))
        )
        err, yaw = delta(guessed, states[-1][1:])
        report.update(locate_error_m=err, locate_error_deg=math.degrees(yaw), locate_s=fit["elapsed_s"])
        if err > 0.05 or yaw > math.radians(5):
            raise RuntimeError("仿真评测发现定位超出 5 cm 或 5°，结束本次实验")
        if args.guided:
            report.update(guided=True, no_dispatch=True)
            review_window(sim,1,box/"estimate_0"/(CAR+".png"),
                          f"雷达和 AMCL 估计位置 ({guessed[0]:+.2f}, {guessed[1]:+.2f}) m，朝向 {math.degrees(guessed[2]):+.1f}°。"
                          "左图是定位结果，右图是备选。观察激光点是否贴墙。下一步只开 RViz、导航和连续预览。",
                          "核对完毕，打开路线图")
        start(
            "rviz",
            [
                "ros2",
                "launch",
                "./launch/rviz.launch.py",
                "robot_name:=" + CAR,
                "fixed_frame:=map",
                "use_sim_time:=true",
            ],
        )
        if bay:
            # Exercise the same one-shot capture as 'start' before creating
            # any Nav2 nodes. Its only inputs are ordinary ROS topics.
            from field_notes import capture
            wait(lambda: "decoding with h264" in (box/"rviz.log").read_text(errors="replace").lower(),
                 "相机解码已开启")
            report["start_check"] = capture(CAR, True, "A", {}, starting=True)
            guessed = report["start_check"]["pose"]
            (box/"config/sim_mission.yaml").write_text(
                yaml.safe_dump(dict(start_pose=guessed, target_fruit=args.fruit, rooms=rooms))
            )
        start(
            "nav", ["ros2", "launch", "./launch/nav.launch.py", "robot_name:=" + CAR, "use_sim_time:=true"]
        )
        active("nav")
        if not bay:
            wait(
                lambda: "decoding with h264" in (box / "rviz.log").read_text(errors="replace").lower(),
                "相机解码已开启",
            )
        states.clear()
        if args.obstruction:
            return door_test(box,sim,node,states,report,guessed,rooms["room_1"]["view_pose"])
        if args.guided:
            guided_route(box,sim,node,guessed,rooms,args)
            states.clear()
            report.update(no_dispatch=False)
        if args.b1:
            command = short_leg(box, guessed, rooms["room_1"]["view_pose"], scenario["map_sha256"])
        else:
            command = [
                "ros2",
                "run",
                "mission",
                "autonomous_search.py",
                "--ros-args",
                "-r",
                "__ns:=/" + CAR,
                "-p",
                "robot_name:=" + CAR,
                "-p",
                "use_sim_time:=true",
            ]
        proc = start("mission", command, box)
        if args.slip:
            inject_slip(sim, proc, node, states, report, info, pixels)
        wait(lambda: proc.poll() is not None, "任务程序结束", 400)
        if not states:
            raise RuntimeError("没有收到仿真真值")
        try:
            evaluate(box, report, states, info, pixels, rooms)
        except RuntimeError:
            if not (args.slip and proc.returncode and report.get("evidence") and "slip" in report):
                raise
            return recover(sim, box, report, states, atlas, path, info, pixels)
        if args.slip:
            report["success"] = False
            if "slip" not in report:
                raise RuntimeError("未观察到注入时机，本轮不计作故障演练")
            raise RuntimeError("位移后仍然完成了任务，故障验收未通过")
        if proc.returncode:
            report["success"] = False
            raise RuntimeError("仿真进程异常")
    finally:
        sim.close()
        (box / "truth.json").write_text(json.dumps(states))
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--zenoh", action="store_true", help="use two private Zenoh routers")
    parser.add_argument("--survey", type=Path, required=True)
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--order", choices=("123", "132", "213", "231", "312", "321"), default="312")
    parser.add_argument("--fruit", choices=("apple", "banana", "strawberry"), default="apple")
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--baseline", action="store_true")
    policy.add_argument("--b1", action="store_true", help="Lab 9 short run stopping at B1")
    policy.add_argument("--scout-123", action="store_true")
    parser.add_argument("--turns", action="store_true")
    parser.add_argument("--bay-hint", action="store_true", help="declare the selected start side to the locator")
    parser.add_argument("--jitter", type=int, metavar="SEED", help="vary start by up to 5 cm per axis and 12 degrees")
    parser.add_argument("--place-cm", type=int, nargs=2, metavar=("FORWARD","LEFT"),
                        help="adjust only Gazebo placement relative to the vehicle, up to 10 cm")
    parser.add_argument("--shift-cm",type=int,choices=(-2,-1,0,1,2),default=0,
                        help="move Gazebo dividers but keep the input map and survey unchanged")
    parser.add_argument("--guided", action="store_true", help="review localisation and route in separate steps")
    parser.add_argument("--obstruction",action="store_true",
                        help="stationary A1 rehearsal with an actual Gazebo obstacle, no drive")
    parser.add_argument(
        "--slip", action="store_true", help="test stop and relocalisation in isolated Gazebo"
    )
    args = parser.parse_args()
    if args.jitter is not None and args.jitter < 0:
        parser.error("--jitter 需要非负整数种子")
    if args.place_cm and math.hypot(*args.place_cm) > 10:
        parser.error("--place-cm 前移、左移的总距离不能超过 10 cm")
    if (args.jitter is not None or args.shift_cm or args.place_cm) and (args.obstruction or args.slip):
        parser.error("打滑和堵门使用各自的固定场景，请分开测试")
    if args.guided and (args.slip or args.obstruction):
        parser.error("请分开做分步演练和故障演练")
    if args.obstruction and (not args.b1 or args.side!="right" or args.slip):
        parser.error("--obstruction 只用于右侧仿真 B1，不与 --slip 同用")
    if args.slip and (not args.b1 or args.side != "right"):
        parser.error("--slip 仅支持右侧起步的仿真 B1 短程")
    if not args.private:
        if not os.getenv("DISPLAY", "").startswith(":"):
            raise ValueError("请在本机 WSL 图形终端运行 Gazebo 和 RViz")
        return private_gazebo(__file__, sys.argv[1:], overlay=True)
    check_isolation()
    parent = Path.home() / ".local/state/comp0182-practice"
    parent.mkdir(exist_ok=True, parents=True)
    box = Path(tempfile.mkdtemp(prefix="GAZEBO-search-", dir=parent))
    print("隔离 Gazebo 读牌记录", box, flush=True)
    report = dict(success=False, rmw=os.getenv("RMW_IMPLEMENTATION"))
    try:
        with simulation_routers(box, args.zenoh):
            exercise(box, args, report)
    except (OSError, ValueError, RuntimeError) as exc:
        report["reason"] = str(exc)
    finally:
        (box / "verification.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    passed = report.get("slip", {}).get("verified", False) if args.slip else report["success"]
    print(("PASS 故障演练" if args.slip else "PASS") if passed else "STOP", report)
    return int(not passed)


if __name__ == "__main__":
    sys.exit(main())
