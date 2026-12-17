"""Isolated Gazebo Classic localisation exam. Run this file in WSL Ubuntu 22.04.

Uses Lab 7's real Gazebo robot, plugin, ROS LaserScan, TF and camera. Only the
evaluator knows the placed pose. It reads settled ground truth from Gazebo, never
from odometry. Does not launch real navigation or connect to a physical robot.
"""
import argparse
from collections import deque
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import yaml

from benchmark_localisation import BOXES, CENTRE, FRAME, ROTATION, DEFAULT, describe
from field_map import occupancy, read_map, square_margin, footprint_halves
from global_localisation import Atlas, delta, merge_scans
from locate import fresh_solution
from scan_fit import project
from sign_wall import SignFrames

LAB = Path(__file__).resolve().parents[1]
CAR = "tb_exam"
PEER = "tb_peer"
URI = "http://127.0.0.1:15406"
TEST_PEER = "192.0.2.50"  # documentation address, only on this simulation's private lo

PADDED_HALF = footprint_halves()[1]


def private_gazebo(program, flags, *, overlay=False):
    # Lab ROS setup is loaded only inside a private network. Do not inherit
    # the field router, DDS peers, Gazebo endpoints, or laptop transport.
    env = dict(HOME=str(Path.home()), LANG="C.UTF-8", PATH="/usr/local/bin:/usr/bin:/bin",
               PARENT_NAMESPACE=str(os.stat("/proc/self/ns/net").st_ino),
               ROS_DOMAIN_ID="46", ROS_LOCALHOST_ONLY="1", RMW_IMPLEMENTATION="rmw_fastrtps_cpp",
               GAZEBO_MASTER_URI=URI, GAZEBO_IP="127.0.0.1", GAZEBO_MODEL_DATABASE_URI="",
               LIBGL_ALWAYS_SOFTWARE="1", LP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    zenoh = "--zenoh" in flags
    if zenoh:
        env.update(RMW_IMPLEMENTATION="rmw_zenoh_cpp", ROS2CLI_NO_DAEMON="1")
    if os.getenv("DISPLAY", "").startswith(":"):
        env["DISPLAY"] = os.environ["DISPLAY"]  # local GL surface for the robot camera
    # Fast DDS may use shared memory as well as UDP. Use a private mount
    # so two simultaneous rehearsals cannot see one another's DDS ports.
    script = ('mount -t tmpfs -o mode=1777,nosuid,nodev tmpfs /dev/shm; '
              'ip link set dev lo up; source /opt/ros/humble/setup.bash; ')
    if zenoh:
        script += f'ip addr add {TEST_PEER}/32 dev lo; '
    if overlay or zenoh:
        script += 'source ros2_ws/install/setup.bash; '
    cmd = ["unshare", "-Urmnpf", *(["--mount-proc"] if zenoh else []), "--kill-child", "bash", "-ec",
           script+'exec python3 -u "$@"', "exam",str(Path(program).resolve()),"--private",*flags]
    return subprocess.call(cmd, env=env, cwd=LAB)


def isolate(args):
    cmd = ["--scene",args.scene,"--n",str(args.n),"--seed",str(args.seed)]
    if args.zenoh:
        cmd.append("--zenoh")
    if args.amcl:
        cmd.append("--amcl")
    if args.pair:
        cmd.append("--pair")
    if args.starts:
        cmd.append("--starts")
    if args.bay_hint:
        cmd.append("--bay-hint")
    if args.diagonal:
        cmd.append("--diagonal")
    if args.placement:
        cmd.append("--placement")
    if args.seek:
        cmd.append("--seek")
    if args.sideways:
        cmd.append("--sideways")
    if args.shift_cm:
        cmd.extend(["--shift-cm", str(args.shift_cm)])
    return private_gazebo(__file__,cmd)


def check_isolation():
    if (os.getenv("PARENT_NAMESPACE") in (None, str(os.stat("/proc/self/ns/net").st_ino))
            or [name for _, name in socket.if_nameindex()] != ["lo"]
            or os.getenv("ROS_LOCALHOST_ONLY") != "1" or os.getenv("ROS_DOMAIN_ID") != "46"
            or os.getenv("GAZEBO_MASTER_URI") != URI):
        raise RuntimeError("仅允许在独立回环网络中运行 Gazebo 定位测试")


def gazebo_environment():
    """The Gazebo server contains both simulated bases and sensors."""
    if os.environ.get("RMW_IMPLEMENTATION") != "rmw_zenoh_cpp":
        return None
    check_isolation()
    return dict(os.environ, ZENOH_CONFIG_OVERRIDE=f'connect/endpoints=["tcp/{TEST_PEER}:7447"]')


@contextmanager
def simulation_routers(box, enabled):
    """Keep the laptop client and the simulated bases on separate local routers."""
    check_isolation()
    if not enabled:
        yield
        return
    from rclpy.utilities import get_rmw_implementation_identifier
    if get_rmw_implementation_identifier() != "rmw_zenoh_cpp":
        raise RuntimeError("本次仿真未载入 Zenoh")
    with socket.socket() as sock:
        sock.bind((TEST_PEER, 0))
    router = Path("/opt/ros/humble/lib/rmw_zenoh_cpp/rmw_zenohd")
    processes = []
    print("Gazebo + Zenoh · 本机双路由 · 已隔离场地网络，不连接真车", flush=True)
    try:
        for host, command, env, tag in [
            (TEST_PEER, [str(router)], dict(os.environ,
                ZENOH_CONFIG_OVERRIDE=f'listen/endpoints=["tcp/{TEST_PEER}:7447"]'), "peer"),
            ("127.0.0.1", [sys.executable, str(LAB.parent/"field.py"), "router", TEST_PEER],
             None, "router"),
        ]:
            log = box/(tag+".log")
            with log.open("x") as stream:
                proc = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, start_new_session=True)
            processes.append(proc)
            deadline = time.monotonic()+12
            # A listener only establishes startup. The exercise still needs
            # real messages across the two endpoints to pass.
            while proc.poll() is None and time.monotonic()<deadline:
                with socket.socket() as sock:
                    sock.settimeout(.15)
                    if sock.connect_ex((host,7447))==0:
                        break
                time.sleep(.1)
            else:
                raise RuntimeError(f"隔离 Zenoh 未启动，请看 {log}")
        # The optional link-pause test must hold the exact private launcher
        # it created. Never look up a router by name, port or global PID.
        yield processes[-1]
    finally:
        for proc in reversed(processes):
            if proc.poll() is not None:
                continue
            try:
                os.killpg(proc.pid,signal.SIGINT)
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                pass


def check_server_log(file):
    if not file.is_file():
        return
    with file.open("rb") as log:
        log.seek(max(0, file.stat().st_size - 16384))
        for line in log:
            if b"[gzserver-" in line and b"process has died" in line:
                raise RuntimeError(f"Gazebo 服务进程已退出。核对 {file}，关闭并行仿真后单独重试")


class SimLaunch:
    """One lab practice run. Keep logs and stop only processes started here."""

    def __init__(self, box, node):
        self.box, self.node, self.procs = box, node, []

    def start(self, name, cmd, cwd=LAB):
        check_isolation()
        with (self.box/(name+".log")).open("x") as f:
            proc = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=f,
                                    env=gazebo_environment() if name in ("gazebo","spawn") else None,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        self.procs.append((proc, name))
        return proc

    def wait(self, done, label, timeout=55):
        import rclpy
        limit = time.monotonic()+timeout
        next_check = 0.
        while not done():
            for proc, key in self.procs:
                if proc.poll() is not None and key != "mission":
                    raise RuntimeError(f"{key} 提前退出，查看 {key}.log")
            # ros2 launch can stay alive after its simulator child has died.
            # Surface the cause instead of waiting for a missing model or scan.
            if time.monotonic() >= next_check:
                check_server_log(self.box / "gazebo.log")
                next_check = time.monotonic() + 1.
            if time.monotonic() > limit:
                raise RuntimeError("等待超时 "+label)
            rclpy.spin_once(self.node, timeout_sec=.06)
        print(label, flush=True)

    def active(self, tag):
        self.wait(lambda: "Managed nodes are active" in
                  (self.box/(tag+".log")).read_text(errors="replace"), tag+" 已激活")

    def stop(self, tag):
        proc, = [p for p, name in self.procs if name == tag]
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=12)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(tag+" 未能在 12 秒内关闭，结束本轮演练") from exc
        self.procs.remove((proc, tag))

    def close(self):
        for proc, _ in reversed(self.procs):
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGINT)
        for proc, _ in reversed(self.procs):
            try:
                proc.wait(timeout=6)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def partitions(shift_cm):
    """Shift the two sets of dividers in opposite directions in physics only."""
    walls = BOXES[1:].copy()
    walls[:2,::2] += shift_cm/100
    walls[2:4,::2] -= shift_cm/100
    return walls


def arena_walls(world, *, shift_cm=0):
    wall = world.find("model[@name='map_walls']")
    world.remove(wall)
    model = ET.SubElement(world, "model", name="test_walls")
    ET.SubElement(model, "static").text = "true"
    ET.SubElement(model, "pose").text = f"{CENTRE[0]} {CENTRE[1]} 0 0 0 {ROTATION}"
    x0, y0, x1, y1 = BOXES[0]
    outer = [(x0-.1, y0-.1, x1+.1, y0), (x0-.1, y1, x1+.1, y1+.1),
             (x0-.1, y0, x0, y1), (x1, y0, x1+.1, y1)]
    # Perturb only the physical test fixture. Keep the sign wall, reference
    # scan, truth evaluation and localisation algorithm unchanged.
    for i, (left, low, right, high) in enumerate([*outer, *partitions(shift_cm)]):
        link = ET.SubElement(model, "link", name=f"wall_{i}")
        ET.SubElement(link, "pose").text = f"{(left+right)/2} {(low+high)/2} .15 0 0 0"
        for tag in ("collision", "visual"):
            item = ET.SubElement(link, tag, name=tag)
            shape = ET.SubElement(ET.SubElement(item, "geometry"), "box")
            ET.SubElement(shape, "size").text = f"{right-left} {high-low} .30"


def stage(box, measured, *, shift_cm=0):
    for name in ("scripts", "models"):
        (box/name).symlink_to(LAB/name, target_is_directory=True)
    for name in ("worlds", "config/static", "launch"):
        (box/name).mkdir(parents=True)
    shutil.copy2(LAB/"launch/sim.launch.py", box/"launch/sim.launch.py")
    doc = ET.parse(LAB/"worlds/arena.world")
    world = doc.find("world")
    geometry = json.loads((LAB/"config/static/arena.json").read_text())
    task = yaml.safe_load((LAB/"config/static/sim_task.yaml").read_text())
    if measured:
        arena_walls(world, shift_cm=shift_cm)
        geometry["world_from_arena"].update(translation_m=[*CENTRE.tolist(), 0.], yaw_rad=ROTATION)
        task["start"]["pose_arena"] = [0., 0., math.pi/2]
        for room, x in zip(("B1","B2","B3"), (-.62, -.05, .59)):
            task["markers"]["placements"][room]["position_arena_m"] = [x, 1.28, .16]
    (box/"config/static/arena.json").write_text(json.dumps(geometry))
    (box/"config/static/sim_task.yaml").write_text(yaml.safe_dump(task))
    judge = ET.SubElement(world, "plugin", name="judge", filename="libgazebo_ros_state.so")
    ET.SubElement(ET.SubElement(judge, "ros"), "namespace").text = "/judge"
    ET.SubElement(judge, "update_rate").text = "30"
    doc.write(box/"worlds/arena.world", encoding="UTF-8")


def start_cases(info, pixels, rng, n, *, pair):
    """Jitter the two physical start bays, with no pose hint to either locator."""
    def at(x):
        for _ in range(200):
            xy = CENTRE + FRAME @ ([x, -.96] + rng.uniform(-.05, .05, 2))
            target = [*xy, math.pi/2+ROTATION+math.radians(rng.uniform(-12., 12.))]
            if square_margin(info, pixels, target, PADDED_HALF) > 0:
                return target
        raise ValueError("起点附近无足够余量，请检查测试地图")
    for i in range(n):
        side = "left" if i % 2 == 0 else "right"
        x, other = (-.63, .68) if i % 2 == 0 else (.68, -.63)
        name = f"{side}_{1+i//2:02}"
        yield (name, at(x), at(other), "auto") if pair else (name, at(x))


def diagonal_cases(info,pixels,rng,n):
    """Independently jitter depth, lateral position and angle of both starts."""
    def at(x,s):
        for _ in range(200):
            xy = CENTRE + FRAME @ [x+rng.uniform(-.016,.016),s*rng.uniform(.69,.99)]
            p = [*xy, ROTATION-s*math.pi/2+math.radians(rng.uniform(-4.,4.))]
            if square_margin(info,pixels,p,PADDED_HALF)>0:
                return p
        raise ValueError("对角放置位置不足")
    for i in range(n):
        yield f"diag_{i+1:02}",at(.685,-1),at(-.675,1),"auto"


def sideways_cases(rng,n):
    """Paired challenge. No spawn information is passed to either estimator."""
    for i in range(n):
        x,y,angle = ((.79,-.93,65),(.73,.9,-65),(-.68,-.93,65),(-.69,.90,-55),
                     (.78,-.90,-82),(.81,-.97,43),(-.65,.28,-50),(.76,-.9,0),
                     (.08,-.01,45),(.73,.87,160),(.96,.87,80),(.75,-.73,72),
                     (.73,-.92,65),(-.05,.85,75),(.75,-.86,-80),(-.96,.87,30),
                     (-.68,.31,79),(.76,-.90,114))[i%18]
        xy = CENTRE+FRAME@([x,y]+rng.uniform(-.018,.018,2))
        yield f"yaw_{i+1:02}", [*xy,math.pi/2+ROTATION+math.radians(angle+rng.uniform(-4,4))]


def cases(scene, atlas, info, pixels, rng, n):
    if scene == "course":
        task = yaml.safe_load((LAB/"config/sim_mission.yaml").read_text())
        yield "A", task["start_pose"]
        for i, room in enumerate(task["rooms"].values(), 1):
            yield f"B{i}", room["view_pose"]
            yield f"P{i}", room["goal_pose"]
    else:
        for name, x, y in (("left",-.63,-.96), ("right",.68,-.96), ("middle",0.,0.),
                           ("B1",-.64,.23), ("B2",-.07,.33), ("B3",.61,.35),
                           ("P1",-.96,.89), ("P2",-.015,.86), ("P3",.96,.90)):
            yield name, [*(CENTRE+FRAME@[x,y]), math.pi/2+ROTATION]
    rows, cols = np.nonzero(atlas.space > .21)
    i = 0
    while i < n:
        k = rng.integers(len(cols))
        target = [*(atlas.origin+np.array([cols[k]+.5, rows[k]+.5])*atlas.r),
                  rng.uniform(-math.pi, math.pi)]
        if square_margin(info, pixels, target, PADDED_HALF) > 0:
            yield f"random{i+1}", target
            i += 1


def pair_cases(atlas, info, pixels, rng, n):
    """Blind poses. Swapping the same two starts catches namespace leakage."""
    def at(x, y, a=math.pi/2):
        return [*(CENTRE+FRAME@[x,y]), a+ROTATION]
    left, right = at(-.63,-.96), at(.68,-.96)
    yield "both_signs", left, right, "auto"
    yield "exchanged", right, left, "auto"
    yield "mixed", left, at(.51,-.02,-1.75), "auto"
    yield "opposite", at(-.48,.0,.0), at(.53,.0,math.pi), False
    yield "across", at(-.62,-.20,.24), at(.69,.26,-2.05), False
    yield "nearby", at(-.30,.0,.3), at(.30,.0,-2.84), False
    yield "too_close", at(-.15,0.,.0), at(.15,0.,math.pi), False
    yield "ambiguous", at(-.96,.89), at(.0,.0), False
    yield "corners", at(-.96,.89,math.atan2(.39,.34)), at(.96,.90,math.atan2(.38,-.37)), True
    random = (p for label,p in cases("arena",atlas,info,pixels,rng,10*n+64)
              if label.startswith("random"))
    for i in range(n):
        a, b = next(random), next(random)
        while math.dist(a[:2],b[:2]) < .50:
            b = next(random)
        yield f"random{i+1}", a, b, "auto"


def pair_exam(args, box, atlas, path, key, info, pixels, move, truth, fresh):
    """Two real SIM laser streams, one shared map, zero known initial poses."""
    check_isolation()
    trials, verified = [], []
    failed = False
    rng = np.random.default_rng(args.seed)
    placements = (start_cases(info, pixels, rng, args.n, pair=True) if args.starts
                  else pair_cases(atlas, info, pixels, rng, args.n))
    if args.diagonal:
        placements=diagonal_cases(info,pixels,rng,args.n)
    for i, (label, a, b, signs) in enumerate(placements):
        if any(square_margin(info,pixels,p,PADDED_HALF) <= 0 for p in (a,b)):
            raise ValueError(f"{label} 的仿真摆位没有足够空间，保留原地图")
        # Stage the second model outside of the room during placement only.
        # Otherwise swapping their starts would cause a physics collision.
        move([3.,3.,0.],PEER)
        move(a,CAR)
        move(b,PEER)
        start = {name:truth(name) for name in (CAR,PEER)}
        result = amcl_trial(box,i,atlas,path,key,info,pixels,signs,pair=True,diagonal=args.placement)
        fresh()
        actual = {name:truth(name) for name in (CAR,PEER)}
        for name, record in result["robots"].items():
            d, yaw = delta(start[name],actual[name])
            turn = record.get("view",{})
            if turn.get("commanded") and label in ("turn_A","turn_B"):
                if (name!=(CAR if label=="turn_A" else PEER) or d>.02 or
                        abs(yaw-abs(turn["measured_yaw"]))>math.radians(4)):
                    raise RuntimeError("观察车、转向反馈或位移不符")
            elif d > .008 or yaw > .015:
                raise RuntimeError("复核期间仿真车发生移动，请检查摆位")
            if result["accepted"]:
                d, yaw = delta(actual[name],record["checked"]["pose"])
                record.update(accepted=True,error_cm=100*d,error_deg=math.degrees(yaw))
                verified.append(record)
                failed |= (record["write"]!="verified" or record["error_cm"]>5 or
                           record["error_deg"]>5 or label=="too_close")
            elif record["write"]!="none":
                failed = True
        result.update(location=label,truth=actual)
        trials.append(result)
        print(f"{label:>10} PAIR", "PASS" if result["accepted"] else "HOLD "+result["reason"])
        report = dict(source="Gazebo Classic paired",scene=args.scene,map_sha256=key,
                      rmw=os.getenv("RMW_IMPLEMENTATION"),
                      seed=args.seed,trials=trials,pairs_verified=len(verified)//2,
                      diagonal=args.diagonal,placement_hint=args.placement,
                      n_pairs=len(trials),verified_robots=describe(verified))
        (box/"results.json").write_text(json.dumps(report,ensure_ascii=False,allow_nan=False))
    print("两车同时复核通过", len(verified)//2,"/",len(trials),"组", report["verified_robots"])
    return int(failed or not verified)


def amcl_trial(box, index, atlas, path, key, info, pixels, signs, *, pair=False, single=CAR,
               diagonal=False, seek=False, bay=None):
    """Exercise the real subscriber, AMCL and TF checks in a fresh SIM node.

    No simulator state, prior pose or marker locations enter this node.
    It never subscribes to judge topics. The only writable arena copy is
    in this run's unique simulation directory.
    """
    check_isolation()
    from rclpy.parameter import Parameter
    from rclpy.node import Node
    from locate import Sensor, run, save_scan
    where = box/f"estimate_{index}"
    where.mkdir()
    report = dict(signs=signs, accepted=False, placement_hint=diagonal, bay=bay)
    names = (CAR, PEER) if pair else (single,)
    records = {name:dict(write="none") for name in names}
    node = Node("field_locator_gazebo", parameter_overrides=[Parameter("use_sim_time", value=True)])
    t = time.perf_counter()
    try:
        devices = [Sensor(node,name,True,records[name],signs) for name in names]
        devices[0].bay = bay
        try:
            run(node,devices,atlas,path,dict(map_sha256=key),True,where,info,pixels,
                diagonal=diagonal, seek=seek)
        except (RuntimeError, ValueError) as exc:
            report.update(reason=str(exc))
        else:
            report.update(accepted=True)
        report.update(elapsed_s=round(time.perf_counter()-t,3))
        for device in devices:
            save_scan(where,device,atlas,passed=report["accepted"],apply=True)
        if pair:
            report.update(robots=records)
        else:
            report.update(records[single])
    finally:
        node.destroy_node()
    return report


def run_exam(args, box):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data as sensor
    from rclpy.time import Time
    from tf2_ros import Buffer, TransformListener, TransformException
    from sensor_msgs.msg import LaserScan, Image
    from gazebo_msgs.srv import SetEntityState
    from gazebo_msgs.msg import ModelStates
    from rclpy.parameter import Parameter
    from rclpy.node import Node

    measured = args.scene == "arena"
    stage(box, measured, shift_cm=args.shift_cm)
    path = DEFAULT if measured else LAB/"maps/arena.yaml"
    if args.amcl:
        from field_map import subdivide
        path = subdivide(path, box/"arena", 3)
    info, pixels, key = read_map(path, physical=measured)
    atlas = Atlas(info, occupancy(info, pixels), signed_recheck=not args.pair and not args.seek)
    if args.bay_hint:
        print("本轮 AMCL 客户端按 A1、A2 起点核对，使用两批雷达，未提供坐标或图像。",flush=True)
    os.environ["ROS_LOG_DIR"] = str(box/"ros")
    rclpy.init(args=[])
    node = Node("localisation_exam", parameter_overrides=[Parameter("use_sim_time", value=True)])
    buffer = Buffer()
    node.listener = TransformListener(buffer, node)
    queue, states, images = deque(maxlen=12), deque(maxlen=1), deque(maxlen=28)
    node.create_subscription(LaserScan, f"/{CAR}/scan", queue.append, sensor)
    if args.amcl:
        # The course H.264 profile enables only the ffmpeg transport. This
        # observer and the estimator deliberately receive separate packets.
        from ffmpeg_image_transport_msgs.msg import FFMPEGPacket
        sys.path.insert(0, str(LAB/"packages/camera_decoder"))
        from decode_camera_h264 import Decoder
        decoder = Decoder()
        def encoded(msg):
            for frame, header in decoder.decode(msg):
                images.append((header, frame.to_ndarray(format="gray")))
        node.create_subscription(FFMPEGPacket, f"/{CAR}/camera/video_encoded", encoded, sensor)
    else:
        from cv_bridge import CvBridge
        bridge = CvBridge()
        def raw(msg):
            images.append((msg.header, bridge.imgmsg_to_cv2(msg, "mono8")))
        node.create_subscription(Image, f"/{CAR}/camera/video_raw", raw, sensor)
    node.create_subscription(ModelStates, "/judge/model_states", states.append, sensor)
    place = node.create_client(SetEntityState, "/judge/set_entity_state")

    def spin():
        if proc.poll() is not None:
            raise RuntimeError(f"Gazebo 已退出，请看 {box}/launch.log")
        rclpy.spin_once(node, timeout_sec=.04)

    def move_model(p, name=CAR):
        req = SetEntityState.Request()
        req.state.name, req.state.reference_frame = name, "world"
        pos = req.state.pose
        pos.position.x, pos.position.y, pos.position.z = float(p[0]), float(p[1]), .012
        pos.orientation.w, pos.orientation.z = math.cos(p[2]/2), math.sin(p[2]/2)
        future = place.call_async(req)
        rclpy.spin_until_future_complete(node, future, timeout_sec=4.)
        if not future.done() or not future.result().success:
            raise RuntimeError("Gazebo 模型无法就位")
        states.clear()
        t = node.get_clock().now().nanoseconds
        deadline = time.monotonic()+5
        while not states or node.get_clock().now().nanoseconds-t < 400_000_000:
            if time.monotonic() >= deadline:
                raise RuntimeError("Gazebo 时钟或裁判数据停滞")
            spin()

    def truth(name=CAR):
        state = states[-1]
        p = state.pose[state.name.index(name)]
        q = p.orientation
        return [p.position.x, p.position.y,
                math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y**2+q.z**2))]

    def scan_batches():
        queue.clear()
        images.clear()
        points = []
        last = node.get_clock().now().nanoseconds
        limit = time.monotonic()+12
        while time.monotonic() < limit:
            spin()
            if not queue:
                continue
            msg = queue[-1]
            t = Time.from_msg(msg.header.stamp)
            if t.nanoseconds <= last:
                continue
            if msg.header.frame_id != CAR+"/base_scan":
                raise RuntimeError("测试雷达坐标系不符")
            try:
                tr = buffer.lookup_transform(CAR+"/base_footprint", msg.header.frame_id, t).transform
            except TransformException:
                continue
            origin = np.array([tr.translation.x, tr.translation.y])
            points.append(project(msg, tr))
            last = t.nanoseconds
            if len(points) == 8:
                return [merge_scans(points[:5], origin), merge_scans(points[5:], origin)], origin
        raise RuntimeError(f"Gazebo 只收到 {len(points)}/8 帧雷达")

    def assess(p, batches, laser, cues):
        t = time.perf_counter()
        fits = [atlas.solve(beams, laser, sign=cue) for beams, cue in zip(batches, cues)]
        ms = (time.perf_counter()-t)*1e3
        reason = ""
        try:
            fresh_solution(*fits)
        except RuntimeError as exc:
            reason = str(exc)
        d, a = delta(p, fits[0]["best"]["pose"])
        return dict(error_cm=d*100, error_deg=math.degrees(a), search_ms=ms, accepted=not reason,
                    reason=reason, estimates=fits)

    def signs(index, after):
        """Use two disjoint three-image sets. Never use the requested spawn as a hint."""
        if not images:
            return []
        reader = SignFrames()
        seen = []
        for header, image in images:
            stamp = Time.from_msg(header.stamp).nanoseconds
            if stamp <= after or header.frame_id != CAR+"/camera_optical_frame":
                continue
            reader.push(image, stamp)
            cue = reader.cue(stamp, after)
            if cue is not None:
                seen.append(cue)
                after = stamp
                if len(seen) == 2:
                    break
        cv2.imwrite(str(box/f"camera{index}.png"), images[-1][1])
        return seen

    transport = "h264" if args.amcl else "raw"
    backend = None
    peers = []
    with (box/"launch.log").open("w") as log:
        proc = subprocess.Popen(["ros2","launch","./launch/sim.launch.py","robot_name:="+CAR,
                                 "gui:=false","camera_transport:="+transport], cwd=box,env=gazebo_environment(),
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        start = time.monotonic()
        while not (states and CAR in states[-1].name and queue):
            spin()
            if time.monotonic()-start > 55:
                raise RuntimeError(f"启动 Gazebo 超时，请看 {box}/launch.log")
        if not place.wait_for_service(timeout_sec=5.):
            raise RuntimeError("Gazebo 裁判没有启动")
        if args.amcl:
            with (box/"amcl.log").open("w") as log:
                backend = subprocess.Popen(["ros2","launch",str(LAB/"launch/amcl.launch.py"),
                                            "robot_name:="+CAR,"map_file:="+str(path),
                                            "use_sim_time:=true","seed_start:=false"],
                                           cwd=box,stdout=log,stderr=subprocess.STDOUT,
                                           start_new_session=True)
            deadline = time.monotonic()+35
            while "Managed nodes are active" not in (box/"amcl.log").read_text(errors="replace"):
                if time.monotonic()>deadline or backend.poll() is not None:
                    raise RuntimeError(f"AMCL 未激活，请看 {box}/amcl.log")
                spin()
        def fresh_truth():
            # Judge receives a new model sample after the estimator exits.
            states.clear()
            deadline = time.monotonic()+4.
            until = node.get_clock().now().nanoseconds + 150_000_000
            while not states or node.get_clock().now().nanoseconds < until:
                if time.monotonic() > deadline:
                    raise RuntimeError("等待 Gazebo 的独立复核坐标超时")
                spin()
        if args.pair:
            directory = LAB.parent/"task2/launch"
            for launch, options in (
                    ("spawn_robot",["x:=3.0","y:=3.0","yaw:=0.0","camera:=true"]),
                    ("localise_robot",["use_sim_time:=true","seed_start:=false"])):
                with (box/(launch+".log")).open("w") as log:
                    peers.append(subprocess.Popen(["ros2","launch",str(directory/(launch+".launch.py")),
                        "robot_name:="+PEER,*options],cwd=box,stdout=log,stderr=subprocess.STDOUT,
                        env=gazebo_environment() if launch=="spawn_robot" else None,
                        start_new_session=True))
            deadline = time.monotonic()+50
            while (PEER not in states[-1].name or "Managed nodes are active" not in
                   (box/"localise_robot.log").read_text(errors="replace")):
                if time.monotonic()>deadline or any(p.poll() is not None for p in peers):
                    raise RuntimeError(f"第二台 Gazebo 车未就绪，请看 {box}/localise_robot.log 或 spawn_robot.log")
                spin()
            return pair_exam(args,box,atlas,path,key,info,pixels,move_model,truth,fresh_truth)
        results = []
        rng = np.random.default_rng(args.seed)
        placements = (sideways_cases(rng,args.n) if args.sideways else
                      start_cases(info, pixels, rng, args.n, pair=False) if args.starts
                      else cases(args.scene, atlas, info, pixels, rng, args.n))
        for i, (label, target) in enumerate(placements):
            move_model(target)
            start = truth()
            stamp = node.get_clock().now().nanoseconds
            batches, laser = scan_batches()
            p = truth()
            d, a = delta(start, p)
            if d > .008 or a > .015:
                raise RuntimeError("Gazebo 车轮未静止或与模型重叠")
            np.savez_compressed(box/f"scan{i}.npz", batch_1=batches[0], batch_2=batches[1],
                                laser=laser)
            if not images and i == 0:
                print("本次 Gazebo 未输出相机画面，仅评估激光。")
            record = dict(location=label, truth=p, request=target,
                          **assess(p, batches, laser, [None, None]))
            cues = signs(i, stamp) if measured else []
            if len(cues) == 2:
                record["with_signs"] = assess(p, batches, laser, cues)
            if args.amcl:
                # The field client makes its own choice from later packets.
                # The separate observations above are solely for comparison.
                if args.seek:
                    stationary = amcl_trial(box,f"static_{i}",atlas,path,key,info,pixels,"auto")
                    fresh_truth()
                    d,a=delta(p,truth())
                    if d>.008 or a>.015:
                        raise RuntimeError("静止对照中 Gazebo 车体移动，本轮无效")
                    if stationary["accepted"]:
                        d,a=delta(truth(),stationary["checked"]["pose"])
                        stationary.update(error_cm=100*d,error_deg=math.degrees(a))
                    record["stationary"]=stationary
                    print("静止定位对照", "PASS" if stationary["accepted"] else "HOLD")
                bay = ("a1" if label.startswith("right_") else "a2") if args.bay_hint else None
                result = amcl_trial(box,i,atlas,path,key,info,pixels,False if bay else "auto",
                                    seek=args.seek,bay=bay)
                # The judge is separate. Read a new settled pose, including
                # any drift since collecting the first set of eight scans.
                fresh_truth()
                actual = truth()
                d, a = delta(p,actual)
                if result.get("view",{}).get("commanded"):
                    measured = math.remainder(actual[2]-p[2],math.tau)
                    result["pivot_truth"]=dict(yaw=measured,drift_m=d)
                    if d > .02 or a>math.radians(105):
                        raise RuntimeError("Gazebo 转向超出本次观察范围")
                elif d > .008 or a > .015:
                    raise RuntimeError("复核期间 Gazebo 车体移动，本轮无效")
                if result["accepted"]:
                    d, a = delta(actual,result["checked"]["pose"])
                    result.update(error_cm=100*d,error_deg=math.degrees(a))
                else:
                    print("SIM 复核停止", result["reason"])
                record.update(amcl=result, truth_after=actual)
            results.append(record)
            chosen = record.get("amcl", record.get("with_signs", record))
            visual = (chosen.get("method") or "").startswith("scan+sign") if args.amcl else len(cues)==2
            print(f"{label:>10} " + ("AMCL " if args.amcl else "solver ") +
                  ("camera " if visual else "lidar  ") +
                  (f"PASS {chosen['error_cm']:.2f} cm / {chosen['error_deg']:.2f} deg"
                   if chosen["accepted"] else "HOLD "+chosen["reason"][:16]))
            report = dict(source="Gazebo Classic", scene=args.scene, map_sha256=key, shift_cm=args.shift_cm,
                          rmw=os.getenv("RMW_IMPLEMENTATION"),
                          seed=args.seed, summary=describe(results), trials=results,
                          visual=describe([r["with_signs"] for r in results if "with_signs" in r]),
                          available=describe([r.get("with_signs", r) for r in results]))
            if args.amcl:
                report["verified"] = describe([r["amcl"] for r in results])
                if args.seek:
                    report["stationary"]=describe([r["stationary"] for r in results])
                    report["pivots"]=sum("pivot_truth" in r["amcl"] for r in results)
                elapsed = [r["amcl"]["elapsed_s"] for r in results if r["amcl"]["accepted"]]
                if elapsed:
                    report["verified"]["elapsed_s"] = dict(zip(("p50","p95","max"),
                        np.percentile(elapsed,[50,95,100]).round(3).tolist()))
            (box/"results.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False))
        print("纯雷达，两次全图求解", report["summary"])
        if report["visual"]["n"]:
            print("能看到门牌的子集", report["visual"])
            print("可见时辅助，其余用雷达", report["available"])
        if args.amcl:
            print("SIM 实际 AMCL 复核", report["verified"])
            if args.seek:
                print("同位置静止对照",report["stationary"],"观察转向次数",report["pivots"])
                if report["stationary"]["wrong_accepted"]:
                    return 1
            if (not report["verified"]["accepted"] or report["verified"]["wrong_accepted"]
                    or any(r["amcl"]["write"] not in ("none","verified") for r in results)):
                return 1
        return int(any(report[k]["wrong_accepted"] for k in ("visual", "summary")))
    finally:
        for child in (*reversed(peers), backend, proc):
            if child is None or child.poll() is not None:
                continue
            os.killpg(child.pid, signal.SIGINT)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGTERM)
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("arena", "course"), default="arena",
                        help="straight-wall approximation of team arena or original Lab 7 world")
    parser.add_argument("--n", type=int, default=12, help="extra random starts after named stops")
    parser.add_argument("--starts", action="store_true",
                        help="only n placements near left/right start bays, ±5 cm per axis and ±12 degrees")
    parser.add_argument("--seed", type=int, default=87491)
    parser.add_argument("--bay-hint", action="store_true", help="declare the start side only to the single-robot client")
    parser.add_argument("--seek",action="store_true",help="compare static with one supervised look in SIM")
    parser.add_argument("--sideways",action="store_true",help="varied headings, including non-resolvable cases")
    parser.add_argument("--shift-cm",type=int,choices=(-2,-1,0,1,2),default=0,
                        help="shift lower dividers toward +x and upper ones toward -x, physics only")
    parser.add_argument("--diagonal",action="store_true",help="two opposing bays with independent offsets")
    parser.add_argument("--placement",action="store_true",help="declare opposing headings, not coordinates")
    parser.add_argument("--amcl", action="store_true",
                        help="test the AMCL write and live TF/laser confirmation in isolated arena SIM")
    parser.add_argument("--pair", action="store_true",
                        help="two Gazebo robots with unseeded AMCL on one map, includes --amcl")
    parser.add_argument("--private", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--zenoh", action="store_true", help="route simulated sensors via two private Zenoh routers")
    args = parser.parse_args()
    if args.n < 0 or args.seed < 0:
        parser.error("n 和 seed 应为非负整数")
    if args.starts and (args.n < 1 or args.scene != "arena"):
        parser.error("--starts 需要 --scene arena 且摆位数大于零")
    if args.bay_hint and (not args.starts or not args.amcl or args.pair or args.seek):
        parser.error("--bay-hint 仅适用于 --amcl --starts 单车静止定位")
    if args.diagonal:
        if args.starts or args.n<1:
            parser.error("对角实验须有正数摆位，不能和 --starts 混用")
        args.pair=True
    if args.placement and not args.diagonal:
        parser.error("--placement 只用于 --diagonal")
    if args.sideways and (not args.seek or args.starts or not args.n):
        parser.error("--sideways 需要 --seek，n 大于零，不与 --starts 同用")
    if args.shift_cm and not (args.seek or args.starts and not args.pair):
        parser.error("--shift-cm 仅用于单车仿真 --seek 或 --starts 对照")
    if args.seek:
        if args.pair or args.scene!="arena":
            parser.error("--seek 只用于组内实测图单车")
        args.amcl=True
    args.amcl = args.amcl or args.pair
    if args.amcl and args.scene != "arena":
        parser.error("复核实际 AMCL 请使用 --scene arena")
    if not args.private:
        return isolate(args)
    check_isolation()
    cv2.setNumThreads(1)
    parent = Path.home()/".local/state/comp0182-practice"
    parent.mkdir(exist_ok=True, parents=True)
    box = Path(tempfile.mkdtemp(prefix=f"GAZEBO-{args.scene}-", dir=parent))
    print("离线 Gazebo，仿真记录", box)
    with simulation_routers(box, args.zenoh):
        return run_exam(args, box)


if __name__ == "__main__":
    sys.exit(main())
