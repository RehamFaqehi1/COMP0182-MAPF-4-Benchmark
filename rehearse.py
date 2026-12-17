#!/usr/bin/env python3
"""Guided, single-robot field practice on WSL. No external ROS traffic."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess as sp
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
SIM = "tb_shadow"
IP = "192.0.2.50"
HERE = Path(__file__).resolve()
SLOT = "shadow"
STORE = ROOT/"data/survey/session"
SURVEY = ROOT/"data/survey/poses/20261214_172159_298784/real_mission.yaml"


def launch_isolated(part, args):
    """Use a fresh loopback network per exercise, even when ROS is already running."""
    if part not in ("locate","locate-pair") and not os.getenv("DISPLAY"):
        raise ValueError("需要支持图形窗口的 WSL。请从本机 Ubuntu-22.04 打开。")
    env = {k: os.environ[k] for k in ("HOME", "USER", "DISPLAY", "LANG", "TERM", "XAUTHORITY",
                                       "LD_LIBRARY_PATH") if k in os.environ}
    env.update(PARENT_NAMESPACE=str(os.stat("/proc/self/ns/net").st_ino),
               PATH="/usr/local/bin:/usr/bin:/bin", QT_QPA_PLATFORM="xcb",
               LIBGL_ALWAYS_SOFTWARE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", LP_NUM_THREADS="3",
               ROS_DOMAIN_ID="48", ROS_LOCALHOST_ONLY="0", RMW_IMPLEMENTATION="rmw_zenoh_cpp",
               ROS2CLI_NO_DAEMON="1", USE_SIM_TIME="false", ROBOT_NAME=SIM)
    # PID namespace: on terminal loss the practice nodes and routers cannot outlive the run.
    script = """
set -e
ip link set dev lo up
ip addr add 192.0.2.50/32 dev lo
source /opt/ros/humble/setup.bash
source task1/ros2_ws/install/setup.bash
exec /usr/bin/python3 "$@"
"""
    cmd = ["unshare", "-Urnpf", "--kill-child", "bash", "-c", script, "rehearse",
           str(HERE), "--inside", part, "--fruit", args.fruit]
    if args.manual:
        cmd.append("--manual")
    if args.signs:
        cmd.append("--signs")
    if args.scout and part=="full":
        cmd.append(args.scout)
    return sp.call(cmd, cwd=ROOT, env=env)


def isolated():
    if ([name for _, name in socket.if_nameindex()] != ["lo"]
            or str(os.stat("/proc/self/ns/net").st_ino) == os.environ.get("PARENT_NAMESPACE","")
            or not os.environ.get("PARENT_NAMESPACE")
            or os.environ.get("ROBOT_NAME") != SIM or os.environ.get("ROS_DOMAIN_ID") != "48"
            or os.environ.get("RMW_IMPLEMENTATION") != "rmw_zenoh_cpp"):
        raise ValueError("未建立独立练习网络，停止。")
    with socket.socket() as sock:
        sock.bind((IP, 0))


def stage(box, *, locate_only=False, signs=False):
    """Copy the survey into an independent session. Use the project's built ROS nodes."""
    import yaml
    source = ROOT/"task1"
    lab = box/"task1"
    profile = box/"task2/results/field"/SLOT
    profile.mkdir(parents=True)
    lab.mkdir()
    for name in ("config", "exercises", "ros2_ws", "packages", "maps", "launch"):
        (lab/name).symlink_to(source/name, target_is_directory=True)
    shutil.copyfile(source/"Makefile", lab/"Makefile")
    shutil.copytree(source/"scripts", lab/"scripts", ignore=shutil.ignore_patterns("__pycache__"))
    (box/"task2/scripts").symlink_to(ROOT/"task2/scripts", target_is_directory=True)
    shutil.copytree(STORE/"arena", profile/"arena")
    shutil.copyfile(STORE/"options.mk", profile/"options.mk")
    params = json.loads((STORE/"profile.json").read_text())
    config = yaml.safe_load(SURVEY.read_text())
    if (params["map_sha256"] != config["survey"]["map_sha256"]
            or params["mode"] != "one" or params["source"] != "custom"):
        raise ValueError("s2 地图已更换，不能混用旧点位。")
    params.update(robots=[SIM], domain="48", session=SLOT)
    (profile/"profile.json").write_text(json.dumps(params))
    config["survey"].update(robot=SIM, domain="48", session=SLOT)
    config["start_pose"] = [-.542, -1.114, 1.038]  # synthetic A1, never a field measurement
    if signs:
        # Start the fixture somewhere with a visible board. Only the isolated
        # sensor generator receives the placement, not the pose solver.
        config["start_pose"] = config["rooms"]["room_2"]["view_pose"]
    (box/"case").mkdir()
    (box/"case/real_mission.yaml").write_text(yaml.safe_dump(config))
    if locate_only:
        return profile/"arena/map.yaml"
    folder = lab/"logs/poses/REAL_shadow"
    folder.mkdir(parents=True)
    for stop in ("A", "B1", "B2", "B3", "P1", "P2", "P3"):
        if stop == "A":
            point = config["start_pose"]
        else:
            room = config["rooms"]["room_"+stop[1]]
            point = room["view_pose" if stop[0]=="B" else "goal_pose"]
        # The hardware exercise uses wall time and calls its own logs REAL.
        # Label the fixture and this whole run explicitly as synthetic.
        record = dict(**config["survey"], mode="REAL", synthetic=True, station=stop,
                      pose=point, success=True, reason="", utc="20000101_000000_000000")
        if stop.startswith("B"):
            marker = (42, 7, 23)[int(stop[1])-1]
            record.update(marker_id=marker, label=config["marker_id_to_fruit"][marker],
                          image_stamps_ns=[1, 2, 3])
        (folder/(stop+"_20000101_000000_000000.json")).write_text(json.dumps(record))
    return profile/"arena/map.yaml"


def show_image(path):
    import tkinter as tk
    from PIL import Image, ImageTk
    win = tk.Tk()
    win.title("OFFLINE · tb_shadow · 看完关掉此图，再回终端")
    photo = Image.open(path)
    photo.thumbnail((int(win.winfo_screenwidth()*.82), int(win.winfo_screenheight()*.78)))
    view = ImageTk.PhotoImage(photo)
    tk.Label(win, image=view).pack()
    tk.Button(win, text="OK   /   Close", command=win.destroy).pack(fill="x")
    win.bind("<Escape>", lambda _e: win.destroy())
    win.mainloop()


def step(label, instruction):
    print(f"\n── {label} ──\n{instruction}")
    if input("回车继续，q 退出练习 > ").strip().lower() == "q":
        raise KeyboardInterrupt


def check_localised(box, slot, truth):
    folder = box/"task1/logs/locate"/("REAL_"+slot)
    result = json.loads(sorted(folder.glob("*/result.json"))[-1].read_text())
    if not result["passed"] or set(result["robots"]) != set(truth):
        raise RuntimeError("虚拟车核对未通过")
    for name, expected in truth.items():
        pose = result["robots"][name]["checked"]["pose"]
        d = math.dist(pose[:2], expected[:2])
        a = abs(math.degrees(math.remainder(pose[2]-expected[2], math.tau)))
        print(f"{name} 合成真值对比  {d*100:.2f} cm  {a:.2f}°")
        if d > .05 or a > 5:
            raise RuntimeError("虚拟车定位与独立起点不符")


def exercise(args):
    isolated()
    base = Path.home()/".local/state/comp0182-practice"
    base.mkdir(exist_ok=True, parents=True)
    box = Path(tempfile.mkdtemp(prefix="SYNTHETIC-"+args.inside+"-", dir=base))
    os.chdir(box)
    print(f"【本机练习】{box}\n只有虚拟车。使用实机程序和系统时钟，下面的 REAL 和真车提示均来自练习副本。")
    import yaml
    pair_locate = args.inside == "locate-pair"
    locate_only = pair_locate or args.inside == "locate"
    arena = stage(box, locate_only=locate_only, signs=args.signs)
    truth = {SIM: yaml.safe_load((box/"case/real_mission.yaml").read_text())["start_pose"]}
    os.environ.update(ROS_LOG_DIR=str(box/"ros"), MAP=str(arena), GRIP=".985",
                      ANG_GRIP=".997", NOISE_SEED="17")
    import field
    field.ROOT, field.SEVEN, field.EIGHT = box, box/"task1", box/"task2"
    field.STORE = box/"task2/results/field"
    field.open_image = show_image
    children = []
    short = args.inside == "b1"

    def start(tag, cmd, **env):
        with (box/(tag+".log")).open("w") as log:
            p = sp.Popen(cmd, stdin=sp.DEVNULL, stdout=log, stderr=sp.STDOUT,
                         env=dict(os.environ, **env), start_new_session=True)
        children.append((tag,p))

    def check():
        for tag, p in children:
            if p.poll() is not None:
                print((box/(tag+".log")).read_text(errors="replace")[-1300:])
                raise RuntimeError(f"{tag} 已退出，查看 {box}/{tag}.log")

    def wait(tag, message, seconds=90):
        end = time.monotonic()+seconds
        inform = time.monotonic()+15
        while time.monotonic() < end:
            time.sleep(.4)
            check()
            if message in (box/(tag+".log")).read_text(errors="replace"):
                return
            if time.monotonic() >= inform:
                print(f"仍在等 {tag} 就绪，启动日志在 {box}/{tag}.log", flush=True)
                inform += 30
        raise RuntimeError(f"等待 {tag} 超时。查看 {box}/{tag}.log")

    def run(cmd, background=None):
        check()
        print(f"练习  $ python3 field.py shadow {cmd}", flush=True)
        if background:
            start(background, [sys.executable, str(HERE), "--service", background])
        else:
            field.main([SLOT, *cmd.split()])

    try:
        if not locate_only:
            step("Z · 虚拟车和路由", "本轮 " + ("A1→B1 短程" if short else "三间房，目标 "+args.fruit)
                 + "。使用本机回环和虚拟车，跳过 Wi-Fi 和 SSH。")
        start("peer", [str(field.ZENOH_BIN)], ZENOH_CONFIG_OVERRIDE='listen/endpoints=["tcp/192.0.2.50:7447"]')
        time.sleep(.8)
        start("router", [sys.executable, str(ROOT/"field.py"), "router", IP])
        time.sleep(2)
        start("robot", [sys.executable, str(ROOT/"task1/scripts/rehearsal_robot.py")],
              ZENOH_CONFIG_OVERRIDE='connect/endpoints=["tcp/192.0.2.50:7447"]')
        wait("robot","synthetic camera")
        if pair_locate:
            for name in ("launch","config","maps"):
                (box/"task2"/name).symlink_to(ROOT/"task2"/name, target_is_directory=True)
            shutil.copyfile(ROOT/"task2/Makefile",box/"task2/Makefile")
            shutil.copyfile(ROOT/"field.py",box/"field.py")
            start("second", [sys.executable, str(ROOT/"task1/scripts/rehearsal_robot.py")],
                  ROBOT_NAME="tb_second", NOISE_SEED="42",
                  ZENOH_CONFIG_OVERRIDE='connect/endpoints=["tcp/192.0.2.50:7447"]')
            wait("second","synthetic camera")
            field.main(["pair","duo",SIM,"tb_second","48","--map",str(ROOT/"task2/maps/team/arena_real.yaml")])
            start("localise",[sys.executable,str(box/"field.py"),"duo","localise"])
            for name in (SIM,"tb_second"):
                wait("localise",name+".lifecycle_manager_localisation",60)
            wait("localise","Managed nodes are active",60)
            field.main(["duo","locate"])
            check_localised(box, "duo", {**truth, "tb_second": [-1.666,-.442,-2.11]})
            print("双车定位练习结束。本机两台虚拟车，未启动导航。")
            return
        run("status")
        run("check")
        if not locate_only:
            step("B · 定位，C · RViz", "看到 Ready 后继续。RViz 加载约十秒，整个练习都保留它。")
        run("localise compact","localise")
        wait("localise","Managed nodes are active")
        if locate_only:
            extra = " --signs" if args.signs else ""
            run("locate --dry-run"+extra)
            run("locate"+extra)
            check_localised(box, SLOT, truth)
            print("本机定位练习结束。仅使用合成的传感器数据，未启动导航。")
            return
        run("rviz","rviz")
        wait("rviz","decoding with h264")
        if args.manual:
            step("在 RViz 练习 2D Pose Estimate", "从右下角紫圈的圆心按住鼠标，沿紫色箭头往上拖再松开。等蓝箭头和雷达出现后继续。")
        else:
            run("locate")
        time.sleep(2)
        step("D · 定位核对", "看右下紫圈与蓝箭头，雷达应贴墙。起点看不见牌很正常。继续会做约 15 秒通信检查并弹出对齐图。")
        run("ready")
        run("align")
        step("D · 采 A", "关闭对齐图后，确认车头方向和墙角。这里用模拟右下起点，B/P 复用地图点位。")
        run("note A")
        if not short:
            run("assemble "+args.fruit)
        step("E · 导航", "现在启动 Nav2，不再点击 2D Pose Estimate。")
        run("nav","nav")
        wait("nav","Managed nodes are active")
        time.sleep(3)
        step("D · 路线预览与确认", "看完路线图关掉图片，回到本终端。下方会沿用真车确认提示，只对 tb_shadow 生效。"
             "输入 shadow 并回车才让虚拟车行驶。直接回车会取消。发车后看 RViz，终端可能约一分钟没新消息。")
        run("go-b1" if short else ("go "+args.scout if args.scout else "go"))
        print("\n【练习完成】仅为合成数据。")
    finally:
        for tag,p in reversed(children):
            if p.poll() is None:
                try:
                    p.send_signal(signal.SIGINT)
                    p.wait(timeout=4)
                except sp.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        print("练习日志",box/"task1/logs")
        if (box/"task1/logs").exists():
            field.main([SLOT,"recap"])


def service(tag):
    isolated()
    import field
    field.ROOT = Path.cwd()
    field.SEVEN,field.EIGHT = field.ROOT/"task1", field.ROOT/"task2"
    field.STORE = field.EIGHT/"results/field"
    field.main([SLOT, tag]+(["compact"] if tag=="localise" else []))


def pair(strategy="adaptive", delay=3, compact=False):
    """Optional course-world exercise. Never uses the physical survey or robot network."""
    result = "results/practice_"+time.strftime("%Y%m%d_%H%M%S")
    print(f"双车 · Lab 8 课程地图，后台 Gazebo。策略 {strategy}，B 延迟 {delay:g} 秒。")
    print("输出", ROOT/"task2"/result, flush=True)
    status = sp.call(["unshare", "-Urmnpf", "--kill-child", "bash", "-ec",
                    'mount -t tmpfs -o mode=1777,nosuid,nodev tmpfs /dev/shm; '
                    'ip link set dev lo up; source /opt/ros/humble/setup.bash; '
                    'exec python3 scripts/benchmark_swap.py "$1" --strategies "$2" --delay "$3" "${@:4}"',
                    "practice", result, strategy, str(delay), *(["--compact"] if compact else [])], cwd=ROOT/"task2",
                   env=dict(HOME=str(Path.home()), LANG="C.UTF-8", PATH="/usr/local/bin:/usr/bin:/bin",
                            RMW_IMPLEMENTATION="rmw_fastrtps_cpp", PYTHONDONTWRITEBYTECODE="1"))
    if (ROOT/"task2"/result/f"01_1_{strategy}/trial/summary.json").is_file():
        folder = result+"/replay"
        sp.run([sys.executable, "-B", "scripts/compare_swaps.py", result,
                "--no-plots", "--out", folder], cwd=ROOT/"task2", check=True)
        path = ROOT/"task2"/folder/"index.html"
        if shutil.which("wslpath"):
            path = sp.check_output(["wslpath","-w",str(path)],text=True).strip()
        print("在 Windows 文件资源管理器地址栏粘贴以下路径打开回放",path,sep="\n")
    return status


def arena_trial(command, compare):
    """Render only the team-arena run(s) from this invocation, never a cached 'latest'."""
    if "--obstruction" in command:
        return sp.call(command, cwd=ROOT)
    if any(x.endswith("/benchmark_relay.py") for x in command) and "--diagonal" not in command:
        return sp.call(command, cwd=ROOT)
    root = (Path.home()/".local/state/comp0182-practice").resolve()
    paths = []
    failed = False
    runs = [("1/2 改进版" if compare else "单轮", command)]
    if compare:
        control = ([x for x in command if x!="--detour"] if "--detour" in command else
                   [x for x in command if x != "--scout-123"] + ["--baseline"])
        runs.append(("2/2 对照版", control))
    for title, args in runs:
        if compare:
            print(f"隔离 Gazebo · {title}，等本轮结束后再看回放。", flush=True)
        records = []
        with sp.Popen(args, cwd=ROOT, stdout=sp.PIPE, text=True, encoding="utf-8") as child:
            for line in child.stdout:
                print(line, end="", flush=True)
                for prefix in ("隔离 Gazebo 读牌记录 ", "隔离 Gazebo 双车记录 "):
                    if line.startswith(prefix):
                        folder = Path(line[len(prefix):].strip()).resolve()
                        if folder.parent == root and folder.name.startswith(("GAZEBO-search-", "GAZEBO-swap-")):
                            records.append(folder)
            status = child.wait()
        if status < 0 or status in (130, 143):
            return 1
        if len(records) != 1 or not (records[0]/"verification.json").is_file():
            raise ValueError("缺少这次 Gazebo 的记录，请查看上面的启动错误。")
        if "--guided" in args and status:
            evidence = json.loads((records[0]/"verification.json").read_text())
            if evidence.get("no_dispatch"):
                print("分步仿真已结束，未请求仿真车行驶。本次没有行驶轨迹。")
                return 1
        paths.append(records[0])
        failed |= status != 0
    if compare and paths[0] == paths[1]:
        raise ValueError("不能拿同一轮作对照")
    if any(not (p/"truth.json").is_file() or
           not (p/"trial/summary.json").is_file() and not json.loads((p/"verification.json").read_text()).get("evidence")
           for p in paths):
        print("缺少任务轨迹，保留本次失败记录，不复用其他轮次。")
        return 1
    sys.path.insert(0, str(ROOT/"task1/scripts"))
    from field_replay import sim_page
    try:
        page = sim_page(paths, paired=compare)
    except (OSError, KeyError, ValueError, IndexError) as exc:
        print("未能生成回放。请核对本次 verification.json 和轨迹。", exc)
        return 1
    path = paths[0]/("compare.html" if compare else "replay.html")
    with path.open("x", encoding="utf-8") as f:
        f.write(page)
    if compare:
        print("两轮仿真均通过。" if not failed else "有中止。请复盘原因，不比较用时。")
    if shutil.which("wslpath"):
        path = sp.check_output(["wslpath", "-w", str(path)], text=True).strip()
    label = "同场景对照回放" if compare else "本轮回放"
    print("复制下面路径到文件资源管理器地址栏，打开"+label, path, sep="\n")
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=["both","b1","full","pair","locate","locate-pair",
                        "sim-locate","sim-locate-pair","sim-b1","sim-search","sim-relay","sim-swap"], default="both",
                        help="pair = Lab 8 Gazebo. locate/locate-pair = Zenoh. sim-locate[-pair] = Gazebo + AMCL")
    parser.add_argument("--fruit", choices=["apple","banana","strawberry"], default="apple")
    parser.add_argument("--side", choices=["left","right"], help="sim-b1 or sim-search start bay")
    parser.add_argument("--bay-hint", action="store_true", help="tell the locator the start side, no pose")
    parser.add_argument("--jitter", type=int, help="seed for a small change in Gazebo starting pose")
    parser.add_argument("--shift-cm", type=int, choices=range(-2,3), help="shift dividers only in the simulated world")
    parser.add_argument("--place-cm", type=int, nargs=2, metavar=("FORWARD","LEFT"),
                        help="move only the simulated start, relative to the vehicle")
    parser.add_argument("--order",choices=["123","132","213","231","312","321"],
                        help="sim-b1 or sim-search permutation of marker boards")
    parser.add_argument("--baseline",action="store_true",help="fixed views or synchronised relay phases")
    parser.add_argument("--compare", action="store_true",
                        help="run two isolated Gazebo trials and export a synchronised replay")
    parser.add_argument("--delay",type=float,help="sim-relay / sim-swap only, extra wait on B in seconds")
    parser.add_argument("--both-maps", action="store_true", help="sim-swap --diagonal with both live costmaps")
    parser.add_argument("--algorithm", choices=("doors", "reservation", "parking", "cbs", "doors_cbs"),
                        help="sim-swap --diagonal --both-maps planner (default: doors / Joint A*)")
    parser.add_argument("--detour",action="store_true",help="one choice of prechecked middle routes at first exit")
    parser.add_argument("--diagonal", action="store_true", help="sim-swap / sim-locate-pair in opposite bays")
    parser.add_argument("--placement", action="store_true",
                        help="declare the opposing headings to the locator in a diagonal SIM")
    parser.add_argument("--inset-cm", type=int, choices=range(-8, 9), metavar="CM",
                        help="sim-swap --diagonal, move both starts toward the centre by -8 to +8 cm")
    parser.add_argument("--metric",action="store_true",help="sim-relay with metric pivots instead of CBS cells")
    parser.add_argument("--stock",action="store_true",help="sim-relay with stock AMCL instead of compact")
    parser.add_argument("--turns",action="store_true",help="sim-b1 or sim-search with angular and linear progress")
    parser.add_argument("--slip",action="store_true",help="sim-b1 only, verify stop and recovery after a 12 cm shift")
    parser.add_argument("--obstruction",action="store_true",help="sim-b1 only, observe an obstacle appear and leave, no motion")
    scout = parser.add_mutually_exclusive_group()
    scout.add_argument("--scout",action="store_const",const="--scout",help="automatic views and order")
    scout.add_argument("--scout-123",dest="scout",action="store_const",const="--scout-123",
                       help="automatic views in Room 1, 2, 3 order")
    parser.add_argument("--manual", action="store_true", help="Set the start using RViz 2D Pose Estimate")
    parser.add_argument("--signs", action="store_true", help="locate only, with H.264 sign-wall check")
    parser.add_argument("--seek", action="store_true", help="sim-locate only, six paired stationary/pivot trials")
    parser.add_argument("--zenoh", action="store_true", help="team-arena Gazebo through two private Zenoh routers")
    parser.add_argument("--guided", action="store_true",
                        help="sim-b1 or sim-search: pause for pose and path review in Gazebo")
    parser.add_argument("--inside", choices=["b1","full","locate","locate-pair"], help=argparse.SUPPRESS)
    parser.add_argument("--service", choices=["localise","rviz","nav"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.algorithm == "cbs":
        args.algorithm = "doors_cbs"
    if args.algorithm:
        if args.mode != "sim-swap" or not args.diagonal:
            parser.error("--algorithm requires sim-swap --diagonal")
        if args.algorithm != "doors":
            if not args.both_maps:
                parser.error("reservation, parking and CBS require --both-maps")
            if args.baseline or args.compare or args.detour:
                parser.error("--baseline, --compare and --detour only apply to the original doors planner")
    if args.zenoh and (args.inside or args.service or args.mode not in (
            "sim-locate","sim-locate-pair","sim-b1","sim-search","sim-swap")):
        parser.error("--zenoh 仅用于隔离的组内图 Gazebo 演练")
    link = ["--zenoh"] if args.zenoh else []
    placement = (["--bay-hint"] if args.bay_hint else [])
    if args.jitter is not None:
        placement += ["--jitter", str(args.jitter)]
    if args.shift_cm is not None:
        placement += ["--shift-cm", str(args.shift_cm)]
    if args.place_cm:
        placement += ["--place-cm", *map(str,args.place_cm)]
    if placement and (args.inside or args.service or args.mode not in ("sim-b1","sim-search")):
        parser.error("单车起点和隔板选项只适用于 sim-b1 或 sim-search")
    if args.guided and (args.mode not in ("sim-b1","sim-search") or args.inside or args.service
                        or args.compare or args.slip or args.obstruction):
        parser.error("--guided 用于单轮 sim-b1 或 sim-search，不与故障演练、对照同用")
    if args.seek and (args.mode!="sim-locate" or args.inside or args.service):
        parser.error("--seek 仅用于 sim-locate 的隔离 Gazebo 对照")
    if args.compare and (args.baseline or args.inside or args.service or not (
            args.mode == "sim-search" or (args.mode == "sim-swap" and args.diagonal))):
        parser.error("--compare 仅用于 sim-search 或 sim-swap --diagonal，会自动再跑对照组，不要加 --baseline")
    if args.both_maps and not (args.mode=="sim-swap" and args.diagonal):
        parser.error("--both-maps 仅用于 sim-swap --diagonal")
    if args.detour and (not args.both_maps or args.baseline):
        parser.error("--detour 需要 --diagonal --both-maps，不能加 --baseline")
    if args.diagonal and args.mode not in ("sim-swap","sim-locate-pair"):
        parser.error("--diagonal 用于 sim-swap 或 sim-locate-pair")
    if args.placement and not args.diagonal:
        parser.error("--placement 需要已经按对角朝内摆放的场景 --diagonal")
    if args.inset_cm is not None and (not args.diagonal or args.mode != "sim-swap"):
        parser.error("--inset-cm 用于 sim-swap --diagonal")
    if args.slip and (args.mode!="sim-b1" or args.side=="left" or args.inside or args.service):
        parser.error("--slip 仅用于右侧 A1 起步的 sim-b1")
    if args.obstruction and (args.mode!="sim-b1" or args.side=="left" or args.inside or args.service or args.slip):
        parser.error("--obstruction 只用于 sim-b1 右侧静止观察，不与 --slip 同用")
    if args.turns and args.mode not in ("sim-b1", "sim-search"):
        parser.error("--turns 用于 sim-b1 或 sim-search")
    if args.mode=="sim-b1" and args.baseline:
        parser.error("短程只去实测 B1，无需 --baseline")
    if args.scout and ((args.inside or args.mode) not in ("both","full","sim-search") or args.baseline):
        parser.error("full、both、sim-search 可加 --scout-123 或 --scout，不能与 --baseline 同用")
    if (args.metric or args.stock) and args.mode!="sim-relay":
        parser.error("--metric 和 --stock 用于 sim-relay 课程地图")
    if args.mode in ("sim-relay","sim-swap"):
        if args.signs or args.manual or args.order or args.side or args.service or args.inside:
            parser.error("双车演练只需 --delay 或 --baseline")
        delay = args.delay if args.delay is not None else 0.
        if not 0 <= delay <= 60:
            parser.error("延迟应在 0 到 60 秒之间")
        if args.mode=="sim-relay":
            method = ("relay_map" if args.metric else "relay") + ("_sync" if args.baseline else "")
            return pair(method, delay, compact=not args.stock)
        return arena_trial([sys.executable, "-B", str(ROOT/"task2/scripts/benchmark_relay.py"),
                        "--delay",str(delay)]+(["--baseline"] if args.baseline else [])+
                       (["--diagonal", "--inset-cm", str(args.inset_cm or 0)] if args.diagonal else [])+
                       (["--placement"] if args.placement else [])+
                       (["--both-maps"] if args.both_maps else [])+
                       (["--algorithm", args.algorithm] if args.algorithm else [])+
                       (["--detour"] if args.detour else [])+link,
                       args.compare)
    if args.delay is not None:
        parser.error("--delay 用于 sim-relay 和 sim-swap")
    if args.mode in ("sim-search", "sim-b1"):
        if args.manual or args.signs:
            parser.error("sim-b1 和 sim-search 自主定位并在隔离的 Gazebo 环境中运行")
        return arena_trial([sys.executable,"-B",str(ROOT/"task1/scripts/benchmark_scout.py"),
                        "--survey",str(SURVEY),"--side",args.side or "right",
                        "--order",args.order or "312","--fruit",args.fruit]+
                       (["--b1"] if args.mode=="sim-b1" else ["--baseline"] if args.baseline else
                        [] if args.scout=="--scout" else ["--scout-123"])+
                       (["--obstruction"] if args.obstruction else [])+link+placement+
                       (["--guided"] if args.guided else [])+
                       (["--slip"] if args.slip else [])+(["--turns"] if args.turns else []),args.compare)
    if args.order or args.side or args.baseline:
        parser.error("--side、--order 和 --baseline 用于 sim-search")
    if args.signs and (args.inside or args.mode) != "locate":
        parser.error("门牌核对练习用 python3 rehearse.py locate --signs")
    if args.service:
        return service(args.service)
    if args.inside:
        return exercise(args)
    if args.mode == "pair":
        return pair()
    if args.mode in ("sim-locate","sim-locate-pair"):
        if args.manual:
            parser.error("sim-locate 由 Gazebo 放车，不手动设初始位置")
        duo = args.mode == "sim-locate-pair"
        label = "双车，包括过近和歧义案例" if duo else "单车，9 个固定位置"
        if args.seek:
            label = "单车，6 处不同朝向先静止再尝试一次原地观察"
        if args.diagonal:
            label = "双车对角 6 组摆位" + ("，声明车头对向" if args.placement else "，不告知摆位")
        print(f"Gazebo · 两批雷达、AMCL 与模拟真值。{label}。隔离仿真，首启稍慢。"
              "HOLD 表示证据不足或距离不足，保持停车。",flush=True)
        return sp.call([sys.executable,"-B",str(ROOT/"task1/scripts/benchmark_gazebo_locate.py"),
                        "--pair" if duo else "--amcl","--n","6" if args.diagonal or args.seek else "0"]+
                       (["--seek","--sideways"] if args.seek else [])+
                       (["--diagonal"] if args.diagonal else [])+
                       (["--placement"] if args.placement else [])+link,cwd=ROOT)
    if args.mode.startswith("locate") and args.manual:
        raise ValueError("locate 是无窗口定位练习，不使用 --manual")
    if not args.mode.startswith("locate") and not sys.stdin.isatty():
        raise ValueError("请在交互式 WSL 终端启动。")
    for part in (["b1","full"] if args.mode=="both" else [args.mode]):
        if launch_isolated(part,args):
            return 1
        if part=="b1" and args.mode=="both":
            print("短程结束。下面重新放置虚拟车，下一轮从 A 出发。")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (EOFError,KeyboardInterrupt):
        sys.exit("练习中止。")
    except (OSError, RuntimeError, ValueError, sp.CalledProcessError) as exc:
        sys.exit(f"练习停止，{exc}")
