#!/usr/bin/env python3
"""COMP0182 real-robot field shortcuts. No SSH, network edits or implicit motion.

    python3 field.py doctor --clock      # optional laptop clock check, 45 s
    python3 field.py router 192.168.0.115 --show
    python3 field.py one s1 tb_115 115 --map lab9
    python3 field.py s1 check
    python3 field.py s1 localise compact
    python3 field.py s1 locate --dry-run
    python3 field.py s1 locate
    python3 field.py s2 locate --auto-signs  # only with cards on the surveyed far wall
    python3 field.py s2 locate-view     # last estimate, offline
    python3 field.py s3 reuse s2 --show # inspect six room poses, without changing s3
    python3 field.py s1 nav --show
    python3 field.py s1 go-b1 --show
    python3 field.py s1 go --show
    python3 field.py s2 nav turns --show
    python3 field.py s2 go --scout-123 --show
    python3 field.py s4 start b1 --a1 --show  # face the posters, A1 on the right
    python3 field.py s4 start apple --a2 --show  # A2 on the left, no separate nav
    python3 field.py s4 start apple --seek --show
    python3 field.py duo15 seek --show
    python3 field.py duo15 locate --diagonal --show
    python3 field.py duo15 inspect doors --show
    python3 field.py duo15 plan r01 doors --both-maps --show
    python3 field.py duo15 inspect reservation --show
    python3 field.py duo15 plan r02 reservation --both-maps --show
    python3 field.py duo15 plan r03 parking --both-maps --show
    python3 field.py duo15 inspect doors-cbs --show
    python3 field.py duo15 plan r04 doors-cbs --both-maps --show
    python3 field.py survey scan1 tb_112 78
    python3 field.py scan1 save-map [scan1b]
    python3 field.py scan1 inspect-map [scan1b]

Each command delegates to one lab's existing Makefile. Construction and --show
do not start ROS. Only use with a supervised robot on an assigned domain.
"""
import argparse
from contextlib import contextmanager
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import yaml

ROOT = Path(__file__).resolve().parent
SEVEN, EIGHT = ROOT/"task1", ROOT/"task2"
STORE = EIGHT/"results/field"
sys.path.insert(0, str(SEVEN/"scripts"))
from field_map import LAB9, REFERENCE, read_map, subdivide, preserve_unknown
from first_leg import position
from field_notes import REFERENCE_FILE, candidate, room_reference

ONE = ("check localise locate seek locate-view rviz pose ready camera align realign teleop note nav preview-b1 drive-b1 go-b1 "
       "reuse assemble preview mission go start recap replay live").split()
PAIR = ("check localise seek locate locate-a locate-b locate-view rviz-a rviz-b pose-a pose-b align-a align-b rviz ready note points "
        "inspect nav-a nav plan review run replay recap live").split()
SURVEY = "check mapping rviz live-map teleop save-map inspect-map".split()
ACTIONS = dict(one=ONE, pair=PAIR, survey=SURVEY)
ROUTES = ("corridor", "clearance", "shortest")
STATIONS = "A B1 P1 B2 P2 B3 P3".split()
FRUITS = ("banana", "apple", "strawberry")
MAPF_EXTENSIONS = ("reservation", "parking", "doors_cbs")
DOOR_PLANNERS = ("doors", "doors_sync", *MAPF_EXTENSIONS)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def name(value):
    require(re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,31}", value)
            and value not in (*ACTIONS,"doctor","help","router"), "场次或轮次须以字母开头，例如 s1、p1、r01")
    return value


def notes(slot):
    return SEVEN/"logs/poses"/("REAL_"+slot)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(p):
    name(p["session"])
    require(p["mode"] in ACTIONS, "无效场次类型")
    robots = p["robots"]
    require(len(robots)==len(set(robots))==(2 if p["mode"]=="pair" else 1)
            and all(re.fullmatch(r"tb_[A-Za-z0-9_]+", r) for r in robots),
            "请输入完整且不同的车名，例如 tb_115")
    require(re.fullmatch(r"0|[1-9]\d{0,2}",p["domain"],flags=re.ASCII) and int(p["domain"])<=232,
            "使用老师分配的 ROS 域，0 至 232，不能带前导零")
    require(.03<=p["speed"]<=.12, "自动导航速度范围 0.03 至 0.12 m/s")
    require(p["route"] in ROUTES, "未知的单车寻路方式")
    if "angled_corridor" in p:
        require(p["mode"]=="one" and p["route"]=="corridor" and type(p["angled_corridor"]) is bool,
                "斜向通道只适用于单车 corridor")
    require(p["scale"] in ((1,2,3,4) if p["mode"]!="survey" else (1,)), "不支持的地图细化比例")


def create(args):
    a = argparse.ArgumentParser(prog="python3 field.py "+args[0])
    a.add_argument("session")
    a.add_argument("robots", nargs=2 if args[0]=="pair" else 1)
    a.add_argument("domain")
    a.add_argument("--speed", type=float, default=.10)
    if args[0]!="survey":
        a.add_argument("--map",required=True,help="lab9 或现场确认的 ROS YAML 文件")
        a.add_argument("--scale",default=1,type=int,choices=(1,2,3,4))
    if args[0]=="one":
        a.add_argument("--route",default="corridor",choices=ROUTES)
        a.add_argument("--angled",action="store_true",help="启用和 s2 一样的斜向通道搜索")
    opt = a.parse_args(args[1:])
    p = dict(session=opt.session,mode=args[0],robots=opt.robots,domain=opt.domain,
             speed=opt.speed,route=getattr(opt,"route","corridor"),scale=getattr(opt,"scale",1))
    if getattr(opt, "angled", False):
        p["angled_corridor"]=True
    validate(p)
    slot = p["session"]
    dst = STORE/slot
    require(not dst.exists() and not notes(slot).exists(),f"场次 {slot} 已存在。查看 {slot} status 或换个新名字")
    STORE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=STORE) as temp:
        session=Path(temp)/"new"
        session.mkdir()
        (session/"options.mk").write_text("# Configuration passed explicitly by field.py\n")
        if p["mode"]!="survey":
            src=LAB9 if opt.map=="lab9" else Path(opt.map).resolve()
            info,pixels,original=read_map(src)
            if opt.map=="lab9":
                require(original==REFERENCE, "课程实测图已变化。先复核地图")
            folder=session/"arena"
            if p["scale"]>1:
                copy=subdivide(src,folder,p["scale"])
            else:
                folder.mkdir()
                image=src.parent/info["image"]
                image_copy=folder/("map"+image.suffix.lower())
                shutil.copyfile(image,image_copy)
                copy=folder/"map.yaml"
                copy.write_text(yaml.safe_dump(dict(info,image=image_copy.name),sort_keys=False))
            p["unknown_preserved"]=preserve_unknown(copy)
            m,arr,key=read_map(copy)
            require(m["origin"]==info["origin"] and arr.size==pixels.size*p["scale"]**2,
                    "地图副本校验失败")
            p.update(original=original,map_sha256=key,source="lab9" if original==REFERENCE else "custom")
        else:
            require(not any((EIGHT/"maps"/(slot+s)).exists() for s in (".yaml",".pgm")),
                    "同名地图已存在。新建场次，保留旧图")
        if p["mode"]=="pair":
            (session/"robots.yaml").write_text(yaml.safe_dump([dict(robot_name=r) for r in opt.robots]))
        (session/"profile.json").write_text(json.dumps(p,indent=2)+"\n")
        session.rename(dst)
    print("已在本机建场次。未连接小车，未发运动指令。")
    status(p)


def load(slot):
    folder = STORE/name(slot)
    require((folder/"profile.json").is_file(), f"没有 {slot}，请先用 one、pair 或 survey 建立场次")
    p = json.loads((folder/"profile.json").read_text())
    validate(p)
    require(p["session"]==slot and (folder/"options.mk").read_text()=="# Configuration passed explicitly by field.py\n",
            "场次资料被改动，请重新建场")
    if p["mode"]!="survey":
        require(read_map(folder/"arena/map.yaml")[2]==p["map_sha256"],"地图已改变，换新场次并重新录点")
    if p["mode"]=="pair":
        require(yaml.safe_load((folder/"robots.yaml").read_text())==[dict(robot_name=r) for r in p["robots"]],
                "双车名单或顺序与本场不一致")
    return p


def team_map(p):
    if p.get("source") != "custom":
        return False
    from field_map import occupancy
    from sign_wall import team_grid
    info, image, _ = read_map(STORE/p["session"]/"arena/map.yaml")
    return team_grid(info, occupancy(info, image))


def start_tip(slot):
    print("先开 Z 路由、B 定位、C 相机。E 留空，退出遥控。车头正对三张牌所在的墙。")
    print(f"D 不声明起点，现场允许原地观察时  python3 field.py {slot} start apple --seek")
    print(f"D 短程  python3 field.py {slot} start b1 --a1")
    print(f"D 放回指定起点后找水果  python3 field.py {slot} start apple --a1")
    print(f"右下用 --a1，左下换 --a2。apple 换成指定水果。每次重测起点，看过新图后输入 {slot} 发车，回车取消。")


def status(p):
    print(f'REAL  {p["session"]}  {" + ".join(p["robots"])}  ROS_DOMAIN_ID={p["domain"]}')
    if "source" in p:
        if p.get("unknown_preserved"):
            print("仅本场副本将灰色 205 区域保留为未知，free_thresh=0.18。原图与坐标不变。")
        print(f'地图 {p["source"]}  源图 {p["original"][:10]}  本场 {p["map_sha256"][:10]}  '
              f'子格 ×{p["scale"]}  自动导航上限 {p["speed"]:g} m/s')
    if p["mode"]=="one":
        print("全局规划",p["route"])
        if p.get("angled_corridor"):
            print("优先沿门洞中心斜向进门，搜索、停车点与 Nav2 都使用同一带余量车身。")
        saved=notes(p["session"])
        if saved.exists():
            borrowed, source = borrowed_rooms(p)
            if borrowed:
                print(f"同图参考坐标来自 {source['session']} / {source['robot']}，",
                      *sorted(borrowed), "。本场 A 需原地实测，门牌现场重读。")
            valid={}
            for k in STATIONS:
                try:
                    pose=snapshot(p,k,p["robots"][0])
                except (ValueError,KeyError,OSError):
                    continue
                valid[k]=pose
                if k=="A":
                    print(f"记录的 A  ({pose[0]:.3f}, {pose[1]:.3f}) m，车头 {math.degrees(pose[2]):.1f}°")
            print("本场实测" if borrowed else "已有采点", " ".join(x for x in valid if x not in borrowed) or "无")
            from field_map import reading_hint
            for line in reading_hint(STORE/p["session"]/"arena/map.yaml",valid):
                print(line)
            if p["route"]=="corridor" and all(k in valid for k in STATIONS[1:]) and team_map(p):
                start_tip(p["session"])
                return
            try:
                cfg=latest_mission(p)
                print("已组装的目标",yaml.safe_load(cfg.read_text())["target_fruit"],"· 出发前按当天分配核对")
            except ValueError as error:
                print("提示",error)
            if p["route"]=="corridor" and all(k in valid for k in STATIONS[1:]):
                print(f'实测图、原牌墙、已停在起点。保留 Z/B/C，关闭手动 nav。D 一条命令  python3 field.py {p["session"]} start apple（换成指定水果，短程用 b1）')
            print(f'分步操作时，短程验收  python3 field.py {p["session"]} go-b1 --watch')
            print("先连续预览，核对现场后再确认发车。回到规定起点并重新定位后，再组装完整任务。")
            if p["route"]=="corridor":
                print(f'允许微调读牌位置时用 python3 field.py {p["session"]} go --watch --scout-123，'
                      "保留 1→2→3 顺序。原采点用 go --watch。")
            print(f'另开终端只读看板  python3 field.py {p["session"]} live')
    if p["mode"]=="pair":
        print(f'按场地要求在 S1 记录 A、S2 记录 B，录完后组装两点   python3 field.py {p["session"]} points')
        if p["speed"]<=.07:
            print(f'两车均朝出口时，先做离线直线过门检查  python3 field.py {p["session"]} inspect doors')
            print("经许可两车同时留在起点时，先完成双车核对并启动 nav doors。"
                  "只给 plan 加 --both-maps，合并两张图并核对对车占位。")
    if p["mode"]!="survey":
        print(f'定位服务 localise 保持运行。静止后另开终端  python3 field.py {p["session"]} locate')
        print("加 --dry-run 只估算，不写入。")
        if team_map(p):
            print("三张实物任务牌仍在原墙上、相机朝前时才用门牌辅助")
            print(f'python3 field.py {p["session"]} locate --auto-signs')
            if p["mode"]=="pair":
                print(f'自由摆位先用 python3 field.py {p["session"]} seek --dry-run。去掉 --dry-run 在确认后可让一辆车原地观察。定位后再记 S1 和 S2。')
                print("若 A 在右下朝向任务墙，B 在左上，车头都朝各自出口，可将 --auto-signs 换为 --diagonal。")
            elif p["mode"]=="one":
                print(f'V2 静止复看，仍有歧义时只看转向建议  python3 field.py {p["session"]} seek --dry-run')
                print(f'现场允许转向时可用 python3 field.py {p["session"]} seek，确认后最多原地转一次，不发导航目标。')
    print("可用命令", " ".join(ACTIONS[p["mode"]]))


ZENOH_TOOL = Path.home()/"RMW_zenoh/scripts/workstation.py"
ZENOH_BIN = Path("/opt/ros/humble/lib/rmw_zenoh_cpp/rmw_zenohd")


def field_rmw():
    # The lab default affects only field.py children. Allow an explicit legacy RMW.
    return os.environ.get("RMW_IMPLEMENTATION") or "rmw_zenoh_cpp"


def zenoh_files():
    require(ZENOH_TOOL.is_file() and ZENOH_TOOL.with_name("zenoh_router.sh").is_file()
            and os.access(ZENOH_BIN, os.X_OK),
            "缺少课程 Zenoh 工具或 Humble 路由器，请看操作单 9.3")


def router(args):
    cli = argparse.ArgumentParser(prog="python3 field.py router")
    cli.add_argument("ips", nargs="+", type=ipaddress.IPv4Address)
    cli.add_argument("--show", action="store_true", help="仅显示目标，不连接")
    opt = cli.parse_args(args)
    require(1 <= len(opt.ips) <= 2 and len(set(opt.ips)) == len(opt.ips),
            "填写当天分配的一到两个不同的小车 IP，用空格隔开")
    require(all(not (ip.is_unspecified or ip.is_multicast or ip.is_loopback or ip.is_reserved)
                for ip in opt.ips), "请填写小车的 IPv4 单播地址")
    targets = ",".join(map(str, opt.ips))
    print(f"Zenoh · Humble · TCP 7447 · 目标 {targets}", flush=True)
    if opt.show:
        print("仅预览，没有启动路由或连接小车")
        return
    zenoh_files()
    require(field_rmw()=="rmw_zenoh_cpp", "当前终端指定了其他 RMW，请先执行 export RMW_IMPLEMENTATION=rmw_zenoh_cpp")
    # The staff launcher reads .env from its working directory. Never reuse stale targets.
    with tempfile.TemporaryDirectory(prefix="comp0182-router-") as work:
        (Path(work)/".env").write_text(f"ZENOH_TARGETS={targets}\nZENOH_PORT=7447\n")
        env = dict(os.environ, DISTRO="humble", RMW_IMPLEMENTATION=field_rmw())
        # The robot links are outbound. The workstation listener is only for local nodes.
        env["ZENOH_CONFIG_OVERRIDE"] = 'listen/endpoints=["tcp/127.0.0.1:7447"]'
        print("保留此窗口。列出目标只代表正在尝试，请另开终端执行本场 check。", flush=True)
        try:
            subprocess.run([sys.executable, str(ZENOH_TOOL), "run"], cwd=work, env=env, check=True)
        except KeyboardInterrupt:
            print("已退出路由。重新连接后请再做 check。")
        except subprocess.CalledProcessError as exc:
            raise ValueError("路由器退出。检查上面的错误，确认没有第二个路由占用 7447。") from exc


def clock_bounds():
    """Bound the offset even when the process is descheduled mid-sample."""
    before = time.monotonic()
    wall = time.time()
    return wall - time.monotonic(), wall - before


def clock_spread(bounds):
    """Smallest offset change consistent with all observation intervals."""
    return max(0., max(x for x, _ in bounds) - min(y for _, y in bounds))


def raw_clock_bounds():
    """Linux may slew REALTIME and MONOTONIC together. Compare with unslewed ticks too."""
    try:
        before = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
        wall = time.time()
        return wall - time.clock_gettime(time.CLOCK_MONOTONIC_RAW), wall - before
    except (AttributeError, OSError, ValueError):
        return None


def check_clock(seconds=45):
    print(f"本机计时检查约 {seconds} 秒。可以同时开其他窗口，未访问小车。", flush=True)
    end = time.monotonic() + seconds
    samples = [clock_bounds()]
    raw = [raw_clock_bounds()]
    while time.monotonic() < end:
        time.sleep(.1)
        samples.append(clock_bounds())
        raw.append(raw_clock_bounds())
    delta = clock_spread(samples)
    good = [s for s in raw if s is not None]
    slew = clock_spread(good) if len(good) > 1 else None
    print(f"本机时间相对单调时钟的变化至少 {delta:.3f} 秒。"
          + ("原始计时器不可用，未检查缓慢偏移。" if slew is None else
             f"相对原始计时器的变化至少 {slew:.3f} 秒。"))
    require(delta <= .15,
            f"系统时间相对本机计时器变化至少 {delta:.3f} 秒。即使网络正常，也可能误报消息过期。"
            "停稳并退出任务。在 Windows 日期和时间里点立即同步，等约 60 秒再重测。"
            "若仍失败，按操作单核对 WSL 校时。无需重采点。")
    if slew is not None:
        require(slew <= .15,
                f"检测到本机时钟漂移至少 {slew:.3f} 秒。系统时间和普通计时器可能一起偏移。"
                "按操作单核对 WSL 校时。若刚调整过，等约 60 秒再重测。无需重采点。")
    print(f"PASS: 这 {seconds} 秒内已检查的本机计时变化未超过 0.15 秒。"
          "未检查车端时差或网络。单车 start 随起步检查实时数据，分步或双车流程用 ready。")


def doctor():
    require((Path("/opt/ros/humble/setup.bash")).is_file(),"进入本机 Ubuntu-22.04 WSL 后再执行")
    print(f"实机通信 {field_rmw()}")
    if field_rmw()=="rmw_zenoh_cpp":
        zenoh_files()
        print("Zenoh 工具和路由程序齐全。实机时另开终端运行 field.py router。")
    else:
        print("当前终端指定了其他 RMW。新版车请执行 export RMW_IMPLEMENTATION=rmw_zenoh_cpp")
    for lab in (SEVEN,EIGHT):
        install=lab/"ros2_ws/install"
        pkgs=["planner","encoded_stream_rviz"]+(["mission"] if lab==SEVEN else [])
        files=[install/"setup.bash"]+[install/k/"share"/k/"package.xml" for k in pkgs]
        missing=[str(f.relative_to(ROOT)) for f in files if not f.is_file()]
        require(not missing, f'缺少 {missing}。先在本机编译 Lab {lab.name}')
        print(f"Lab {lab.name} 安装文件齐全")
    m,pixels,key=read_map(LAB9)
    require(key==REFERENCE,"Lab 9 扫描图指纹已改变")
    missing = survey_tools()
    if missing:
        print("提示，现场重新建图还缺", ", ".join(missing))
    else:
        print("建图的 RTAB-Map、地图保存、遥控和 RViz 程序齐全")
    print(f"PASS: 本机文件检查，课程图 {pixels.shape[1]}×{pixels.shape[0]}，{m['resolution']} m/格。未连接真车")


def survey_tools():
    tools = ("rtabmap_slam/rtabmap", "nav2_map_server/map_saver_cli",
             "turtlebot3_teleop/teleop_keyboard", "rviz2/rviz2")
    return [tool for tool in tools if not os.access(Path("/opt/ros/humble/lib")/tool, os.X_OK)]


def inspect_map(path, folder):
    """Plot the original survey raster in metres, with Nav2 unknown cells preserved."""
    import numpy as np
    from matplotlib.figure import Figure
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    info, pixels, key = read_map(path)
    require(info["image"] == path.with_suffix(".pgm").name and info["negate"] == 0,
            "请保留同名的 YAML / PGM 原始文件")
    require(set(np.unique(pixels)).issubset({0, 205, 254, 255}),
            "未识别的地图灰度值。请检查原始 PGM。")
    free, walls, unknown = (int(mask.sum()) for mask in (pixels>=254, pixels==0, pixels==205))
    require(free and walls, "地图缺少墙或空地。保持建图，检查画面后用新名字保存。")
    h, w = pixels.shape
    x, y, _ = info["origin"]
    r = info["resolution"]
    print(f"文件核对通过 {path.relative_to(ROOT)} + {info['image']}  指纹 {key[:12]}")
    print(f"{w} × {h} 格，每格 {r:g} m，含未知区外框 {w*r:.2f} × {h*r:.2f} m。"
          f"空地 {free} 格，墙 {walls} 格，未知 {unknown} 格。")
    colours = ["#182938", "#f8fbfb", "#aabcc2"]
    fig = Figure(figsize=(8.4, 7.4))
    ax = fig.subplots()
    ax.imshow(np.where(pixels==0, 0, np.where(pixels==205, 2, 1)), origin="upper",
              extent=(x, x+w*r, y, y+h*r), interpolation="nearest",
              cmap=ListedColormap(colours), vmin=0, vmax=2)
    ax.set(xlabel="map x (m)", ylabel="map y (m)")
    ax.set_title(f"{path.stem}    /    {w} x {h}    /    {r:g} m per cell    /    {key[:10]}", pad=12)
    ax.grid(alpha=.13)
    fig.legend(handles=[Patch(color=c, label=label) for c,label in zip(colours, ("Occupied","Free","Unknown"))],
               loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=.11, bottom=.15, right=.97, top=.92)
    preview = folder / (path.stem + ".png")
    fig.savefig(preview, dpi=140)
    print(f"预览 {preview.relative_to(ROOT)}。文件可读不能保证墙和门画对了，请核对实景。")
    return preview


def snapshot(p, at, robot):
    return position(notes(p["session"]),at,dict(robot=robot,mode="REAL",domain=p["domain"],
                                                map_sha256=p["map_sha256"]))


def identity(p):
    return dict(robot=p["robots"][0], mode="REAL", domain=p["domain"], map_sha256=p["map_sha256"])


def borrowed_rooms(p):
    folder = notes(p["session"])
    poses, source = room_reference(folder, identity(p))
    # A newer local attempt, even a failed one, always takes precedence.
    return {k: v for k,v in poses.items() if not any(folder.glob(k+"_*.json"))}, source


def reuse_rooms(p, args, show):
    """Only link to reviewed room geometry. No ROS, launch, start or marker copy."""
    from field_map import station_clearance, reading_hint
    slot = p["session"]
    dest = notes(slot) / REFERENCE_FILE
    require(len(args) == 1, f"用法 python3 field.py {slot} reuse <原场次> [--show]，取消用 reuse --clear")
    if args[0] == "--clear":
        require(dest.is_file(), "本场没有参考点")
        if not show:
            dest.unlink()
        print("仅取消本场参考。实测记录保留，重新组装和预览后再用。")
        return
    old = load(name(args[0]))
    require(old["mode"] == p["mode"] == "one" and slot.lower() != old["session"].lower(),
            "请选择另一个单车实测场次")
    require(old["map_sha256"] == p["map_sha256"], "两场地图不一致，不能复用坐标")
    origin = notes(old["session"])
    require(not (origin / REFERENCE_FILE).exists(), "请直接指定原始实测场次")
    cfg = latest_mission(old)
    raw = cfg.read_bytes()
    data = yaml.safe_load(raw)
    require(not data.get("room_reference"), "来源任务也用了参考点，请指定原始实测场次")
    records = {k: json.loads(sorted(origin.glob(k+"_*.json"))[-1].read_text()) for k in STATIONS}
    labels = {int(k): v for k,v in data["marker_id_to_fruit"].items()}
    checked = candidate(records, data["target_fruit"], labels)
    require(data["rooms"] == checked["rooms"] and data["start_pose"] == checked["start_pose"],
            "原任务和最近实测不一致，请核对来源")
    points = {k: records[k]["pose"] for k in STATIONS[1:] if not any(dest.parent.glob(k+"_*.json"))}
    require(points, "本场已有全部房间点的采点记录，未覆盖")
    path = STORE / slot / "arena/map.yaml"
    blocked = [k for k,ok in station_clearance(path, points).items() if not ok]
    require(not blocked, "参考点带余量车身与墙或未知区冲突，请先补录 " + " ".join(blocked))
    ref = dict(target=dict(identity(p), session=slot), source=dict(
        session=old["session"], robot=old["robots"][0], domain=old["domain"],
        stamp=cfg.parent.name, sha256=hashlib.sha256(raw).hexdigest()))
    if dest.exists():
        require(json.loads(dest.read_text()) == ref, "已有其他参考，先核对来源；需取消时用 reuse --clear")
    print(f"同图 {args[0]} ({old['robots'][0]}) → {slot} ({p['robots'][0]})，仅参考", *points)
    for line in reading_hint(path, points):
        print(line)
    if not show and not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("x") as f:
            json.dump(ref, f, indent=2)
    print("只读检查，未写入。" if show else "已登记坐标来源，未连接小车。")
    if not show and p["route"]=="corridor" and team_map(p):
        return start_tip(slot)
    print(f"现场核对布局、定位、ready 和 align。原地 python3 field.py {slot} note A，"
          "先重新预览短程。目标另行组装，门牌现场重读。")


def swap(p):
    pts={f"S{i}":snapshot(p,f"S{i}",r)[:2] for i,r in enumerate(p["robots"],1)}
    require(math.dist(*pts.values())>=.50,"S1、S2 相距不足 50 cm，核对起点、车名和 AMCL")
    return pts


def latest_mission(p):
    folder=notes(p["session"])
    missions=sorted(folder.glob("*/real_mission.yaml"))
    require(missions,"先执行 assemble 并核对七个点")
    config=missions[-1]
    borrowed, source = borrowed_rooms(p)
    poses = dict(borrowed)
    for at in STATIONS:
        if at in borrowed:
            continue
        poses[at] = snapshot(p,at,p["robots"][0])
        last=sorted(folder.glob(at+"_*.json"))[-1]
        require(last.stem.split("_",1)[1]<config.parent.name, "录点有更新，重新 assemble 和 preview")
    data=yaml.safe_load(config.read_text())
    reference = dict(source=source, stations=sorted(borrowed)) if borrowed else None
    require(data.get("room_reference") == reference, "参考坐标发生变化，重新 assemble 和 preview")
    if borrowed:
        require(data["start_pose"] == poses["A"], "A 与本场起点不一致，请重新组装")
        for at in STATIONS[1:]:
            key = "view_pose" if at.startswith("B") else "goal_pose"
            require(data["rooms"]["room_"+at[1]][key] == poses[at], f"{at} 不符合已核对的坐标")
    require(data.get("survey")==dict(robot=p["robots"][0],domain=p["domain"],
            session=p["session"],map_sha256=p["map_sha256"]),"任务配置来自另一场")
    return config


def checked(ticket, key, action=""):
    require(ticket.is_file(), "没有可用的预览记录（未通过、已使用或重新定位）。"+action)
    v=json.loads(ticket.read_text())
    require(v["key"]==key and 0<=time.time()-v["time"]<=300,
            "路线已过五分钟或参数有变化，请重新预览。"+action)
    return v


def clean_env(*, single_lab=False):
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",RMW_IMPLEMENTATION=field_rmw())
    for k in ("MAKEFLAGS MFLAGS MAKEOVERRIDES MAKEFILES GNUMAKEFLAGS PYTHON MISSION_DIR SESSION "
              "FIELD_SESSION CAMERA_TOPIC OBSERVE ROLL SYNC SIM_CAP HOLD_B SIM_FAULT SIM_FAULT_AT TRIAL DELAY_B_STEP "
              "TEST_SHORT FINE_STOP PLANNING_FACTOR REAL_PASS_PLAN REAL_SCHEDULE ROBOTS ROBOT_NAME "
              "ROS_DOMAIN_ID ROS_LOCALHOST_ONLY USE_SIM_TIME LAB7_ROUTE REAL_SPEED MAP CAMERA "
              "LAB7_ANGLED_CORRIDOR LAB7_ARENA_SIM LAB7_SCOUT LAB7_TURN_PROGRESS FIELD_REVIEW B1_REVIEW FIELD_VIEW_YAW FIELD_AMCL "
              "LAB8_FINE_LOCAL LOCATE_PEER LOCATE_MODE LOCATE_SIGNS LOCATE_BAY FIELD_WATCH FIELD_START BOTH_MAPS DOOR_DETOUR").split():
        env.pop(k,None)
    if single_lab:
        # Each Lab 7 Make target sources the overlay it actually needs. An
        # already-sourced /mnt/... overlay otherwise makes every new Python
        # and ELF import probe the Windows mount, even for the base checks.
        install = str((SEVEN / "ros2_ws/install").resolve()) + os.sep
        for key in ("PYTHONPATH", "LD_LIBRARY_PATH"):
            if key in env:
                paths = env[key].split(os.pathsep)
                keep = [v for v in paths if not v.startswith(install)]
                if keep:
                    env[key] = os.pathsep.join(keep)
                else:
                    env.pop(key)
    return env


def open_image(image):
    print(image,flush=True)
    if shutil.which("wslpath") and shutil.which("explorer.exe"):
        try:
            win=subprocess.check_output(["wslpath","-w",str(image)],text=True,timeout=2).strip()
            # Do not let Windows Photos hold the WSL console open or consume
            # the supervised confirmation. Print the original path either way.
            subprocess.Popen(["explorer.exe",win],start_new_session=True,stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            print("未能唤起 Windows 看图，请手动打开上面的文件。")


def last_location(p, replay=False):
    """See only the latest attempt, even if it failed or has no drawing."""
    folder=SEVEN/"logs/locate"/("REAL_"+p["session"])
    attempts=sorted(d for d in folder.glob("*") if d.is_dir() and
                    re.fullmatch(r"\d{8}_\d{6}_\d{6}", d.name))
    require(attempts, "本场还没有定位记录，请先运行 locate")
    last=attempts[-1]
    require((last/"result.json").is_file(), "最新一次未结束或中断，不显示旧图")
    r=json.loads((last/"result.json").read_text(encoding="utf-8"))
    require(all(p[k]==r[k] for k in ("session","map_sha256","domain")) and
            r.get("utc",last.name)==last.name and
            r["robots"] and set(r["robots"])<=set(p["robots"]), "记录与本场的地图、车名或域不符")
    state="已复核" if r["apply"] else "只读，未写入"
    print(f"仅回看历史，不代表当前位置。{last.name} UTC  "
          + (state if r["passed"] else "未通过  "+r.get("reason","请查日志")))
    for robot,data in r["robots"].items():
        print(robot, "写入记录", data["write"])
        if data.get("view"):
            v=data["view"]
            print(f"观察方向 {math.degrees(v['yaw']):+.1f}°",
                  f"里程计实转 {math.degrees(v['measured_yaw']):+.1f}°" if "measured_yaw" in v else
                  ("尝试转向，未确认停稳" if v.get("commanded") else "仅建议"))
            if v.get("commanded") and "measured_yaw" not in v:
                if "last_odom_yaw" in v:
                    print(f"中断前最后一次里程计转角 {math.degrees(v['last_odom_yaw']):+.1f}°，不是最终朝向")
                print("只有转动前的观测。请先确认停车，再重新定位。未显示或复算旧雷达图。")
                continue
        if replay:
            from locate import replay_estimates
            replay_estimates(STORE/p["session"]/"arena/map.yaml",last,robot,data,
                             single=p["mode"]=="one" and not r.get("seek"))
        elif (last/(robot+".png")).is_file():
            open_image(last/(robot+".png"))
        else:
            print("本次没有生成定位图。",last/"result.json")


def recap_pair(p, trials, show):
    """Audit TF logs offline. Never aggregate another pair by a filename prefix."""
    slot=p["session"]
    folder=STORE/slot
    runs=EIGHT/"results/runs"
    prefix=f"REAL_{slot}_"
    require(len(set(trials))==len(trials),"请勿重复计算同一轮")
    chosen=[runs/(prefix+name(t)) for t in trials]
    if show:
        print("仅离线汇总本双车场次的成功、失败、用时和 TF 估计间距。不启动 ROS。")
        return
    records=[]
    for d in chosen or sorted(runs.glob(prefix+"*")):
        file=d/"summary.json"
        require(file.is_file(),f"{d.name} 缺少结果，核对轮次或查看原始记录")
        data=json.loads(file.read_text())
        detail=data["details"]
        if not chosen and detail.get("session")!=slot:
            # Before session tags, a_b / c and a / b_c shared a filename.
            print("未自动归入本场",d.name,"请核对记录。没有场次标记的旧轮次可在 recap 后指定轮次。")
            continue
        require(data["mode"]=="REAL" and detail.get("session",slot)==slot and
                data["robots"]==dict(zip(("A","B"),p["robots"])) and
                str(detail.get("domain"))==str(p["domain"]) and detail["map_sha256"]==p["map_sha256"],
                d.name+" 与本场两车、域或地图不符")
        require(data.get("reason")!="incomplete",d.name+" 尚无结束记录。保留原文件，先确认任务是否结束。")
        records.append(str(d))
    # Locate records have no trial ID. Only include them in an all-session recap.
    from compare_missions import location_rows, write
    locations=[] if chosen else location_rows(SEVEN/"logs",p)
    require(records or locations,"本场还没有可汇总的双车任务或定位")
    dest=folder/"replays"/("recap_"+str(time.time_ns()))
    if not records:
        dest.mkdir(parents=True,exist_ok=False)
        write(dest/"localisation.csv",locations)
        print("只有定位记录，未统计为换位。双车联合定位与单车复核分列。",dest/"localisation.csv")
        return
    cmd=[sys.executable,"-B",str(EIGHT/"scripts/compare_swaps.py"),"--map",str(folder/"arena/map.yaml"),
         "--out",str(dest),*records]
    print(f"汇总 {len(records)} 次执行记录，含失败。车距来自 TF 估计，另用现场录像核对。",flush=True)
    run=subprocess.run(cmd,cwd=EIGHT,env=dict(os.environ,MPLBACKEND="Agg"))
    require(run.returncode==0,"离线汇总未通过，请核对上一条记录。原数据保留。")
    if locations:
        write(dest/"localisation.csv",locations)
        print("另存本场 localisation.csv。联合定位每次计一行，单车复核另标。")
    print("逐次表 runs.csv、汇总表 summary.csv 和回放在",dest)
    open_image(dest/"index.html")


def nav_failure_note(path):
    """Explain a blocked turn in this launch, without reviving warnings from a completed leg."""
    try:
        with path.open("rb") as log:
            log.seek(max(0, path.stat().st_size-65536))
            tail=log.read().decode(errors="replace")
    except OSError:
        return
    leg=tail.rpartition("Received a goal, begin computing control effort.")[2]
    last=leg.rpartition("Reached the goal!")[2]
    if (last.count("detected collision ahead!") >= 2 and
            "Controller patience exceeded" in last and "Goal failed" in last):
        print("本轮最后一段，Nav2 连续预判前方会碰撞，等待后仍无法通过。"
              "先确认停车，核对门口、雷达和车头。单凭这条日志不能认定实际碰撞。", flush=True)
        print("本轮导航日志", path, flush=True)


@contextmanager
def managed_nav(cmd, directory, env, folder, timeout=45):
    """Own only this attempt's Nav2 launch. Keep its log even if activation fails."""
    env=dict(env, PYTHONUNBUFFERED="1", RCUTILS_LOGGING_BUFFERED_STREAM="0",
             RCUTILS_COLORIZED_OUTPUT="0")
    with tempfile.NamedTemporaryFile(dir=folder, prefix="nav_", suffix=".log", delete=False) as log:
        path=Path(log.name)
        print("正在启动本轮 Nav2，日志",path,flush=True)
        proc=subprocess.Popen(cmd, cwd=directory, env=env, stdin=subprocess.DEVNULL,
                              stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline=time.monotonic()+timeout
            with path.open(errors="replace") as output:
                pending=""
                while True:
                    if proc.poll() is not None:
                        tail=path.read_text(errors="replace").splitlines()[-4:]
                        raise ValueError("Nav2 提前退出。"+"\n".join(tail)+f"\n完整日志 {path}")
                    lines=(pending+output.read()).split("\n")
                    pending=lines.pop()
                    if any("lifecycle_manager_navigation" in line and
                           "Managed nodes are active" in line for line in lines):
                        break
                    require(time.monotonic()<deadline, f"Nav2 未按时就绪，请检查 {path}")
                    time.sleep(.2)
            yield proc
        except subprocess.CalledProcessError:
            nav_failure_note(path)
            raise
        finally:
            # The foreground task has already finished or unwound. Never stop
            # the user's separate router, localisation, RViz or another launch.
            for sig,grace in ((signal.SIGINT,10),(signal.SIGTERM,4),(signal.SIGKILL,2)):
                try:
                    os.killpg(proc.pid,sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(timeout=grace)
                    break
                except subprocess.TimeoutExpired:
                    continue
            proc.wait(timeout=2)


def start(p, args, show):
    slot,robot=p["session"],p["robots"][0]
    require(args and args[0] in (*FRUITS,"b1") and args[1:] in ([],["--manual"],["--a1"],["--a2"],["--seek"]),
            "用 start apple 或 start b1。加 --seek 可授权一次观察转向。面向三张牌，右下可加 --a1、左下可加 --a2。已在 RViz 定好位才用 --manual")
    require(p["route"]=="corridor", "start 只适用于单车 corridor 场次")
    target=args[0]
    short=target=="b1"
    manual="--manual" in args
    # A declared bay gives the missing direction without requiring a board
    # in the starting view. The live camera is still checked while recording A.
    if "--seek" in args:
        steps=[("seek",[])]
        print("主动观察可能原地转向。单独确认观察后仍需预览并确认发车。",flush=True)
    else:
        steps=[("align",[])] if manual else [("locate",args[1:] or ["--auto-signs"])]
    steps.append(("note",["A"]))
    if not short:
        steps.append(("assemble",[target]))
    drive=("go-b1",["--watch"]) if short else ("go",["--watch","--scout-123"])
    print(f"{slot} / {robot} / 域 {p['domain']} / {target}。仅限实测场地，三牌仍在原墙。"
          "保留 Z、B、C，退出遥控和手动 nav，车停在起点。",flush=True)
    if manual:
        print("沿用 RViz 中已核实的定位。请确认房间和车头正确，雷达与墙角重合。",flush=True)
    if show:
        print(" → ".join(" ".join([a,*opts]) for a,opts in steps+[("nav",["turns"]),drive]))
        print("记 A 时同步核对地图、雷达、里程计、TF 和三帧相机。看图后输入场次名才发车，结束后关闭本轮 Nav2。")
        return
    require(sys.stdin.isatty(), "请在交互终端运行 start，需现场确认发车")
    for at in (["B1"] if short else STATIONS[1:]):
        snapshot(p,at,robot)
    folder=notes(slot)
    previous=set(folder.glob("A_*.json"))
    missions=set(folder.glob("*/real_mission.yaml"))
    started=time.monotonic()
    print("① 定位并核对地图。② 同步核对雷达、里程计、TF、相机，实测起点。③ 预览后再确认。",flush=True)
    for action,options in steps:
        try:
            command(p,action,options,combined=True,managed=True)
        except subprocess.CalledProcessError:
            if action=="locate":
                print(f"若只剩位置歧义，先在 C 窗口用 2D Pose Estimate 标出真实起点和车头，"
                      f"核对雷达后运行  python3 field.py {slot} start {target} --manual",flush=True)
            raise
        if action=="note":
            files=sorted(folder.glob("A_*.json"))
            require(files and set(files)-previous=={files[-1]}, "未取得本次唯一的新起点 A，请核对本场记录")
            snapshot(p,"A",robot)
            # first_leg always checks the recorded footprint. Don't launch
            # Nav2 just to fail the same test again. The full route uses live A.
            if short and json.loads(files[-1].read_text()).get("map_footprint_clear") is False:
                raise ValueError("短程起点贴墙或压到未知区。先核对定位和摆位，再跑同一条 start。"
                                 "不用重录 B、P，本轮未启动导航")
        if action=="assemble":
            cfg=latest_mission(p)
            require(set(folder.glob("*/real_mission.yaml"))-missions=={cfg} and
                    yaml.safe_load(cfg.read_text())["target_fruit"]==target, "未取得本次指定水果的新任务")
    require(load(slot)==p, "场次配置有变化，请核对后重试")
    print(f"准备完成，用时 {time.monotonic()-started:.1f} 秒。正在启动导航和路线预览。",flush=True)
    with command(p,"nav",["turns"],managed=True):
        require(sorted(folder.glob("A_*.json"))==files and load(slot)==p, "起点或场次已变，请重新核对")
        if not short:
            require(latest_mission(p)==cfg, "本轮任务已变，请重新核对")
        return command(p,*drive)


def command(p, action, args, show=False, *, combined=False, shown=None, managed=False):
    slot,mode,names = p["session"],p["mode"],p["robots"]
    folder=STORE/slot
    pair=mode=="pair"
    if action=="status":
        return status(p)
    if action=="view":
        image=folder/"latest.png"
        require(image.is_file(),"本场还没有预览图，先预览路线")
        if show:
            print(image)
        else:
            open_image(image)
        return
    require(action in ACTIONS[mode], "可用命令 " + " ".join(ACTIONS[mode]))
    if action=="start":
        return start(p,args,show)
    if action=="reuse":
        return reuse_rooms(p, args, show)
    if action=="locate-view":
        require(args in ([],["--replay"]), "回看定位用 locate-view，离线重新估算用 locate-view --replay")
        if show:
            print("只读本场最新一次定位，不启动 ROS。")
            return
        return last_location(p, bool(args))
    if action=="live":
        require(len(args)==int(pair), "单车用 live，双车用 live r01，轮次与 run 相同")
        trial=name(args[0]) if args else None
        if show:
            print("只读本场任务记录。独立终端，不启动 ROS，不发车，Ctrl+C 只关看板。")
            return
        from field_live import follow
        return follow(p,folder,EIGHT,trial,open_image)
    if action=="replay":
        from field_replay import field_page
        require(len(args)==int(pair), "单车用 replay，双车用 replay r01，轮次换成当时的名称")
        trial=name(args[0]) if args else None
        if show:
            print("读取本场已记录轨迹，生成离线回放。不启动 ROS。")
            return
        page=field_page(p,folder,SEVEN,EIGHT,trial)
        print("离线回放。真车位置来自 TF 估计，不能单凭回放确认实际间距或停车。")
        open_image(page)
        return
    if action=="recap":
        if pair:
            return recap_pair(p,args,show)
        from compare_missions import field_recap
        require(not args or len(args)==1 and re.fullmatch(r"[0-9]{8}",args[0]),
                "回看所有日期用 recap，按天导出用 recap 20261215")
        if show:
            print("只读本场记录。带日期时另存当日统计，不启动 ROS。")
            return
        return field_recap(SEVEN/"logs",dict(robot=names[0],domain=p["domain"],session=slot,
                                              map_sha256=p["map_sha256"]),args[0] if args else None)
    if action in ("go","go-b1"):
        single=action=="go-b1"
        # Keep the existing read-only preview and the separate one-shot
        # approval. Never retry a drive or reuse a failed preview.
        report=command(p, "preview-b1" if single else "preview", args, show, combined=True)
        if not show:
            require(report and report.with_suffix(".png").is_file(), "本次预览图缺失，请核对场次后重新预览")
            # A distinct filename per review avoids Windows Photos showing
            # a stale cached latest.png from a previous session or route.
            open_image(report.with_suffix(".png"))
            print("请先看新图和场地，再回这里确认。不要再点 2D Pose Estimate，定位有变请回车取消。")
        return command(p, "drive-b1" if single else "mission",
                       [x for x in args if x != "--watch"], show, shown=report)
    watch = action in ("preview-b1", "preview") and "--watch" in args
    if watch:
        require(args.count("--watch")==1, "--watch 只需一次")
        args = [x for x in args if x != "--watch"]
    robot = "" if pair else names[0]
    if action.endswith(("-a","-b")):
        robot=names[int(action.endswith("-b"))]
    if action=="note":
        require(len(args)==1 and args[0] in (["S1","S2"] if pair else STATIONS),
                "双车录 S1 / S2，单车录 A / B1 / P1 / B2 / P2 / B3 / P3")
        robot=names[1 if args[0]=="S2" else 0]
    if action in ("preview","mission"):
        require(args in ([],["--scout"],["--scout-123"]),
                "预览和完整任务可加 --scout-123 自动选点并保留 1→2→3。允许换序时可用 --scout")
        require(not args or p["route"]=="corridor", "--scout 需要 corridor 规划器")
    elif action=="localise":
        require(args in ([],["compact"]), "定位用 localise（原版）或 localise compact（小场地试用）")
    elif action=="nav" and mode=="one":
        require(not args or (args==["turns"] and p["route"]=="corridor"),
                "单车 corridor 的 nav 可加 turns，在窄场地识别有效的原地转向")
    elif action=="nav" and pair:
        require(args in ([], ["doors"]), "双车用 nav，或用 nav doors 试用 7.5 mm 局部代价图")
    elif action=="seek":
        require(args in ([],["--dry-run"]), "seek 可加 --dry-run 只读。正式运行在确认后最多原地转一次")
    elif action in ("locate","locate-a","locate-b"):
        optics={"--signs","--auto-signs","--diagonal"}
        bays=set(args)&{"--a1","--a2"}
        require(not bays or not pair and len(bays)==1,
                "起点选项只用于单车。面朝三块牌，右下用 --a1，左下用 --a2")
        require(len(args)==len(set(args)) and set(args) <= optics|bays|{"--dry-run"}
                and len(set(args)&optics)<=1,
                "locate 可加 --dry-run 只估算。--auto-signs、--signs、--diagonal 三选一，"
                "均限三块实物牌都在组内实测图的原对面墙上")
        require("--diagonal" not in args or pair and action=="locate",
                "--diagonal 仅限双车都已放好，第一辆在右下，第二辆在左上，车头都正对出口")
    elif action in ("save-map", "inspect-map"):
        require(len(args)<=1, "最多给一个新地图名，例如 save-map scan1b")
    elif action not in {"note","plan","review","run","assemble","preview-b1","drive-b1","inspect"}:
        require(not args, "这条命令不用再加参数")
    lab = SEVEN if mode=="one" else EIGHT
    selected = folder/"arena/map.yaml" if mode!="survey" else EIGHT/"maps"/(slot+".yaml")
    if action in ("save-map", "inspect-map") and args:
        selected = EIGHT/"maps"/(name(args[0])+".yaml")
    swapfile=folder/"swap.yaml"

    def make(target, *, directory=lab, only=None, **extra):
        rel=lambda file: os.path.relpath(file,directory)
        single=robot if only is None else only
        cfg=dict(ENV_FILE=rel(folder/"options.mk"),ROBOT_NAME=single,ROS_DOMAIN_ID=p["domain"],
                 ROS_LOCALHOST_ONLY=0,USE_SIM_TIME="false",MAP=rel(selected),
                 REAL_SPEED=p["speed"],TURTLEBOT3_MODEL="burger")
        if directory==SEVEN:
            cfg.update(CAMERA_TOPIC="",LAB7_ROUTE=p["route"],SESSION=slot,FIELD_SESSION=slot)
        else:
            cfg.update(ROBOTS="" if single else rel(folder/"robots.yaml"),REAL_SWAP=rel(swapfile),
                       OBSERVE=0,ROLL=0,HOLD_B=0,PLANNING_FACTOR=1,CAMERA="false")
        if directory==SEVEN and mode=="one":
            cfg["LAB7_ANGLED_CORRIDOR"]=int(p.get("angled_corridor",False))
            if target in ("rviz","preview-mission","preview-b1","scan-fit","mission","drive-b1"):
                from field_overlay import load_stops
                from field_review import view_yaw
                try:
                    cfg["FIELD_VIEW_YAW"]=view_yaw(load_stops(notes(slot),single,p["domain"],p["map_sha256"]))
                except (ValueError,KeyError,OSError):
                    pass
        if watch and target in ("preview-b1","preview-mission"):
            cfg["FIELD_WATCH"]=1
        cfg.update(extra)
        cmd=["make","--no-print-directory",target]+[f"{key}={v}" for key,v in cfg.items()]
        if show:
            print(f"(cd {directory.name} && RMW_IMPLEMENTATION={shlex.quote(field_rmw())} {shlex.join(cmd)})",flush=True)
        else:
            who=" + ".join(names) if not single or cfg.get("LOCATE_PEER") else single
            print(f"[{slot} · {who} · 域 {p['domain']}] {target}", flush=True)
            if target=="localise" and mode=="one" and p["route"]=="corridor" and team_map(p):
                print(f"保留本窗口。已备齐 B、P 点时，C 开相机，E 留空，D 执行 python3 field.py {slot} status 看起步命令。",flush=True)
            elif target=="localise":
                print(f"保留本窗口。AMCL 激活并停稳后，在另一个窗口执行  python3 field.py {slot} locate",flush=True)
        if not show:
            search={
                "preview-mission":(SEVEN/"logs/previews","REAL_*/routes.png"),
                "preview-b1":(SEVEN/"logs/first_leg"/("REAL_"+slot),"*/routes.png"),
                "review-real":(EIGHT/"results/map_checks","*/reachability.png"),
                "review-pass-real":(EIGHT/"results/map_checks","*/reachability.png"),
                "inspect-swap":(EIGHT/"results/map_checks","*/reachability.png"),
                "inspect-joint":(EIGHT/"results/map_checks","*/reachability.png"),
                "inspect-doors":(EIGHT/"results/map_checks","*/reachability.png"),
                "inspect-relay":(EIGHT/"results/map_checks","*/reachability.png"),
            }
            # A second map is saved only for a blocked pre-dispatch recheck.
            # Look inside the specific reviewed run, never a different robot's.
            recheck=shown is not None and target in ("mission","drive-b1")
            if recheck:
                search[target]=(shown.parent,"recheck_*/routes.png")
            if target in search:
                base,pattern=search[target]
                existing=set(base.glob(pattern))
                if not recheck:
                    (folder/"latest.png").unlink(missing_ok=True)
            completed=False
            clock_start=clock_bounds()
            raw_start=raw_clock_bounds()
            try:
                env=clean_env(single_lab=directory==SEVEN and mode=="one")
                if managed:
                    env["FIELD_START"]="1"
                if target in ("locate","seek","note"):
                    # Tiny matrix solves should not compete with RViz and AMCL.
                    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
                if target=="rviz":
                    model=Path.home()/".local/opt/tb3-rviz/opt/ros/humble"
                    if (model/"share/turtlebot3_description/package.xml").is_file():
                        env["AMENT_PREFIX_PATH"]=str(model)+os.pathsep+env.get("AMENT_PREFIX_PATH","")
                if managed and target=="nav":
                    completed=True
                    return managed_nav(cmd,directory,env,folder)
                subprocess.run(cmd,cwd=directory,env=env,check=True)
                completed=True
            finally:
                if not completed:
                    # WSL may slew wall and monotonic time together. Reuse
                    # the failed step as a sample without delaying startup.
                    drift=clock_spread((clock_start,clock_bounds()))
                    raw_end=raw_clock_bounds()
                    if raw_start is not None and raw_end is not None:
                        drift=max(drift,clock_spread((raw_start,raw_end)))
                    if drift > .15:
                        print(f"这一步内本机计时变化至少 {drift:.3f} 秒。停稳后先检查时钟，"
                              "运行 python3 field.py doctor --clock。不用重录房间点。", flush=True)
                if target in search:
                    images=set(base.glob(pattern))-existing
                    if len(images)==1:
                        new=next(iter(images))
                        shutil.copyfile(new,folder/"latest.png")
                        print("本次路线图",new.relative_to(ROOT))
                        if (combined or recheck) and not completed:
                            print("本轮未通过，打开诊断图。不会自动重试。",flush=True)
                            open_image(new)
                        elif not combined:
                            print(f"在 Windows 上打开图请运行 python3 field.py {slot} view")
            if target in ("preview-mission","preview-b1","review-real","review-pass-real"):
                require(len(images)==1 and (folder/"latest.png").is_file(), "请核对本次预览图")
                return new.with_suffix(".json")

    def map_check():
        make("check-map",directory=SEVEN,only=names[0])

    def confirm(label):
        if show:
            return
        text=f"{' + '.join(names)} / 域 {p['domain']} / {label}"
        print("即将允许真实小车运动",text,flush=True)
        require(sys.stdin.isatty() and input("现场获准、有人看守且已确认停车方法，输入场次名 "+slot+" 继续，直接回车取消 > ").strip()==slot,
                "已取消，未发车")

    if mode=="survey":
        if action=="mapping":
            if not show:
                missing = survey_tools()
                require(not missing, "建图缺少程序 " + ", ".join(missing))
            make("survey-start")
            return make("mapping")
        if action=="live-map":
            return make("survey-live")
        if action=="save-map":
            for file in (selected, selected.with_suffix(".pgm")):
                require(not os.path.lexists(file),
                        f"{file.name} 已存在。保留建图，换新名，例如 python3 field.py {slot} save-map {slot}b")
            make("survey-save")
            make("save-map")
            if not show:
                try:
                    inspect_map(selected, folder)
                except (OSError, ValueError, RuntimeError, ImportError, KeyError, yaml.YAMLError) as exc:
                    raise RuntimeError(f"保存命令已完成，但未能核对文件。保留 {selected.name} 和 PGM，"
                                       f"先不要退出建图。{exc}") from exc
                print(f"查看地图请运行 python3 field.py {slot} inspect-map {selected.stem}")
            return
        if action=="inspect-map":
            if show:
                print("本机读取", selected)
            else:
                open_image(inspect_map(selected, folder))
            return
    if action in ("rviz-a","rviz-b","pose-a","pose-b"):
        return make(action.split("-")[0])
    if action=="localise":
        return make("localise",FIELD_AMCL="compact" if args else "stock",FIELD_SESSION=slot)
    if action=="seek":
        return make("seek",directory=SEVEN,only=names[0],LOCATE_PEER=names[1] if pair else "",LOCATE_BAY="",LOCATE_SIGNS="auto",
                    LOCATE_MODE="observe" if "--dry-run" in args else "apply")
    if action in ("locate","locate-a","locate-b"):
        return make("locate",directory=SEVEN,only=robot or names[0],
                    LOCATE_BAY=next(iter(bays),"")[2:],
                    LOCATE_PEER=names[1] if pair and not robot else "",
                    LOCATE_SIGNS=("diagonal" if "--diagonal" in args else
                                  "auto" if "--auto-signs" in args else int("--signs" in args)),
                    LOCATE_MODE="observe" if "--dry-run" in args else "apply")
    if action=="realign":
        if not show:
            (folder/"mission_review.json").unlink(missing_ok=True)
        return make("fit-initial-pose")
    if action in ("align","align-a","align-b"):
        base=SEVEN/"logs/alignment"/("REAL_"+slot)
        pattern=robot+"_*/alignment.png"
        old=set(base.glob(pattern))
        passed=False
        try:
            make("scan-fit",directory=SEVEN)
            passed=True
        finally:
            images=set(base.glob(pattern))-old
            if not show and len(images)==1 and (not combined or not passed):
                open_image(images.pop())
        return
    if action in ("check","camera"):
        return make("check-hardware" if action=="check" else "check")
    if action=="ready":
        map_check()
        if not pair:
            make("check")
        return make("check-link")
    if action=="note":
        if not managed:  # start measures A and checks /map on one node.
            map_check()
        return make("note",directory=SEVEN,AT=args[0],**({"FIELD_START":1} if managed else {}))
    if action=="assemble":
        require(len(args)==1 and args[0] in FRUITS,"示例 assemble apple，水果以老师分配为准")
        return make("assemble",FRUIT=args[0])
    if action=="teleop":
        if mode=="survey":
            make("survey-live")
        confirm("键盘遥控，先关导航，空格停车")
        return make("teleop",directory=EIGHT)
    if action in ("nav","nav-a"):
        # Managed starts just checked the map before measuring A. The live
        # preview will compare it again after Nav2 starts.
        if not managed:
            map_check()
        if action=="nav-a" and not show:
            print("只启动第一辆车的导航，用于单车在场时留取代价图。"
                  "看到规划窗口提示已留图后，先退出本窗口的 nav-a，保留 localise。")
        if pair and args:
            return make("nav",LAB8_FINE_LOCAL=1)
        return make("nav",**({"LAB7_TURN_PROGRESS":1} if args else {}))
    if action in ("preview-b1","drive-b1"):
        require(args in ([],["ref"]), "使用现场 B1 不加参数。使用课程 B1 才加 ref")
        require(not args or p["source"]=="lab9","换图后不能套用 Lab 9 的 B1 坐标")
        if action=="drive-b1":
            confirm("单段 A 到 B1，先退出遥控")
        return make(action,B1_SOURCE="reference" if args else "measured",
                    B1_REVIEW=shown.parent.name if shown else "")
    if action in ("preview","mission"):
        cfg=latest_mission(p)
        ticket=folder/"mission_review.json"
        if not show:
            print("已选本轮最新任务",cfg.relative_to(ROOT),yaml.safe_load(cfg.read_text())["target_fruit"])
        review_key=[digest(cfg),digest(folder/"profile.json")]
        kwargs=dict(MISSION_DIR=str(cfg.parent.relative_to(SEVEN)))
        option=" "+args[0] if args else ""
        if args:
            kwargs["LAB7_SCOUT"]=123 if args[0]=="--scout-123" else 1
            review_key.append(args[0].removeprefix("--"))
        tip=f"用 python3 field.py {slot} go{option} 重新预览，核对现场再确认。"
        if action=="preview":
            if not show:
                ticket.unlink(missing_ok=True)
            # preview-mission loads the same mission and checks the live map
            # while collecting a stationary laser sample. No redundant ROS startup.
            review=make("preview-mission",**kwargs)
            if not show:
                require(review.is_file(),"没有本次预览记录。"+tip)
                ticket.write_text(json.dumps(dict(time=time.time(),key=review_key,
                                                   review=str(review.relative_to(SEVEN)),sha=digest(review))))
                if not combined:
                    print(f"五分钟内单次有效。核对路线后运行 python3 field.py {slot} mission{option}")
            return review
        if not show:
            reviewed=checked(ticket,review_key,tip)
            require(not shown or reviewed.get("review")==str(shown.relative_to(SEVEN)),
                    "当前记录与打开的路线图不一致。"+tip)
        confirm(f"三房间读牌与停车，目标 {yaml.safe_load(cfg.read_text())['target_fruit']}，先退出遥控")
        if not show:
            require(latest_mission(load(slot))==cfg and [digest(cfg),digest(folder/"profile.json")]==review_key[:2],
                    "确认期间场次或任务有更新。"+tip)
            require(checked(ticket,review_key,tip)==reviewed,"确认期间预览已更换。"+tip)
            report=reviewed.get("review","")
            require(re.fullmatch(r"logs/previews/REAL_[0-9_]+/routes\.json", report) and
                    digest(SEVEN/report)==reviewed.get("sha"),"预览记录有变化。"+tip)
            ticket.unlink()
            print("本次预览已使用。若启动被拦截，先处理提示，再用 go 重新预览。")
        return make("mission",FIELD_REVIEW=report if not show else "logs/previews/REAL_.../routes.json",**kwargs)
    if action=="points":
        pts=swap(p)
        print("双车换位起点",pts)
        if not show:
            content=yaml.safe_dump(pts, default_flow_style=None)
            if swapfile.exists() and swapfile.read_text()!=content:
                backup=folder/f"swap_{time.time_ns()}.yaml"
                shutil.copyfile(swapfile,backup)
                print("旧起点保留在",backup)
            swapfile.write_text(content)
            print("已写",swapfile.relative_to(ROOT))
        return
    if action in ("inspect","plan","review","run") and not show:
        require(swapfile.is_file() and yaml.safe_load(swapfile.read_text())==swap(p),
                "先核对本轮的 S1 和 S2，再执行 points")
    if action=="inspect":
        if args == ["doors-cbs"]:
            args = ["doors_cbs"]
        if len(args) == 1 and args[0] in ("doors", *MAPF_EXTENSIONS):
            headings=[snapshot(p,f"S{i}",r)[2] for i,r in enumerate(p["robots"],1)] if not show else [0,0]
            return make("inspect-doors",YAW_A=headings[0],YAW_B=headings[1],
                        INSPECT_ALGORITHM=args[0])
        require(args in ([],["joint"],["relay"]), "Choose inspect, inspect joint, relay, doors, doors-cbs, reservation or parking")
        return make("inspect-"+args[0] if args else "inspect-swap")
    if action in ("plan","review","run"):
        detour = action=="plan" and "--detour" in args
        if detour:
            require(len(args)==4 and args[1]=="doors" and set(args[2:])=={"--detour","--both-maps"},
                    "可选出口选路用 plan r01 doors --both-maps --detour")
            args=[x for x in args if x!="--detour"]
        both_maps = action=="plan" and args[-1:]==["--both-maps"]
        if both_maps:
            require(len(args)==3 and args[1] in ("doors-sync", "doors-cbs", *DOOR_PLANNERS),
                    "Use --both-maps on a doors, doors-sync, doors-cbs, reservation or parking plan")
            args=args[:-1]
        require(len(args) in (1,2), "例如 plan r01、review r01、run r01 stop")
        trial=name(args[0])
        strategy=args[1] if len(args)>1 else ""
        if strategy in ("doors-sync", "doors-cbs"):
            strategy = strategy.replace("-", "_")
        if action == "plan" and strategy in MAPF_EXTENSIONS:
            require(both_maps, f"{strategy} requires --both-maps with both robots parked")
        schedule=strategy in ("cbs","joint","relay", *DOOR_PLANNERS)
        require(schedule or strategy in (("stop","progress") if action=="run" else ("",)),
                "plan/review 默认会车，或加 cbs、joint、relay、doors、doors-sync、doors-cbs、reservation、parking。run 还可以选 stop、progress")
        if strategy in DOOR_PLANNERS and action!="review":
            require(p["speed"]<=.07, "直行门口模式限速 0.07 m/s。建双车场次时加 --speed 0.07")
        prefix=strategy if schedule else "pass"
        plan=folder/f"{prefix}_{trial}.json"
        reviewed=folder/f"{prefix}_{trial}.review"
        trace=EIGHT/"results/runs"/f"REAL_{slot}_{trial}"
        kwargs={"REAL_SCHEDULE" if schedule else "REAL_PASS_PLAN":str(plan.relative_to(EIGHT))}
        suffix="-real" if schedule else "-pass-real"
        if schedule:
            kwargs.update(SCHEDULE_SOLVER=strategy)
        if strategy in ("joint","relay", *DOOR_PLANNERS):
            kwargs.update(MAX_EXPANSIONS=50000)
        if action=="plan":
            if both_maps:
                kwargs["BOTH_MAPS"]=1
            if detour:
                kwargs["DOOR_DETOUR"]=1
            require(not plan.exists() and not trace.exists(),"轮次已有数据。换新轮次，勿覆盖旧证据")
            map_check()
            return make("plan"+suffix,**kwargs)
        if not show:
            require(plan.is_file(),"请先生成同一轮次、同一算法的路线")
            if schedule:
                saved = json.loads(plan.read_text())
                require(saved.get("planner","cbs")==strategy,"文件标记的规划方法不同")
                if strategy in DOOR_PLANNERS:
                    require((saved.get("solver") == "cbs") == (strategy == "doors_cbs"),
                            "CBS solver label does not match the selected planner")
            key=[digest(f) for f in (plan,swapfile,folder/"profile.json")]
        if action=="review":
            if not show:
                reviewed.unlink(missing_ok=True)
            picture=make("review"+suffix,**kwargs)
            if not show:
                require(key==[digest(f) for f in (plan,swapfile,folder/"profile.json")],"路线已更新，请重新审核")
                open_image(picture.with_suffix(".png"))
                reviewed.write_text(json.dumps(dict(time=time.time(),key=key)))
            return
        if not show:
            require(not trace.exists(),"轮次已使用。重新就位后用新轮次规划")
            checked(reviewed,key)
        if strategy=="doors" and not show:
            n=len(json.loads(plan.read_text()).get("detours",[]))
            if n:
                print(f"本轮出门后会从 {n+1} 条路线中选一次。确认复核图上所有方案都可以走。")
        confirm("双车换位 "+strategy+" "+trial)
        map_check()
        make("check-link")
        if not show:
            require(load(slot)==p and swap(p)==yaml.safe_load(swapfile.read_text())
                    and key==[digest(f) for f in (plan,swapfile,folder/"profile.json")],
                    "确认期间车、场次、起点或路线有更新，请重做本轮规划和复核")
            require(not trace.exists(),"轮次已使用。请勿覆盖本次证据")
            checked(reviewed,key)
            reviewed.unlink()
        return make("execute"+suffix,TRIAL=str(trace.relative_to(EIGHT)),SYNC=int(strategy=="stop"),
                    FIELD_SESSION=slot,**kwargs)
    return make(action)


def failed_step(target, argv):
    """Leave one actionable last line below Make's generic error."""
    if len(argv)>=3 and argv[1]=="start":
        stage={"locate":"定位", "scan-fit":"雷达对图", "note":"记录起点 A",
               "assemble":"组装任务", "preview-b1":"短程预览", "preview-mission":"整程预览"}.get(target)
        if stage:
            return (f"停在{stage}，本轮未发车。先看上面的具体原因。"
                    "处理后在 D 用 start 重新预览，无需手动开 Nav2。")
        if target in ("drive-b1","mission"):
            return "任务未完成。先按现场流程确认车已停稳，再看上面的错误。不要从半路直接重跑。"
    return f"{target} 未通过。先看上一条错误，确认小车已停稳。"


def main(argv):
    if not argv or argv[0] in ("--help","-h","help"):
        print(__doc__)
        print("单车 one  双车 pair  建图 survey  文件检查 doctor")
        print("python3 field.py <场次> status 查看本场可用命令")
        return
    if argv[0]=="router":
        return router(argv[1:])
    if argv[0]=="doctor":
        require(argv[1:] in ([],["--clock"]), "用法 python3 field.py doctor [--clock]")
        doctor()
        if argv[1:]:
            check_clock()
        return
    if argv[0] in ACTIONS:
        return create(argv)
    show="--show" in argv
    args=[x for x in argv if x!="--show"]
    require(len(args)>=2,"例如 python3 field.py s1 status")
    if show:
        print("只显示命令，不启动 ROS")
    command(load(args[0]),args[1],args[2:],show)


if __name__=="__main__":
    try:
        main(sys.argv[1:])
    except subprocess.CalledProcessError as exc:
        raise SystemExit(failed_step(exc.cmd[2], sys.argv[1:])) from None
    except KeyboardInterrupt:
        raise SystemExit("已中断本机命令。目视确认车辆停住，必要时执行现场停机流程。") from None
    except (KeyError,ValueError,OSError,RuntimeError,TypeError,yaml.YAMLError) as exc:
        raise SystemExit(f"STOP: {exc}") from None
