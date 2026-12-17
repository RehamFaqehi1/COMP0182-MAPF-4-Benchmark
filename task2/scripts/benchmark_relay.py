"""Run two simulated robots on the surveyed PGM and digitised Gazebo walls.

The example starts below are a repeatable exercise, not measured
Task 2 coordinates. The starting pose is hidden from both AMCL instances.
Only the judge reads Gazebo poses. No real schedule is written here.
"""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import yaml

LAB8 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB8))
sys.path.append(str(LAB8.parent / "task1/scripts"))
from benchmark_gazebo_locate import (
    CAR,
    PEER,
    DEFAULT,
    SimLaunch,
    stage,
    private_gazebo,
    simulation_routers,
    check_isolation,
    amcl_trial,
)
from benchmark_localisation import CENTRE, FRAME, ROTATION
from field_map import read_map, occupancy, subdivide
from global_localisation import Atlas, delta

LOCATIONS = {CAR: (-1.20, 0.17), PEER: (-0.16, -0.42)}
NAMES = dict(A=CAR, B=PEER)
YAW = math.pi / 2 + ROTATION
BARRIER_PLANNERS = ("reservation", "parking")
EXTENSIONS = (*BARRIER_PLANNERS, "doors_cbs")


def scene(diagonal, inset, bays="right-left"):
    if not diagonal:
        return LOCATIONS
    d = 0.78 - 0.01 * inset
    a, b = bays.split("-")
    x = {"left": -.675, "right": .685}
    return {CAR: tuple(CENTRE + FRAME @ [x[a], -d]), PEER: tuple(CENTRE + FRAME @ [x[b], d])}


def get_plan(box, path, node, destinations, survey, diagonal, *, detour=False, algorithm=None):
    from exercises.supplied.costmap import plan_from_inputs
    from exercises.supplied.grid import Grid
    from scripts.plan_native import read_inputs, map_xy
    from scripts.passing_plan import checked_survey, check_swap, footprint_radius, survey_mask
    from scripts.relay_plan import plan, validate

    if algorithm == "cbs":
        algorithm = "doors_cbs"
    if algorithm in EXTENSIONS and (not diagonal or survey is not None or detour):
        raise ValueError("The extension planners require both live costmaps and the doorway checks")
    inputs = read_inputs(node, destinations)
    if survey is not None:
        inputs[CAR] = survey, *inputs[CAR][1:]
    elif not diagonal:
        raise ValueError("两张实时图只用于对角换位")
    initial = {k: map_xy(inputs[name][1]) for k, name in NAMES.items()}
    targets = {k: map_xy(destinations[name]) for k, name in NAMES.items()}
    if diagonal:
        # No nominal start coordinates are supplied to the door planner.
        # Use each robot's measured pose as the other robot's destination.
        from scripts.door_lanes import from_inputs, restore

        before = time.perf_counter()
        # Save the independent SIM cost layers even when a survey fails.
        np.savez_compressed(box/"costmaps.npz", **{k:np.asarray(inputs[n][0].data) for k,n in NAMES.items()})
        data = from_inputs(
            inputs,
            NAMES,
            path,
            dict(A=targets["B"], B=targets["A"]),
            50000,
            mode="SIM",
            detour=detour,
            both_at_ns=node.get_clock().now().nanoseconds if survey is None else None,
            algorithm=algorithm or "doors",
            barrier=algorithm in BARRIER_PLANNERS,
        )
        data["search"]["plan_s"] = time.perf_counter() - before
        (box / "survey.json").write_text(json.dumps(data, indent=2))
        return {k: data["paths_m"][n] for k, n in NAMES.items()}, data["search"], restore(data, path)
    check_swap(initial, {k: LOCATIONS[name] for k, name in NAMES.items()})
    tuning = yaml.safe_load((LAB8 / "config/nav_tuning.yaml").read_text())

    def solve(*, nav2_cost_map, starts, goals):
        grid, checksum = checked_survey(Grid.from_costmap(nav2_cost_map), path)
        (box / "survey.json").write_text(
            json.dumps(
                dict(mode="SIM", mask=survey_mask(grid), map_sha256=checksum, starts=initial, goals=targets)
            )
        )
        radius = footprint_radius()
        before = time.perf_counter()
        paths, cert, stats = plan(grid, initial, targets, radius, 50000)
        stats["plan_s"] = time.perf_counter() - before
        if validate(grid, paths, radius) != cert:
            raise ValueError("重新验证未得到相同的会车方案")
        return paths, stats, None

    return plan_from_inputs(
        inputs,
        source_robot=CAR,
        planner=solve,
        body_radius_m=tuning["body_radius_m"],
        body_clearance_m=tuning["body_clearance_m"],
    )


def pose3(p):
    q = p.orientation
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    return p.position.x, p.position.y, yaw


def judge(box, report, tracks):
    """Extra independent checks after both controllers have stopped."""
    from benchmark_scout import world_margin

    (box / "truth.json").write_text(json.dumps(tracks, allow_nan=False))
    if min(map(len, tracks.values())) < 2:
        return "独立仿真轨迹不完整"
    errors = {
        k: math.dist(tracks[k][-1][1:3], tracks[other][0][1:3]) for k, other in (("A", "B"), ("B", "A"))
    }
    margins = {k: world_margin(row) for k, row in tracks.items()}
    gap = float(np.diff(np.asarray(tracks["A"])[:, 0]).max())
    report.update(swap_error_m=errors, padded_world_m=margins, max_observer_gap_s=gap)
    if min(margins.values()) <= 0 or max(errors.values()) > 0.05 or gap > 0.55:
        return "独立仿真核对未通过，检查门口余量、终点与采样中断"
    return ""


def drive(box, path, paths, report, args, raw):
    from scripts.execute_schedule import run_trial, Trial, map_data, footprint_radius
    from scripts.relay import compile_relay, planned_gap
    from scripts.relay_plan import ARRIVAL
    from scripts.relay_control import RelayControl

    check_isolation()
    reference, checksum = map_data(path)
    radius = footprint_radius()
    extension = report["strategy"] in EXTENSIONS
    barrier = args.baseline or report["strategy"] in BARRIER_PLANNERS
    schedule, cert = compile_relay(paths, planned_gap(radius, ARRIVAL), barrier=barrier)
    if extension:
        # A plan for a different search or release policy cannot be dispatched.
        saved = json.loads((box / "survey.json").read_text())
        if (raw is None or saved.get("mode") != "SIM" or saved.get("planner") != report["strategy"]
                or saved.get("relay") != cert):
            raise ValueError("Extension plan and simulation schedule do not match")
        if report["strategy"] == "doors_cbs":
            # CBS shares Joint A*'s independent release policy. Verify the route and
            # solver identity too, as a schedule alone cannot identify a planner.
            search = saved.get("search", {})
            if (barrier or args.detour or saved.get("solver") != "cbs" or report.get("solver") != "cbs"
                    or "both_maps" not in search or not search.get("cbs")
                    or search["cbs"] != report["search"].get("cbs") or "detours" in saved
                    or saved.get("map_sha256") != checksum or saved.get("robots") != NAMES
                    or saved.get("paths_m") != {n: [list(p) for p in paths[k]] for k, n in NAMES.items()}):
                raise ValueError("CBS survey and requested simulation do not match")
    delay_step = None
    if args.delay:
        delay_step = next(i for i in range(1, len(paths["B"])) if paths["B"][i] != paths["B"][i - 1])
    details = dict(
        map_sha256=checksum,
        relay=cert,
        delay_b_step=delay_step,
        delay_s=args.delay,
        fault=None,
        observe_sim=True,
        domain="46",
        field_checks=True,
        compact=True,
        search=report["search"],
        scene=report["scene"],
        doors=args.diagonal,
    )
    if report["strategy"] == "doors_cbs":
        details["solver"] = "cbs"
    trial = Trial(
        box / "trial",
        mode="SIM",
        strategy=report["strategy"],
        robots=NAMES,
        paths=paths,
        minimum_m=2 * radius,
        details=details,
    )
    settings = dict(
        world_paths=paths,
        robot_names=NAMES,
        use_sim_time=True,
        test_field=True,
        arrival_tolerance=ARRIVAL,
        delay_b_step=delay_step,
        delay_seconds=args.delay,
    )
    tracks = {k: [] for k in NAMES}

    def record(t, msg):
        if not tracks["A"] or t - tracks["A"][-1][0] >= 0.039:
            for k, n in NAMES.items():
                tracks[k].append([t, *pose3(msg.pose[msg.name.index(n)])])

    branches=None
    if args.detour:
        from scripts.door_lanes import cleared, validate
        from scripts.route_choice import verified
        data=json.loads((box/"survey.json").read_text())
        branches=data["detours"]
        grid=cleared(raw)
        verified(paths,branches,schedule.minimum,
                 lambda p:validate(grid,raw,p,data["lane_yaws"],radius))
    def dispatch(node):
        node.record_gazebo = record
        if raw is not None:
            from scripts.door_lanes import Walls

            node.door_walls = Walls(raw, radius)
        RelayControl(node, schedule, barrier=barrier, detours=branches).run()

    status = run_trial(settings, trial, reference, dispatch, observer="/judge/model_states")
    report.update(duration_s=trial.info["duration_s"], reason=trial.info["reason"])
    if args.detour:
        report["choice"]=trial.info["details"].get("choice")
    issue = judge(box, report, tracks)
    if status or issue:
        raise RuntimeError(report["reason"] or issue or "换位未完成")
    report["success"] = True


def exercise(box, report, args):
    check_isolation()
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data
    from gazebo_msgs.msg import ModelStates
    from geometry_msgs.msg import PoseStamped
    from scripts.plan_native import read_inputs

    stage(box, True)
    path = subdivide(DEFAULT, box / "arena", 3)
    info, pixels, key = read_map(path)
    task_file = box / "config/static/sim_task.yaml"
    task = yaml.safe_load(task_file.read_text())
    locations = report["starts"]
    task["start"]["pose_arena"] = [*((np.array(locations[CAR]) - CENTRE) @ FRAME).tolist(), YAW - ROTATION]
    task_file.write_text(yaml.safe_dump(task))
    os.environ.update(
        ROS_LOG_DIR=str(box / "ros"),
        MAP=str(path),
        LAB8_FINE_LOCAL="0",
        LAB8_SIM_CAP="0.07",
        LAB7_ARENA_SIM="1",
        LAB8_ARENA_SIM="1",
        USE_SIM_TIME="true",
        ROBOT_NAME=CAR,
    )
    rclpy.init(args=[])
    node = Node("swap_judge", parameter_overrides=[Parameter("use_sim_time", value=True)])
    sim = SimLaunch(box, node)
    samples = {name: [] for name in locations}

    def receive(msg):
        for name, records in samples.items():
            if name in msg.name:
                p = msg.pose[msg.name.index(name)]
                records.append(pose3(p))

    node.create_subscription(ModelStates, "/judge/model_states", receive, qos_profile_sensor_data)
    atlas = Atlas(info, occupancy(info, pixels))
    goals = {}
    for name, other in ((CAR, PEER), (PEER, CAR)):
        p = PoseStamped()
        p.header.frame_id = "map"
        if not args.diagonal:
            p.pose.position.x, p.pose.position.y = locations[other]
        p.pose.orientation.w = 1.0
        goals[name] = p

    def locate(name):
        fit = amcl_trial(box, len(report["locate"]), atlas, path, key, info, pixels, "auto", single=name)
        (box / (name + "_pose.json")).write_text(json.dumps(fit, indent=2, ensure_ascii=False))
        if not fit["accepted"]:
            raise RuntimeError(name + " 未能自主定位。" + fit.get("reason", ""))
        err, yaw = delta(fit["checked"]["pose"], samples[name][-1])
        report["locate"][name] = dict(error_m=err, error_deg=math.degrees(yaw), elapsed_s=fit["elapsed_s"])
        if err > 0.05 or yaw > math.radians(5):
            raise RuntimeError(name + " 仿真评测发现定位超出 5 cm 或 5°，结束本次实验")

    def nav(name, tag=None):
        tag = tag or name + "_nav"
        sim.start(
            tag,
            [
                "ros2",
                "launch",
                "./launch/navigate_robot.launch.py",
                "robot_name:=" + name,
                "use_sim_time:=true",
            ],
            LAB8,
        )
        sim.active(tag)

    try:
        sim.start(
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
        sim.wait(lambda: len(samples[CAR]) >= 10, "A 仿真车就位")
        sim.start(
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
        sim.active("amcl")
        survey = None
        if not args.both_maps:
            locate(CAR)
            nav(CAR, "survey_nav")
            survey = read_inputs(node, {CAR: goals[CAR]})[CAR][0]
            print("已留存 A 单独在场时的实时代价地图", flush=True)
            sim.stop("survey_nav")
        x, y = locations[PEER]
        sim.start(
            "spawn",
            [
                "ros2",
                "launch",
                "./launch/spawn_robot.launch.py",
                "robot_name:=" + PEER,
                f"x:={x}",
                f"y:={y}",
                f"yaw:={YAW - math.pi + math.radians(args.b_yaw_deg) if args.diagonal else YAW}",
                "camera:=true",
            ],
            LAB8,
        )
        sim.wait(lambda: len(samples[PEER]) >= 10, "B 仿真车就位")
        sim.start(
            "amcl_b",
            [
                "ros2",
                "launch",
                "./launch/localise_robot.launch.py",
                "robot_name:=" + PEER,
                "use_sim_time:=true",
                "seed_start:=false",
            ],
            LAB8,
        )
        sim.active("amcl_b")
        if args.diagonal:
            fit = amcl_trial(
                box, 1, atlas, path, key, info, pixels, "auto", pair=True, diagonal=args.placement, seek=bool(args.bays)
            )
            (box / "both.json").write_text(json.dumps(fit, indent=2, ensure_ascii=False))
            if not fit["accepted"]:
                raise RuntimeError("联合定位未通过 " + fit.get("reason", ""))
            report["pair_s"] = fit.get("elapsed_s")
            for name, other in ((CAR, PEER), (PEER, CAR)):
                estimated = fit["robots"][other]["checked"]["pose"]
                goals[name].pose.position.x, goals[name].pose.position.y = estimated[:2]
                err, ang = delta(estimated, samples[other][-1])
                report["locate"][other] = dict(error_m=err, error_deg=math.degrees(ang))
                if err > 0.05 or ang > math.radians(5):
                    raise RuntimeError(other + " 联合定位超出 5 cm 或 5°，结束仿真评测")
        else:
            locate(PEER)
        if args.diagonal:
            os.environ["LAB8_FINE_LOCAL"] = "1"
        report["local_grid_m"] = 0.0075 if args.diagonal else 0.025
        if args.diagonal:
            report["bay_stop_xy_m"] = 0.020
        from scripts.sim_configuration import rviz_configuration
        cfg = rviz_configuration(LAB8, NAMES)
        ui = cfg["Visualization Manager"]
        ui["Global Options"]["Frame Rate"] = 15
        ui["Views"]["Current"].update(X=-0.64, Y=0.07, Scale=150)
        view = box / "swap.rviz"
        view.write_text(yaml.safe_dump(cfg))
        sim.start("rviz", ["rviz2", "-d", str(view), "--ros-args", "-p", "use_sim_time:=true"], LAB8)
        nav(CAR)
        nav(PEER)
        paths, report["search"], raw = get_plan(box, path, node, goals, survey, args.diagonal,
                                               detour=args.detour, algorithm=args.algorithm)
        print("会车路径已复核", report["search"], flush=True)
        node.destroy_node()
        node = None
        rclpy.shutdown()
        drive(box, path, paths, report, args, raw)
    finally:
        sim.close()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--zenoh", action="store_true", help="use two private Zenoh routers")
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--diagonal", action="store_true")
    p.add_argument("--b-yaw-deg", type=int, default=0, choices=range(-18, 19), metavar="DEG",
                   help="SIM only: perturb B's initial heading without telling the locator")
    p.add_argument("--both-maps", action="store_true", help="plan with both robots in place")
    p.add_argument("--algorithm", choices=("doors", "cbs", *EXTENSIONS),
                   help="planner for --bays or --diagonal --both-maps (default: doors / Joint A*)")
    p.add_argument("--detour", action="store_true", help="one branch at the first verified exit")
    p.add_argument("--placement", action="store_true", help="declare opposing headings to the locator")
    p.add_argument(
        "--inset-cm", type=int, default=0, choices=range(-8, 9), help="SIM start depth perturbation"
    )
    p.add_argument("--delay", type=float, default=0.0)
    p.add_argument("--bays", choices=("left-left","left-right","right-right","right-left"),
                   help="SIM spawn only, lower and upper bay, no side hint to localisation")
    args = p.parse_args()
    if args.algorithm == "cbs":
        args.algorithm = "doors_cbs"
    if args.bays:
        if args.placement:
            p.error("--bays uses blind localisation")
        args.diagonal = args.both_maps = True
    extension = args.algorithm in EXTENSIONS
    if args.algorithm and not args.diagonal:
        p.error("--algorithm requires --diagonal or --bays")
    if extension and not args.both_maps:
        p.error("reservation, parking and CBS require --both-maps or --bays")
    if extension and (args.baseline or args.detour):
        p.error("--baseline and --detour only apply to the original doors planner")
    if args.both_maps and not args.diagonal:
        p.error("--both-maps 仅用于对角实验")
    if args.detour and (not args.both_maps or args.baseline):
        p.error("--detour 需要 --diagonal --both-maps 且不和 --baseline 同用")
    if args.inset_cm and not args.diagonal:
        p.error("--inset-cm 仅用于对角实验")
    if args.b_yaw_deg and not args.diagonal:
        p.error("--b-yaw-deg 仅用于对角仿真")
    if args.placement and not args.diagonal:
        p.error("--placement 仅用于对角实验")
    if not 0 <= args.delay <= 60:
        p.error("延迟须在 0 到 60 秒内")
    if not args.private:
        return private_gazebo(__file__, sys.argv[1:], overlay=True)
    check_isolation()
    parent = Path.home() / ".local/state/comp0182-practice"
    parent.mkdir(exist_ok=True, parents=True)
    box = Path(tempfile.mkdtemp(prefix="GAZEBO-swap-", dir=parent))
    print("隔离 Gazebo 双车记录", box, flush=True)
    report = dict(
        scene="team wall approximation, example starts only",
        rmw=os.getenv("RMW_IMPLEMENTATION"),
        success=False,
        locate={},
        strategy=args.algorithm if extension else ("relay_sync" if args.baseline else "relay"),
        starts=scene(args.diagonal, args.inset_cm, args.bays or "right-left"),
        bays=args.bays,
        diagonal=(args.bays in ("left-right","right-left") if args.bays else args.diagonal),
        planner=args.algorithm if extension else (
            ("doors_sync" if args.baseline else "doors") if args.diagonal else "relay"),
        placement_hint=args.placement,
        both_maps=args.both_maps,
        detour=args.detour,
        inset_cm=args.inset_cm,
        b_yaw_deg=args.b_yaw_deg,
        delay_s=args.delay,
    )
    if args.algorithm == "doors_cbs":
        report["solver"] = "cbs"
    try:
        with simulation_routers(box, args.zenoh):
            exercise(box, report, args)
    except (RuntimeError, OSError, ValueError) as exc:
        report["reason"] = str(exc)
    finally:
        (box / "verification.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("PASS" if report["success"] else "STOP", report)
    return int(not report["success"])


if __name__ == "__main__":
    raise SystemExit(main())
