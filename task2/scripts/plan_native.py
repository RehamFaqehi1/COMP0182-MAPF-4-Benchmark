#!/usr/bin/env python3
"""Plan from a parked survey or both live Nav2 costmaps and current map-frame poses."""

import argparse
import math
import sys
from functools import partial
from pathlib import Path

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from rclpy.utilities import remove_ros_args
from tf2_ros import Buffer, TransformListener


def read_inputs(node, goals):
    from scripts.ros_planning_inputs import read_planning_inputs

    # Subscribe afresh so the planning phase cannot reuse a survey-time pose.
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    try:
        return read_planning_inputs(node, buffer, goals)
    finally:
        listener.unregister()


def plan_and_validate(*, nav2_cost_map, starts, goals, radius, max_expansions=10000):
    from exercises.cbs import cbs_plan
    from exercises.space_time_astar import space_time_a_star
    from exercises.supplied.grid import Grid
    from exercises.supplied.paths import validate_path
    from scripts.schedule_io import validate_clearance

    paths = cbs_plan(
        nav2_cost_map=nav2_cost_map, starts=starts, goals=goals,
        low_level=space_time_a_star, min_separation_m=2 * radius,
        max_expansions=max_expansions,
    )
    if paths is None:
        return None
    if set(paths) != set(starts):
        raise ValueError("Native schedule must contain a path for every robot")
    grid = Grid.from_costmap(nav2_cost_map)
    for name, path in paths.items():
        validate_path(grid, starts[name], goals[name], path, allow_wait=True)
    validate_clearance(paths, grid.resolution, radius)
    return paths


def configured_swap(robots_file, swap_file):
    from scripts.real_robots import real_robot_names

    robots = real_robot_names(robots_file)
    if len(robots) != 2:
        raise ValueError("A physical swap requires two allocated robot namespaces")
    positions = yaml.safe_load(swap_file.read_text())
    if not isinstance(positions, dict) or set(positions) != {"S1", "S2"}:
        raise ValueError("Set S1 and S2 in the swap file")
    for name, point in positions.items():
        if (
            not isinstance(point, list) or len(point) != 2
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in point)
        ):
            raise ValueError(f"Set {name} to the approved [x, y] map coordinates")
    return robots[0], [(robots[0], *positions["S2"]), (robots[1], *positions["S1"])]


def map_xy(pose):
    point = pose.pose.position
    return point.x, point.y


def map_yaw(pose):
    q = pose.pose.orientation
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))


def main():
    from exercises.supplied.costmap import plan_from_inputs
    from scripts.native_schedule import plan_for_execution, write_native_schedule

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="survey robot namespace")
    parser.add_argument(
        "--goal", action="append", nargs=3, default=[],
        metavar=("ROBOT", "X", "Y"), help="goal in map metres, once per robot",
    )
    parser.add_argument("--robots-file", type=Path, help="allocated robots, in S1 then S2 order")
    parser.add_argument("--swap", type=Path, help="approved S1 and S2 map positions")
    parser.add_argument("--nav-tuning", required=True, type=Path, help="active nav_tuning.yaml")
    parser.add_argument("--planning-factor", type=int, choices=(1, 2), default=1)
    parser.add_argument("--max-expansions", type=int, default=10000)
    extensions = ("reservation", "parking", "doors_cbs")
    parser.add_argument("--method", choices=("cbs","joint","relay","doors","doors_sync", *extensions), default="cbs",
                        help="two-agent solver for an approved, freshly surveyed schedule")
    parser.add_argument("--both-maps", action="store_true", help="use both live grids with parked robots")
    parser.add_argument("--detour", action="store_true", help="review multiple courses with shared exits")
    parser.add_argument("--output", type=Path, help="export the validated metric execution plan")
    use = parser.add_mutually_exclusive_group()
    use.add_argument("--passing-map", type=Path, help="use passing bays on this approved live map")
    use.add_argument("--approved-map", type=Path, help="bind the swap to this approved map")
    args = parser.parse_args(remove_ros_args()[1:])
    if args.method != "cbs" and not args.approved_map:
        parser.error(f"Use {args.method} with --approved-map, --swap and --output")
    extension = args.method in extensions
    doors = args.method in ("doors", "doors_sync") or extension
    if extension and not args.both_maps:
        parser.error(f"{args.method} requires --both-maps with both robots parked")
    if args.detour and (args.method!="doors" or not args.both_maps):
        parser.error("--detour 需要 doors --both-maps")
    if args.both_maps and not doors:
        parser.error("--both-maps requires doors, doors_sync, doors_cbs, reservation or parking")
    if doors and (args.planning_factor != 1 or args.passing_map):
        parser.error("doors 需要原始分辨率的 --approved-map 和实时勘测")
    if args.approved_map and (not args.swap or not args.output):
        parser.error("--approved-map requires --swap and --output")
    if args.passing_map and (not args.swap or not args.output or args.planning_factor != 1):
        parser.error("Passing requires --swap, --output and the native survey resolution")

    if args.swap:
        if not args.robots_file or args.source or args.goal:
            parser.error("Use --swap with --robots-file, or use --source with --goal")
        source, goal_values = configured_swap(args.robots_file, args.swap)
    else:
        if not args.source or not args.goal or args.robots_file:
            parser.error("Supply both --source and --goal, or use a swap file")
        source, goal_values = args.source, args.goal

    goals = {}
    for name, x, y in goal_values:
        if name in goals:
            parser.error(f"duplicate goal for {name}")
        x, y = float(x), float(y)
        if not (math.isfinite(x) and math.isfinite(y)):
            parser.error(f"{name} goal must have finite map coordinates")
        goal = PoseStamped()
        goal.header.frame_id = "map"
        goal.pose.position.x = x
        goal.pose.position.y = y
        goal.pose.orientation.w = 1.0
        goals[name] = goal
    if source not in goals:
        parser.error("The survey robot must have a goal")
    if args.output and len(goals) != 2:
        parser.error("An execution plan needs two robots")
    tuning = yaml.safe_load(args.nav_tuning.read_text())

    rclpy.init()
    node = rclpy.create_node("native_costmap_planner")
    try:
        if args.both_maps:
            print("两车都留在起点。核对两张实时代价图、对车占位与静态墙。")
            inputs = read_inputs(node, goals)
            both_at = node.get_clock().now().nanoseconds
        else:
            both_at = None
            survey, _, _ = read_inputs(node, {source: goals[source]})[source]
            print(f"已保留 {source} 的代价图。此窗口先不要按回车。", flush=True)
            print("确认第二辆车没有被当成墙。若使用 nav-a，先在对应窗口 Ctrl+C 退出 nav-a，"
                  "保留 localise。等两车放到核准起点、停稳并定位后，再给两车启动 nav。", flush=True)
            input("两车位置和现场没有其他变化、Nav2 都已激活，回车开始规划。取消按 Ctrl+C。")
            inputs = read_inputs(node, goals)
            _, current, goal = inputs[source]
            inputs[source] = (survey, current, goal)
        if doors:
            from scripts.door_lanes import from_inputs
            from scripts.passing_plan import KEYS, swap_coordinates, footprint_radius

            if not math.isclose(math.sqrt(2) * (tuning["body_radius_m"] + tuning["body_clearance_m"]),
                                footprint_radius(), abs_tol=1e-9):
                raise ValueError("车身参数已变化，请重新核对配置")
            result = from_inputs(inputs, dict(zip(KEYS,goals,strict=True)), args.approved_map,
                                 swap_coordinates(args.swap), args.max_expansions, mode="REAL",
                                 barrier=args.method in ("doors_sync", "reservation", "parking"),
                                 both_at_ns=both_at,
                                 detour=args.detour, **({"algorithm": args.method} if extension else {}))
            if result["planner"] != args.method:
                raise ValueError("The returned plan does not match the selected planner")
            if args.method == "doors_cbs":
                if result.get("solver") != "cbs" or not result["search"].get("cbs"):
                    raise ValueError("Door CBS search record is missing")
                print("Door CBS search", result["search"]["cbs"])
            for car, door in result["search"]["doors"].items():
                kind = "先在房内短走对正，再直行" if "inner" in door else "直接对准出口"
                print(f"{car} {kind}，起步转角 {door['heading_correction_deg']:+.1f}°，"
                      f"门洞额外净距 {100*door['spare_m']:.1f} cm。")
                if "shift_m" in door:
                    print(f"  门外转向点微调 {1000*door['shift_m']:.1f} mm，"
                          f"原余量 {1000*door['original_spare_m']:.1f} mm，起终点不变。")
            if args.detour:
                n=len(result["detours"])
                print(f"同一出门首段，{n+1} 条可复核路线。"
                      +("出门后只选一次，须先核对每条路线。" if n else "没有可缩短预估用时的备选，按原路线走。"))
            if args.both_maps:
                extra = result["search"]["both_maps"]
                print("两车同场取图。仅 A 标为阻塞的格子", extra["blocked_only_a"],
                      "仅 B 标为阻塞的格子", extra["blocked_only_b"])
                if "peer_core_cells" in extra:
                    print("两侧均确认对车占位，按完整移动的车身检查间距，保留墙和未知区。")
                if result["search"].get("staggered"):
                    print("两车共用狭窄出口，先让一车驶入侧方空位。请核对预览中的等待顺序。")
        else:
            planner = plan_and_validate
            if args.output:
                method = plan_for_execution
                if args.passing_map or args.approved_map:
                    from scripts.passing_plan import plan_from_survey

                    method = partial(
                        plan_from_survey, map_file=args.passing_map or args.approved_map, swap_file=args.swap,
                        native_cbs=bool(args.approved_map), factor=args.planning_factor,
                        method=args.method,
                        names=list(goals),
                        yaws={name: map_yaw(pose) for name, (_, pose, _) in inputs.items()},
                    )
                planner = partial(
                    method,
                    start_xy={name: map_xy(current) for name, (_, current, _) in inputs.items()},
                    goal_xy={name: map_xy(goal) for name, goal in goals.items()},
                )
            result = plan_from_inputs(
                inputs,
                source_robot=source,
                planning_factor=args.planning_factor,
                body_radius_m=tuning["body_radius_m"],
                body_clearance_m=tuning["body_clearance_m"],
                planner=planner,
                radius=math.sqrt(2) * (tuning["body_radius_m"] + tuning["body_clearance_m"]),
                max_expansions=args.max_expansions,
            )
    except (ValueError, TimeoutError) as error:
        if extension:
            raise SystemExit(f"{args.method} planning stopped before dispatch. {error}") from error
        if args.both_maps:
            raise SystemExit(f"双图规划未通过，未发车。{error}\n"
                             "核对两车定位和门口。若同伴被当成墙，取得许可后可改用 A 单独留图。") from error
        raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

    if result is None:
        raise SystemExit("No feasible plan on the surveyed costmap")
    if args.output:
        result["source_robot"] = source
        write_native_schedule(args.output, result)
        print(f"Validated execution plan saved to {args.output}")
        if args.passing_map:
            from scripts.passing_plan import describe

            describe(result)
            return
        print(f"{result.get('planner','cbs')} grid: {result['cell_size_m']:.3f} m | "
              f"planned clearance: {result['minimum_planned_separation_m']:.3f} m")
        for name, path in result["paths_m"].items():
            print(f"{name}: {path[0]} -> {path[-1]} | {len(path) - 1} logical steps")
    else:
        for name, path in result.items():
            print(f"{name}: {path}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from exercises.supplied.planner_api import SearchLimitReached

    try:
        main()
    except (
        OSError, ValueError, EOFError, yaml.YAMLError, NotImplementedError, SearchLimitReached,
    ) as error:
        raise SystemExit(str(error)) from error
