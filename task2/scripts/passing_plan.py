"""Build and revalidate an arena-specific pair. The offline command never moves a robot."""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exercises.supplied.costmap import prepare_costmap
from exercises.supplied.grid import Grid, planar_origin
from exercises.supplied.paths import validate_path
from scripts.native_schedule import plan_for_execution, validate_native, write_native_schedule
from scripts.passing import KEYS, PEER, Gate, NoPassingPair, clear_line, find_routes, length, required_gap, validate_routes
from scripts.planning_case import DEFAULT_CASE, DEFAULT_MAP, LAB, load_case
from scripts.schedule_io import footprint_radius
from scripts.sim_inputs import NAMES


def map_data(filename):
    filename = Path(filename)
    metadata = filename.read_bytes()
    m = yaml.safe_load(metadata)
    x, y, yaw = m["origin"]
    if m["mode"] != "trinary" or yaw or not 0 < m["resolution"] < 1:
        raise ValueError("Use a metric, axis-aligned trinary arena map")
    image = (filename.parent / m["image"]).read_bytes()
    checksum = hashlib.sha256(metadata + b"\0" + image).hexdigest()
    pixels = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if pixels is None:
        raise ValueError("Unreadable map image")
    occupancy = (pixels if m["negate"] else 255 - pixels)[::-1]
    h, w = pixels.shape
    costs = tuple(0 if prob < m["free_thresh"] else 254 if prob > m["occupied_thresh"] else 255
                  for prob in (occupancy / 255.).flat)
    return Grid(w, h, costs, m["resolution"], planar_origin(x, y), "map", True), checksum


def cleared_map(filename, factor=1):
    grid, checksum = map_data(filename)
    tuning = yaml.safe_load((LAB / "config/nav_tuning.yaml").read_text())
    prepared = prepare_costmap(grid.as_costmap(), body_radius_m=tuning["body_radius_m"],
                               body_clearance_m=tuning["body_clearance_m"], planning_factor=factor)
    return Grid.from_costmap(prepared), checksum


def swap_coordinates(filename):
    coords = yaml.safe_load(Path(filename).read_text())
    if not isinstance(coords, dict) or set(coords) != {"S1", "S2"}:
        raise ValueError("Expected a file containing S1 and S2")
    points = {}
    for key, name in zip(KEYS, ("S1", "S2")):
        p = coords[name]
        if not isinstance(p, list) or len(p) != 2 or not all(
            type(x) in (int, float) and math.isfinite(x) for x in p
        ):
            raise ValueError(f"Set {name} to approved [x, y] map coordinates")
        points[key] = tuple(p)
    return points


def sim_endpoints(filename, case):
    scenario = load_case(filename, case)
    starts = {k: scenario.grid.cell_to_map(v.start) for k, v in scenario.robots.items()}
    goals = {k: scenario.grid.cell_to_map(v.goal) for k, v in scenario.robots.items()}
    return starts, goals


def check_registration(grid, reference):
    origin = grid.origin.position
    other = reference.origin.position
    if (grid.frame_id != "map" or (grid.width, grid.height) != (reference.width, reference.height)
            or abs(grid.resolution - reference.resolution) > 1e-7
            or math.dist((origin.x, origin.y), (other.x, other.y)) > 1e-5):
        raise ValueError("Survey geometry and approved map differ. Check map and planning factor.")


def check_swap(starts, approved):
    for k in KEYS:
        if math.dist(starts[k], approved[k]) > 0.15:
            raise ValueError(f"{k} is more than 0.15 m from its approved start; check placement and AMCL")


def checked_survey(grid, map_file, factor=1):
    """Keep measured obstacles as well as the fixed walls and unknown cells."""
    prepared, checksum = cleared_map(map_file, factor)
    check_registration(grid, prepared)
    costs = tuple(max(x, y) for x, y in zip(grid.costs, prepared.costs, strict=True))
    return Grid(grid.width, grid.height, costs, grid.resolution, grid.origin, "map", True), checksum


def survey_mask(grid):
    return ["".join("." if v < 253 else "#" for v in grid.costs[i:i + grid.width])
            for i in range(0, len(grid.costs), grid.width)]


def saved_grid(rows, resolution, origin, reference):
    if len(rows) != reference.height or not all(
        len(row) == reference.width and set(row) <= set(".#") for row in rows
    ):
        raise ValueError("Invalid survey mask")
    grid = Grid(reference.width, reference.height, tuple(0 if v == "." else 254 for v in "".join(rows)),
                resolution, planar_origin(*origin), "map", True)
    check_registration(grid, reference)
    return grid


def build_plan(grid, checksum, starts, goals, robots, mode, yaws=None):
    radius = footprint_radius()
    routes = find_routes(grid, starts, goals, radius, yaws)
    origin = grid.origin.position
    gap = validate_routes(grid, routes, starts, goals, radius)
    # Retain the prepared passability mask so a saved route can be checked
    # segment by segment without treating the second robot as a static wall.
    rows = survey_mask(grid)
    return dict(schema="passing-v1", mode=mode, frame_id="map", robots=robots,
                domain=os.environ.get("ROS_DOMAIN_ID") if mode == "REAL" else None,
                map_sha256=checksum, radius_m=radius, minimum_m=required_gap(radius), swept_m=gap,
                resolution=grid.resolution, origin=[origin.x, origin.y], mask=rows,
                starts=starts, goals=goals, routes=routes)


def plan_from_survey(*, nav2_cost_map, starts, goals, start_xy, goal_xy,
                     map_file, swap_file, names, yaws, native_cbs=False, factor=1, **kwargs):
    """Adapter for the course's plan_from_inputs, after its native footprint check."""
    grid, checksum = checked_survey(Grid.from_costmap(nav2_cost_map), map_file, factor)
    robots = dict(zip(KEYS, names, strict=True))
    initial = {k: start_xy[n] for k, n in robots.items()}
    final = {k: goal_xy[n] for k, n in robots.items()}
    approved = swap_coordinates(swap_file)
    check_swap(initial, approved)
    if final != {k: approved[PEER[k]] for k in KEYS}:
        raise ValueError("Goal coordinates differ from the approved swap")
    for k, n in robots.items():
        if grid.map_to_cell(initial[k]) != starts[n] or grid.map_to_cell(final[k]) != goals[n]:
            raise ValueError("Inconsistent metric and cell endpoints")
    if native_cbs:
        if kwargs.get("method") == "relay":
            from scripts.relay_plan import export
            plan = export(grid, robots, initial, final, kwargs["radius"], kwargs["max_expansions"])
        else:
            plan = plan_for_execution(nav2_cost_map=grid.as_costmap(), starts=starts, goals=goals,
                                      start_xy=start_xy, goal_xy=goal_xy, **kwargs)
        if plan is not None:
            plan.update(mode="REAL", robots=robots, domain=os.environ.get("ROS_DOMAIN_ID"),
                        map_sha256=checksum, mask=survey_mask(grid), planning_factor=factor)
        return plan
    return build_plan(grid, checksum, initial, final, robots, "REAL", {k: yaws[n] for k, n in robots.items()})


def read_cbs(path, map_file, robots, swap_file, *, include_plan=False):
    """Re-check a physical step schedule against the current map, swap and recorded survey."""
    data = json.loads(Path(path).read_text())
    if (not isinstance(data, dict) or data.get("mode") != "REAL" or data.get("robots") != robots
            or data.get("planner","cbs") not in ("joint","cbs","relay","doors","doors_sync","doors_cbs","reservation","parking")
            or not data.get("domain") or data["domain"] != os.environ.get("ROS_DOMAIN_ID")):
        raise ValueError("Regenerate the schedule for the current robot order and ROS domain with make plan-real")
    factor = data["planning_factor"]
    raw = None
    if data.get("planner") in ("doors","doors_sync","doors_cbs","reservation","parking"):
        from scripts.door_lanes import cleared, restore
        raw = restore(data, map_file)
        grid = cleared(raw)
        saved_grid(data["mask"], data["cell_size_m"], data["origin_m"], grid)
        if data["mask"] != survey_mask(grid):
            raise ValueError("门口记录与转身空间不一致，请重新勘测")
    else:
        reference, checksum = cleared_map(map_file, factor)
        if data["map_sha256"] != checksum:
            raise ValueError("Approved map changed. Generate a new CBS plan.")
        grid = saved_grid(data["mask"], data["cell_size_m"], data["origin_m"], reference)
        grid, _ = checked_survey(grid, map_file, factor)
    paths, resolution = validate_native(data, list(robots.values()), footprint_radius())
    approved = swap_coordinates(swap_file)
    check_swap({k: paths[n][0] for k, n in robots.items()}, approved)
    for k, name in robots.items():
        points = paths[name]
        if points[-1] != approved[PEER[k]]:
            raise ValueError("CBS endpoint differs from the approved swap")
        cells = [grid.map_to_cell(p) for p in points]
        if cells[0] == cells[-1] or cells != [tuple(c) for c in data["cells"][name]]:
            raise ValueError("CBS cell and metric routes differ")
        if raw is not None or data.get("planner") == "relay":
            # Roadmap edges are metric chords. All crossed cells are checked
            # by validate() below, independently of the stored graph nodes.
            continue
        validate_path(grid, cells[0], cells[-1], cells, allow_wait=True)
        # A wait cannot move the robot to a different point inside the same cell.
        anchors = {cells[0]: points[0], cells[-1]: points[-1]}
        if any(math.dist(p, anchors.get(c, grid.cell_to_map(c))) > 1e-6
               for c, p in zip(cells, points, strict=True)):
            raise ValueError("Unexpected CBS waypoint within a grid cell")
        if any(not clear_line(grid, p, q) for p, q in zip(points, points[1:])):
            raise ValueError("CBS path crosses a blocked cell")
    if raw is not None or data.get("planner") == "relay":
        paired = {k: paths[n] for k,n in robots.items()}
        if raw is not None:
            from scripts.door_lanes import validate
            cert = validate(grid, raw, paired, data.get("lane_yaws"), footprint_radius(),
                            barrier=data["planner"] not in ("doors", "doors_cbs"))
            search = data.get("search", {})
            if not isinstance(search, dict):
                raise ValueError("Invalid doorway search record")
            if data["planner"] == "doors_cbs":
                counters = search.get("cbs")
                if (data.get("solver") != "cbs" or not search.get("both_maps")
                        or not isinstance(counters, dict)
                        or any(type(counters.get(k)) is not int or counters[k] < 0
                               for k in ("low_calls", "low_expanded", "conflicts", "expanded"))
                        or counters["low_calls"] < 2 or counters["expanded"] < 1):
                    raise ValueError("Door CBS solver, search counters or two-map record missing")
            elif "cbs" in search or data.get("solver") == "cbs":
                raise ValueError("Door CBS requires its original planner label")
            if data["planner"] in ("reservation", "parking"):
                from scripts.mapf_extensions import describe
                meta = search.get("mapf", {})
                priority = meta.get("priority_order")
                if (not search.get("both_maps") or not isinstance(priority, list) or len(priority) != 2
                        or describe(data["planner"], paired, priority[0]) != meta):
                    raise ValueError("Extension priority, method or two-map record changed")
            elif "mapf" in search:
                raise ValueError("An extension schedule requires its original planner label")
        else:
            from scripts.relay_plan import validate
            cert = validate(grid, paired, footprint_radius())
        if cert != data.get("relay") or cert["minimum_m"] != data["minimum_planned_separation_m"]:
            raise ValueError("Relay release rules changed. Regenerate and review the plan.")
    elif "relay" in data:
        raise ValueError("Unexpected relay schedule under another method")
    if "detours" in data:
        if data.get("planner")!="doors" or raw is None or "both_maps" not in data.get("search",{}):
            raise ValueError("绕行只适用于同场取图的 doors 路线")
        from scripts.route_choice import verified
        verified(paired,data["detours"],cert["minimum_m"],
                 lambda p:validate(grid,raw,p,data["lane_yaws"],footprint_radius()))
    if include_plan:
        return paths, resolution, data, raw
    return paths, resolution


def read_plan(path, map_file, *, case_file=DEFAULT_CASE, robots=None, swap_file=None):
    """Reject mixed SIM/REAL artefacts, stale geometry and unverified shortcuts."""
    real = robots is not None
    expected = robots if real else NAMES
    data = json.loads(Path(path).read_text())
    if (not isinstance(data, dict) or data.get("schema") != "passing-v1"
            or data.get("mode") != ("REAL" if real else "SIM") or data.get("frame_id") != "map"
            or data.get("robots") != expected):
        raise ValueError("Wrong passing plan, mode or robot order")
    if real and (not data.get("domain") or data["domain"] != os.environ.get("ROS_DOMAIN_ID")):
        raise ValueError("ROS domain changed after the survey")
    reference, checksum = map_data(map_file)
    if checksum != data.get("map_sha256") or footprint_radius() != data.get("radius_m"):
        raise ValueError("Map or footprint changed. Regenerate the plan.")
    grid = saved_grid(data["mask"], data["resolution"], data["origin"], reference)
    if real:
        # A live mask may additionally exclude obstacles seen at survey time.
        # Never allow a stale/edited mask to erase a fixed wall or unknown area.
        grid, _ = checked_survey(grid, map_file)
        approved = swap_coordinates(swap_file)
        starts = {k: tuple(data["starts"][k]) for k in KEYS}
        check_swap(starts, approved)
        goals = {k: approved[PEER[k]] for k in KEYS}
    else:
        starts, goals = sim_endpoints(map_file, case_file)
        grid, _ = cleared_map(map_file)
    routes = {k: [[tuple(p) for p in leg] for leg in data["routes"][k]] for k in KEYS}
    gap = validate_routes(grid, routes, starts, goals, footprint_radius())
    if not math.isclose(data["swept_m"], gap, abs_tol=1e-8):
        raise ValueError("Stored sweep clearance does not match the routes")
    return routes


def describe(plan):
    print(f"{plan['mode']} | planned independent sweep gap {plan['swept_m']:.3f} m"
          f" | required {plan['minimum_m']:.3f} m")
    for k in KEYS:
        incoming, outgoing = plan["routes"][k]
        gate = Gate.build(plan["routes"], k, plan["radius_m"])
        def xy(p):
            return f"({p[0]:.3f}, {p[1]:.3f})"
        print(f"{k} {plan['robots'][k]}: {xy(incoming[0])} -> bay {xy(incoming[-1])} -> "
              f"{xy(outgoing[-1])} | {length(incoming)+length(outgoing):.2f} m | "
              f"last conflict near {PEER[k]} {xy(gate.before[-1])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--case", type=Path, default=DEFAULT_CASE)
    parser.add_argument("--robots-file", type=Path, default=LAB / "config/extension_robots.yaml")
    parser.add_argument("--output", type=Path, default=Path("results/passing.json"))
    parser.add_argument("--inspect", type=Path, help="check a physical swap on a saved map, no export")
    parser.add_argument("--joint", action="store_true", help="screen only the joint step schedule")
    parser.add_argument("--relay", action="store_true", help="screen a swept relay schedule")
    args = parser.parse_args()
    if (args.joint or args.relay) and (not args.inspect or args.joint and args.relay):
        parser.error("Use one solver with --inspect")
    grid, checksum = cleared_map(args.map)
    if args.inspect:
        start = swap_coordinates(args.inspect)
        print("OFFLINE screen only. Live survey and staff confirmation still required.")
        for key, pt in start.items():
            cell = grid.map_to_cell(pt)
            print(f"{key} {pt}: {cell} {'free' if grid.passable(cell) else 'BLOCKED'}")
        if args.relay:
            from scripts.relay_plan import plan
            _, cert, stats = plan(grid, start, {k:start[PEER[k]] for k in KEYS}, footprint_radius(), 50000)
            print(f"仅静态检查。接力换位共 {stats['moves']} 个动作，复核了 {cert['reachable']} 种进度组合，"
                  f"计划最小车心距 {cert['swept_m']:.3f} m。实际还需现场规划和审核。")
            return
        if args.joint:
            from scripts.joint_search import screen_swap
            ok, message = screen_swap(grid, start, footprint_radius())
            if not ok:
                raise ValueError(message)
            print(message,flush=True)
            return
        try:
            routes = find_routes(grid, start, {k: start[PEER[k]] for k in KEYS}, footprint_radius())
        except NoPassingPair:
            # This is only a static diagnosis. Never export the diagnostic path.
            from scripts.joint_search import diagnose
            print(diagnose(grid, start, footprint_radius()), flush=True)
            raise
        print(f"Offline candidate found, swept gap "
              f"{validate_routes(grid, routes, start, {k: start[PEER[k]] for k in KEYS}, footprint_radius()):.3f} m")
        return
    starts, goals = sim_endpoints(args.map, args.case)
    poses = {p["robot_name"]: p for p in yaml.safe_load(args.robots_file.read_text())}
    if set(poses) != set(NAMES.values()) or any(
        math.dist(starts[k], (poses[n]["x"], poses[n]["y"])) > 0.01 for k, n in NAMES.items()
    ):
        raise ValueError("Spawn both simulated robots at the planning starts")
    yaws = {k: poses[n]["yaw"] for k, n in NAMES.items()}
    plan = build_plan(grid, checksum, starts, goals, NAMES, "SIM", yaws)
    write_native_schedule(args.output, plan)
    describe(plan)
    print(f"Validated SIM passing plan saved to {args.output}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, yaml.YAMLError) as error:
        raise SystemExit(str(error)) from error
