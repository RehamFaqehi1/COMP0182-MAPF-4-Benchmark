#!/usr/bin/env python3
"""Plan a Task 2 position swap on a saved map without starting ROS or moving robots."""

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
from itertools import pairwise
import json
import math
import re
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import yaml

TASK2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK2))
sys.path.append(str(TASK2.parent / "task1/scripts"))
from scripts import door_lanes
from scripts.benchmark_relay import CAR, PEER, DEFAULT, YAW, scene
from scripts.passing_plan import map_data
from scripts.schedule_io import footprint_radius
from field_map import preserve_unknown, subdivide


def plan_demo(algorithm, map_file, a=None, b=None):
    """Use the same right-left test placement and map subdivision as sim-swap."""
    if algorithm == "cbs":
        algorithm = "doors_cbs"
    if (a is None) != (b is None):
        raise ValueError("Provide both --a and --b or omit both")
    if a is None:
        case = scene(True, 0)
        a = (*case[CAR], YAW)
        b = (*case[PEER], YAW - math.pi)
    if not all(math.isfinite(v) for v in (*a, *b)):
        raise ValueError("Positions and headings must be finite")
    starts = {"A": tuple(a[:2]), "B": tuple(b[:2])}
    goals = {"A": starts["B"], "B": starts["A"]}
    yaws = {"A": a[2], "B": b[2]}
    with TemporaryDirectory() as tmp:
        # The shared helper prints its own localised status line.
        with redirect_stdout(None):
            path = subdivide(map_file, Path(tmp) / "arena", 3)
        preserve_unknown(path)
        raw, checksum = map_data(path)
    grid = door_lanes.cleared(raw)
    radius = footprint_radius()
    barrier = algorithm in ("reservation", "parking")
    before = perf_counter()
    paths, cert, search = door_lanes.plan(
        grid, raw, starts, goals, yaws, radius, 50000, algorithm=algorithm
    )
    elapsed = perf_counter() - before
    checked = door_lanes.validate(grid, raw, paths, yaws, radius, barrier=barrier)
    if checked != cert:
        raise ValueError("Route revalidation gave a different certificate")
    for key, path in paths.items():
        if path[0] != starts[key] or path[-1] != goals[key]:
            raise ValueError(f"{key} did not reach its exact swap goal")
    phases = []
    for first, last in checked["phases"]:
        phases.append({
            "steps": [first, last],
            "moving": [k for k, path in paths.items() if path[first-1] != path[last]],
            "end_xy_m": {k: path[last] for k, path in paths.items()},
        })
    return {
        "mode": "OFFLINE", "outcome": "PLAN_VALIDATED_NOT_EXECUTED", "algorithm": algorithm,
        **({"solver": "cbs"} if algorithm == "doors_cbs" else {}),
        "map": Path(map_file).name, "planning_map_sha256": checksum,
        "resolution_m": raw.resolution, "frame": "map",
        "starts_xy_m": starts, "start_yaw_rad": yaws, "goals_xy_m": goals,
        "planning_time_s": elapsed,
        "distance_m": {k: sum(math.dist(u, v) for u, v in pairwise(p)) for k, p in paths.items()},
        "paths_m": paths, "phases": phases, "validation": checked, "search": search,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", required=True, choices=("reservation", "parking", "doors", "cbs", "doors_cbs"))
    parser.add_argument("--map", type=Path, default=DEFAULT,
                        help="Surveyed ROS trinary map YAML, subdivided 3x for planning")
    for name in ("a", "b"):
        parser.add_argument("--" + name, type=float, nargs=3, metavar=("X", "Y", "YAW"),
                            help="Initial map pose in metres and radians (supply both robots)")
    parser.add_argument("--output", type=Path, help="New JSON file, defaults to task2/results/offline/")
    parser.add_argument("--series", help="Group offline attempts for make compare2 MODE=offline")
    args = parser.parse_args()
    if args.series is not None and (args.output or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.series)):
        parser.error("Use --series with a short identifier and no --output")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output or TASK2 / "results/offline" / f"{args.algorithm}_{stamp}.json"
    if args.series:
        output = TASK2 / "results/benchmark/_offline" / args.series / f"{stamp}_{args.algorithm}.json"
    try:
        if output.exists():
            raise ValueError(f"{output} already exists. Choose a new output file.")
        report = plan_demo(args.algorithm, args.map, args.a, args.b)
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except (ValueError, RuntimeError, OSError, KeyError, OverflowError, yaml.YAMLError) as error:
        parser.exit(2, f"Offline planning stopped. {error}\n")
    print(f"PASS  {args.algorithm}  |  {len(report['phases'])} phases  |  "
          f"{sum(report['distance_m'].values()):.3f} m total  |  "
          f"{report['validation']['swept_m']:.3f} m minimum planned separation")
    if report["algorithm"] == "doors_cbs":
        stats = report["search"]["cbs"]
        print(f"CBS  |  {stats['expanded']} tree nodes  |  {stats['low_calls']} time-expanded A* searches")
    elif args.algorithm == "parking":
        first, second = report["search"]["mapf"]["priority_order"]
        print(f"Three legs  |  {first} parks, {second} crosses, {first} finishes")
    elif args.algorithm == "reservation":
        info = report["search"]["mapf"]
        print(f"Priority  {info['priority_order'][0]}  |  {info['concurrent_steps']} concurrent steps")
    print(f"Offline plan only. No motion dispatched.\n{output}")


if __name__ == "__main__":
    main()
