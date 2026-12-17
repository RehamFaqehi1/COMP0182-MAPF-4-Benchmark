"""Offline package check for the 0.09 m Task 2 model. No ROS nodes or motion."""
import math
import yaml
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "task2"))

from scripts import door_lanes as doors
from scripts.schedule_io import footprint_dimensions, footprint_radius
from tests.test_doors import example


def check(ok, message):
    if not ok:
        raise SystemExit("FAIL: " + message)


def main():
    for lab in ("task1",):
        config = yaml.safe_load((root / lab / "config/nav_tuning.yaml").read_text(encoding="utf-8"))
        check((config.get("body_radius_m"), config.get("body_clearance_m")) == (0.09, 0.02),
              f"{lab}: expected 0.09 m half-width and 0.02 m padding")
    print("Task 1 configuration PASS")
    check(footprint_dimensions() == (.09, .02), "expected Task 2 half-width 0.09 m and padding 0.02 m")
    for name in ("physical_arena.yaml", "team/arena_real.yaml"):
        doors.map_data(root / "task2/maps" / name)
    with TemporaryDirectory() as folder:
        raw, _ = doors.map_data(example(Path(folder)))
        radius = footprint_radius()
        walls = doors.Walls(raw, radius)
        check(math.isclose(walls.half, .11) and math.isclose(walls.lane.half, .10), "footprint mismatch")
        check(math.isclose(doors.REQUIRED, .005), "unexpected planning reserve")
        grid = doors.cleared(raw)
        start = {"A": raw.cell_to_map((24, 11)), "B": raw.cell_to_map((81, 96))}
        goal = {"A": start["B"], "B": start["A"]}
        yaw = {"A": math.pi / 2, "B": -math.pi / 2}
        for method in ("doors", "doors_cbs", "reservation", "parking"):
            paths, certificate, stats = doors.plan(
                grid, raw, start, goal, yaw, radius, 50000, algorithm=method)
            check(all(paths[k][0] == start[k] and paths[k][-1] == goal[k] for k in start), "swap endpoints")
            barrier = method in ("reservation", "parking")
            check(doors.validate(grid, raw, paths, yaw, radius, barrier=barrier) == certificate, "route verification")
            if method == "doors_cbs":
                check(stats["cbs"]["low_calls"] >= 2, "CBS statistics missing")
            print(f"PASS  {method} synthetic swap and route validation")
    print("Offline checks only. No hardware or simulator was used.")


if __name__ == "__main__":
    main()
