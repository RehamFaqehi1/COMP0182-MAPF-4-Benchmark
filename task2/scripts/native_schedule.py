"""Export and validate plans for execution on the shared physical map."""

import json
import math
import tempfile
from pathlib import Path

from exercises.cbs import cbs_plan
from exercises.space_time_astar import space_time_a_star
from exercises.supplied.constraints import Conflict
from exercises.supplied.grid import checked_grid
from exercises.supplied.paths import position_at, validate_path


def arrival_tolerance_m(cell_size_m):
    """Resolve neighbouring native cells while allowing for tracking error."""
    return min(0.03, 0.45 * cell_size_m)


def segment_clearance(a0, a1, b0, b1):
    """Minimum distance between segments when their timing can differ."""
    def side(start, end, point):
        return (end[0] - start[0]) * (point[1] - start[1]) - (
            end[1] - start[1]
        ) * (point[0] - start[0])

    if (
        all(
            max(min(a0[i], a1[i]), min(b0[i], b1[i]))
            <= min(max(a0[i], a1[i]), max(b0[i], b1[i]))
            for i in range(2)
        )
        and side(a0, a1, b0) * side(a0, a1, b1) <= 0
        and side(b0, b1, a0) * side(b0, b1, a1) <= 0
    ):
        return 0.0

    def point_to_segment(point, start, end):
        dx, dy = end[0] - start[0], end[1] - start[1]
        length_squared = dx * dx + dy * dy
        if not length_squared:
            return math.dist(point, start)
        fraction = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_squared
        fraction = min(1.0, max(0.0, fraction))
        return math.dist(point, (start[0] + fraction * dx, start[1] + fraction * dy))

    return min(
        point_to_segment(a0, b0, b1), point_to_segment(a1, b0, b1),
        point_to_segment(b0, a0, a1), point_to_segment(b1, a0, a1),
    )


def first_close_step(paths, minimum_m):
    first, second = sorted(paths)
    a, b = paths[first], paths[second]
    for step in range(max(len(a), len(b))):
        previous = max(step - 1, 0)
        distance = segment_clearance(
            position_at(a, previous), position_at(a, step),
            position_at(b, previous), position_at(b, step),
        )
        if distance < minimum_m - 1e-10:
            return step
    return None



def plan_for_execution(
    *, nav2_cost_map, starts, goals, start_xy, goal_xy, radius, max_expansions, method="cbs",
):
    """Plan in the prepared grid and retain its exact map-frame waypoints."""
    grid = checked_grid(nav2_cost_map)
    if len(starts) != 2:
        raise ValueError("A physical swap needs exactly two robots")
    names = sorted(starts)
    minimum_m = 2 * radius + 2 * arrival_tolerance_m(grid.resolution)
    anchors = {}
    for name in names:
        if starts[name] == goals[name]:
            raise ValueError(f"{name}: the swap goal must be in a different cell from the start")
        anchors[name] = {starts[name]: start_xy[name], goals[name]: goal_xy[name]}

    def map_paths(paths):
        return {
            name: [
                anchors[name][cell] if cell in anchors[name] else grid.cell_to_map(cell)
                for cell in path
            ]
            for name, path in paths.items()
        }

    def execution_conflict(paths, *, step_m, min_separation_m):
        step = first_close_step(map_paths(paths), min_separation_m)
        if step is None:
            return None
        first, second = names
        a, b = paths[first], paths[second]
        a1, b1 = position_at(a, step), position_at(b, step)
        agents = (first, second)
        if a1 == b1:
            return Conflict("vertex", agents, step, (a1,))
        previous = max(step - 1, 0)
        moves = (position_at(a, previous), a1, position_at(b, previous), b1)
        return Conflict("clearance", agents, step, moves)

    if method=="joint":
        from scripts.joint_search import select_schedule
        paths = select_schedule(grid,starts,goals,anchors,minimum_m,max_expansions)
    elif method=="cbs":
        paths = cbs_plan(
            nav2_cost_map=nav2_cost_map,
            starts=starts,
            goals=goals,
            low_level=space_time_a_star,
            max_expansions=max_expansions,
            min_separation_m=minimum_m,
            conflict_detector=execution_conflict,
        )
    else:
        raise ValueError("Expected cbs or joint")
    if paths is None:
        return None
    for name, path in paths.items():
        validate_path(grid, starts[name], goals[name], path, allow_wait=True)
    world = map_paths(paths)
    if first_close_step(world, minimum_m) is not None:
        raise ValueError("Unsafe metric schedule. No plan issued")
    origin = grid.origin.position
    return {
        "schema": 1,
        "frame_id": grid.frame_id,
        "cell_size_m": grid.resolution,
        "origin_m": [origin.x, origin.y],
        "radius_m": radius,
        "minimum_planned_separation_m": minimum_m,
        "cells": paths,
        "paths_m": world,
        "planner": method,
    }


def write_native_schedule(filename, schedule):
    destination = Path(filename)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False,
        ) as temp:
            temporary = Path(temp.name)
            json.dump(schedule, temp, indent=2, allow_nan=False)
            temp.write("\n")
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_native_schedule(filename, robot_names, active_radius):
    """Load metric points and recheck the timing-independent clearance."""
    return validate_native(json.loads(Path(filename).read_text(encoding="utf-8")),
                           robot_names, active_radius)


def validate_native(plan, robot_names, active_radius):
    """Check one decoded plan so callers cannot mix two revisions of a file."""
    if not isinstance(plan, dict) or plan.get("schema") != 1 or plan.get("frame_id") != "map":
        raise ValueError("Expected a native schedule in the shared map frame")
    resolution, radius = plan.get("cell_size_m"), plan.get("radius_m")
    if not all(type(value) in (float, int) and math.isfinite(value) and value > 0
               for value in (resolution, radius)):
        raise ValueError("Expected a finite positive grid resolution and footprint radius")
    if not math.isclose(active_radius, radius, abs_tol=1e-9):
        raise ValueError("The footprint configuration changed. Generate a new plan.")
    paths = plan.get("paths_m")
    if not isinstance(paths, dict) or set(paths) != set(robot_names):
        raise ValueError("Plan robot names must match the allocated physical robots")
    for name, path in paths.items():
        if (
            not isinstance(path, list) or not path
            or any(
                not isinstance(point, list) or len(point) != 2
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in point)
                for point in path
            )
        ):
            raise ValueError(f"{name}: expected a non-empty list of finite map coordinates")
    world = {name: [tuple(point) for point in path] for name, path in paths.items()}
    minimum_m = 2 * radius + 2 * arrival_tolerance_m(resolution)
    conflict = first_close_step(world, minimum_m)
    if conflict is not None:
        raise ValueError(f"Schedule has insufficient clearance at step {conflict}")
    return world, resolution


def physical_phases(paths, minimum_m):
    """Group commands without losing a 2 cm reserve already present in all steps.

    The same rule is used in planning, the human review and execution. A
    straight run gives the robots freedom to progress at different rates.
    """
    reserve=minimum_m+.02
    threshold=reserve if first_close_step(paths,reserve) is None else minimum_m
    phases=tuple(straight_phases(paths,threshold))
    a,b=(paths[k] for k in sorted(paths))
    closest=min((segment_clearance(position_at(a,i-1),position_at(a,j),
                                   position_at(b,i-1),position_at(b,j))
                 for i,j in phases),default=math.dist(a[0],b[0]))
    if closest<minimum_m-1e-10:
        raise ValueError("Physical phase separation is below the planned minimum")
    return phases,closest


def straight_phases(paths, minimum_m):
    """Merge straight steps with the same hold pattern when their sweeps are clear."""
    a, b = (paths[name] for name in sorted(paths))
    last_step = max(len(a), len(b)) - 1

    def same_motion(start, end, next_point):
        if start == end:
            return end == next_point
        dx, dy = end[0] - start[0], end[1] - start[1]
        nx, ny = next_point[0] - end[0], next_point[1] - end[1]
        return math.isclose(dx * ny, dy * nx, abs_tol=1e-10) and dx * nx + dy * ny > 0

    first = 1
    while first <= last_step:
        last = first
        a0, b0 = position_at(a, first - 1), position_at(b, first - 1)
        while last < last_step:
            a1, b1 = position_at(a, last), position_at(b, last)
            next_a, next_b = position_at(a, last + 1), position_at(b, last + 1)
            if (
                not same_motion(a0, a1, next_a) or not same_motion(b0, b1, next_b)
                or segment_clearance(a0, next_a, b0, next_b) < minimum_m - 1e-10
            ):
                break
            last += 1
        yield first, last
        first = last + 1
