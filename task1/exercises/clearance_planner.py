"""Optional Lab 7 route selection. Keep the assessed four-neighbour A* intact."""

from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

_shortest = run_path(str(Path(__file__).with_name("planner.py")))["a_star_impl"]
# These are values in Nav2's global inflation layer, not distances in metres.
# Cells at and above 253 are already excluded by the course implementation.
LIMITS = (130, 165, 200)
MASK = {v: bytes(i if i <= v else 254 for i in range(256)) for v in LIMITS}


def select_route(*, nav2_cost_map, start_point, goal_point):
    """Find a less exposed route within a small detour budget, if one exists.

    The endpoint checks, time-varying collision monitor and controller still
    use the original map. A high-cost but legal endpoint may rule out all
    alternatives. In that case return the course route and report its cost.
    """
    def solve(grid):
        return _shortest(nav2_cost_map=grid, start_point=start_point, goal_point=goal_point)

    shortest = solve(nav2_cost_map)
    if not shortest:
        return [], None, None
    w = nav2_cost_map.metadata.size_x
    costs = bytes(nav2_cost_map.data)

    def peak(path):
        return max(costs[j*w+i] for i, j in path)

    original_peak = peak(shortest)
    endpoints = peak([start_point, goal_point])
    steps = len(shortest) - 1
    budget = steps + steps // 5
    for limit in LIMITS:
        if not endpoints <= limit < original_peak:
            continue
        # Work on a temporary copy. Never clear a blocked or unknown cell.
        mask = SimpleNamespace(metadata=nav2_cost_map.metadata, data=costs.translate(MASK[limit]))
        candidate = solve(mask)
        if candidate and len(candidate) - 1 <= budget:
            return candidate, original_peak, peak(candidate)
    return shortest, original_peak, original_peak


def a_star_impl(*, nav2_cost_map, start_point, goal_point):
    path, before, after = select_route(nav2_cost_map=nav2_cost_map,
                                       start_point=start_point, goal_point=goal_point)
    print(f"Lab 7 clearance A*: peak {before} -> {after}, {max(0,len(path)-1)} grid steps", flush=True)
    return path
