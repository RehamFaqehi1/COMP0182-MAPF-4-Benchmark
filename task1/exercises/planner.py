"""Your A* planner for the Nav2 global costmap."""

from __future__ import annotations

from heapq import heappop, heappush
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nav2_msgs.msg import Costmap


def a_star_impl(
    *,
    nav2_cost_map: Costmap,
    start_point: tuple[int, int],
    goal_point: tuple[int, int],
) -> list[tuple[int, int]]:
    """Find a route across Nav2's current global costmap.

    Inputs:
        ``nav2_cost_map`` is the live costmap, not the saved house PGM.
        ``start_point`` and ``goal_point`` are (column, row) cell indices.
        The adapter validates the map and endpoints before calling A*.
        Assume a well-formed map and in-bounds, traversable endpoints.

    Grid layout:
        ``metadata.size_x`` and ``metadata.size_y`` give its width and height.
        ``data[row * metadata.size_x + column]`` gives one cell's cost.
        Keep both indices within the grid.

    Costs:
        0 is free; 1–252 increase nearer obstacles. Nav2 uses 253 for the
        inflated obstacle boundary, 254 for an obstacle and 255 for unknown
        space. Do not enter cells with costs 253–255.
        Minimise steps first, then the sum of entered-cell costs
        (excluding the start cell) among equally short routes.

    Return:
        Four-connected (column, row) cells, including start and goal.
        Diagonal movement is outside the core assessed implementation.
        Return [] if no route exists; [start_point] if start equals goal.
    """
    width = nav2_cost_map.metadata.size_x
    height = nav2_cost_map.metadata.size_y
    costs = nav2_cost_map.data
    goal_column, goal_row = goal_point

    def remaining_steps(cell: tuple[int, int]) -> int:
        column, row = cell
        return abs(column - goal_column) + abs(row - goal_row)

    # Heap entries order estimated total steps first, then accumulated cell cost.
    frontier = [(remaining_steps(start_point), 0, 0, start_point)]
    best_scores = {start_point: (0, 0)}
    predecessor: dict[tuple[int, int], tuple[int, int]] = {}

    while frontier:
        _, cost_so_far, steps, cell = heappop(frontier)
        if (steps, cost_so_far) != best_scores[cell]:
            continue

        if cell == goal_point:
            path = [cell]
            while path[-1] != start_point:
                path.append(predecessor[path[-1]])
            path.reverse()
            return path

        column, row = cell
        neighbours = (
            (column - 1, row),
            (column + 1, row),
            (column, row - 1),
            (column, row + 1),
        )
        next_steps = steps + 1
        for neighbour in neighbours:
            next_column, next_row = neighbour
            if not (0 <= next_column < width and 0 <= next_row < height):
                continue

            cell_cost = costs[next_row * width + next_column]
            if cell_cost >= 253:
                continue

            next_cost = cost_so_far + cell_cost
            next_score = (next_steps, next_cost)
            previous_score = best_scores.get(neighbour)
            if previous_score is not None and next_score >= previous_score:
                continue

            best_scores[neighbour] = next_score
            predecessor[neighbour] = cell
            estimated_steps = next_steps + remaining_steps(neighbour)
            heappush(frontier, (estimated_steps, next_cost, next_steps, neighbour))

    return []
