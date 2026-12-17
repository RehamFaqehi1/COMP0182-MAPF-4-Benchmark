"""Adapt your Lab 6 A* planner to include time and waiting."""

from __future__ import annotations

from heapq import heappop, heappush
from typing import TYPE_CHECKING

from exercises.supplied.constraints import (
    EdgeConstraint,
    VertexConstraint,
    checked_timed_constraints,
)
from exercises.supplied.grid import Cell, checked_grid, require_cell

if TYPE_CHECKING:
    from nav2_msgs.msg import Costmap


def space_time_a_star(
    *,
    nav2_cost_map: Costmap,
    start_point: Cell,
    goal_point: Cell,
    vertex_constraints: tuple[VertexConstraint, ...] = (),
    edge_constraints: tuple[EdgeConstraint, ...] = (),
) -> list[Cell]:
    """Adapt your Lab 6 A* to plan a route for one robot that can move or wait.

    Imagine a corridor A -- B -- C. Your robot starts at A at step 0.
    Another robot will occupy B at step 1, so [A, B, C] would cause a
    collision. A valid route is [A, A, B, C]. Your robot waits at A for
    one step, enters B at step 2 and reaches C at step 3.

    In Lab 6 you kept the best cost for each cell. That would discard the
    wait at A. Here, (A, 0) and (A, 1) are different search states because
    moving to B is legal on the second visit.

    CBS gives you the constraints for this robot. A vertex constraint
    forbids occupying a cell at a given step, as with B at step 1 above.
    An edge constraint forbids a particular move at its arrival step.
    For example, blocking B to A at step 2 still allows A to B at step 2.
    Blocking A to A at a step forbids waiting there on that step.

    Find the route with the fewest steps. Moving one cell, even diagonally,
    takes one step. Waiting also takes one step. Between equally short
    routes, choose the one with the lowest total cell cost. Start the sum
    at zero. After each move or wait, add the cost of the cell the robot
    now occupies. Return [] if there is no valid route.
    """
    grid = checked_grid(nav2_cost_map)
    require_cell(start_point)
    require_cell(goal_point)
    vertices, edges = checked_timed_constraints(
        grid, vertex_constraints, edge_constraints
    )
    if not grid.passable(start_point) or not grid.passable(goal_point):
        return []
    if VertexConstraint(start_point, 0) in vertices:
        return []

    last_constraint_step = max(
        max((rule.step for rule in vertices), default=0),
        max((rule.step for rule in edges), default=0),
    )
    search_limit = last_constraint_step + grid.free_count - 1

    # The robot remains at the goal after its final arrival.
    earliest_goal_step = max(
        max((rule.step + 1 for rule in vertices if rule.cell == goal_point), default=0),
        max(
            (rule.step for rule in edges if rule.source == rule.target == goal_point),
            default=0,
        ),
    )
    start_estimate = max(grid.step_distance(start_point, goal_point), earliest_goal_step)
    if start_estimate > search_limit:
        return []

    start_state = (start_point, 0)
    # Order by estimated arrival step, then by the cell costs paid so far.
    frontier = [(start_estimate, 0, 0, start_point)]
    best_scores = {start_state: (0, 0)}
    predecessor: dict[tuple[Cell, int], tuple[Cell, int]] = {}

    while frontier:
        _, cost_so_far, step, cell = heappop(frontier)
        # After the last constraint, arriving earlier at a cell always wins.
        score_key = (cell, min(step, last_constraint_step))
        if best_scores[score_key] != (step, cost_so_far):
            continue

        state = (cell, step)
        if cell == goal_point and step >= earliest_goal_step:
            path = [cell]
            while state != start_state:
                state = predecessor[state]
                path.append(state[0])
            path.reverse()
            return path

        next_step = step + 1
        next_step_key = min(next_step, last_constraint_step)
        for next_cell in (*grid.neighbours(cell), cell):
            if (
                VertexConstraint(next_cell, next_step) in vertices
                or EdgeConstraint(cell, next_cell, next_step) in edges
            ):
                continue

            estimated_steps = max(
                next_step + grid.step_distance(next_cell, goal_point), earliest_goal_step
            )
            if estimated_steps > search_limit:
                continue

            next_cost = cost_so_far + grid.cost(next_cell)
            next_score = (next_step, next_cost)
            next_key = (next_cell, next_step_key)
            previous_score = best_scores.get(next_key)
            if previous_score is not None and next_score >= previous_score:
                continue

            best_scores[next_key] = next_score
            predecessor[(next_cell, next_step)] = state
            heappush(frontier, (estimated_steps, next_cost, next_step, next_cell))

    return []
