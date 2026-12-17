"""Find a collision in a candidate schedule and give CBS two ways to avoid it."""

from __future__ import annotations

from itertools import combinations

from exercises.supplied.constraints import (
    Conflict, EdgeConstraint, VertexConstraint, validate_conflict,
)
from exercises.supplied.grid import Cell
from exercises.supplied.paths import (
    Path,
    check_separation,
    footprints_overlap,
    minimum_distance,
    position_at,
)

AgentRule = tuple[str, VertexConstraint | EdgeConstraint]


def vertex_conflict(a: Cell, b: Cell) -> bool:
    """Are the robots in the same cell at this step?"""
    return a == b


def edge_conflict(a0: Cell, a1: Cell, b0: Cell, b1: Cell) -> bool:
    """Do the robots swap two different cells in one step?"""
    return a0 != a1 and a0 == b1 and a1 == b0


def cross_conflict(a0: Cell, a1: Cell, b0: Cell, b1: Cell) -> bool:
    """Do two moves with four distinct endpoints meet between steps?

    Imagine two robots taking opposite diagonals across one square. Their
    cells differ at both ends, but both reach the centre halfway through.
    Use minimum_distance from exercises.supplied.paths to measure how close
    the two centres come, in cells.
    """
    return len({a0, a1, b0, b1}) == 4 and minimum_distance(a0, a1, b0, b1) == 0.0


def clearance_conflict(
    a0: Cell, a1: Cell, b0: Cell, b1: Cell, *, step_m: float, min_separation_m: float,
) -> bool:
    """Do the robots come closer than the required distance?

    One robot can turn out of a cell as another approaches it. Their centres
    may miss each other while their bodies overlap. Convert minimum_distance
    to metres using step_m. A parked robot's move starts and ends in one cell.
    Touching the specified boundary is allowed.
    """
    distance_m = minimum_distance(a0, a1, b0, b1) * step_m
    return footprints_overlap(distance_m, min_separation_m)


def detect_conflict(
    paths: dict[str, Path], *, step_m: float, min_separation_m: float = 0.0,
) -> Conflict | None:
    """Find one conflict in the schedule, or return None if the paths are clear.

    Start at step zero. Compare each pair in name order through the longest
    path. Use position_at from exercises.supplied.paths to include robots
    parked at their goals. Check all shared cells first, then the moves for a
    swap or crossing. Only check clearance when min_separation_m is positive.
    One conflict is enough for CBS to branch.
    """
    check_separation(step_m, min_separation_m)
    pairs = tuple(combinations(sorted(paths), 2))
    step_count = max((len(path) for path in paths.values()), default=0)
    previous_positions = None

    for step in range(step_count):
        positions = {name: position_at(path, step) for name, path in paths.items()}
        for agents in pairs:
            first, second = agents
            if vertex_conflict(positions[first], positions[second]):
                return Conflict("vertex", agents, step, (positions[first],))

        # At step zero, check clearance between the stationary starting poses.
        if previous_positions is None:
            previous_positions = positions
        for agents in pairs:
            first, second = agents
            moves = (
                previous_positions[first], positions[first],
                previous_positions[second], positions[second],
            )
            if edge_conflict(*moves):
                return Conflict("edge", agents, step, moves[:2])
            if cross_conflict(*moves):
                return Conflict("cross", agents, step, moves)
            if min_separation_m > 0 and clearance_conflict(
                *moves, step_m=step_m, min_separation_m=min_separation_m
            ):
                return Conflict("clearance", agents, step, moves)
        previous_positions = positions

    return None


def conflict_to_constraint(conflict: Conflict) -> tuple[AgentRule, AgentRule]:
    """Return two alternatives. Each child applies just one of them.

    If A and B both reach the centre cell at step 1, forbid A from that
    cell in one child and B in the other. For a swap, crossing or close
    pass during a move, forbid each robot's own directed move in its child.
    At step zero, forbid each robot's starting cell instead.
    """
    validate_conflict(conflict)
    first, second = conflict.agents
    step = conflict.step
    if conflict.kind == "vertex":
        rule = VertexConstraint(conflict.cells[0], step)
        return (first, rule), (second, rule)

    if conflict.kind == "edge":
        a0, a1 = conflict.cells
        b0, b1 = a1, a0
    else:
        a0, a1, b0, b1 = conflict.cells

    if step == 0:
        return (
            (first, VertexConstraint(a0, step)),
            (second, VertexConstraint(b0, step)),
        )

    return (
        (first, EdgeConstraint(a0, a1, step)),
        (second, EdgeConstraint(b0, b1, step)),
    )
