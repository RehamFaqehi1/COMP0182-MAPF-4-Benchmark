"""Coordinate the robots by searching a tree of candidate schedules."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count
from typing import TYPE_CHECKING

from exercises.conflicts import AgentRule, conflict_to_constraint, detect_conflict
from exercises.supplied.constraints import Conflict, VertexConstraint
from exercises.supplied.grid import Cell, Grid, checked_grid
from exercises.supplied.paths import Path, check_separation, sum_of_costs
from exercises.supplied.planner_api import SearchLimitReached, plan_agent, validate_problem

if TYPE_CHECKING:
    from nav2_msgs.msg import Costmap


@dataclass
class CBSNode:
    """One route per robot and all the (robot, constraint) pairs on this branch."""

    paths: dict[str, Path]
    constraints: frozenset[AgentRule]

    @property
    def cost(self) -> int:
        """Total moves and waits until each robot reaches its final goal."""
        return sum_of_costs(self.paths)


@dataclass
class CBS:
    """Search for the cheapest set of routes that can run together."""

    nav2_cost_map: Costmap
    starts: dict[str, Cell]
    goals: dict[str, Cell]
    low_level: Callable[..., Path]
    max_expansions: int = 10000
    min_separation_m: float = 0.0
    grid: Grid = field(init=False)
    conflict_detector: Callable[..., Conflict | None] = detect_conflict

    def __post_init__(self):
        self.grid = checked_grid(self.nav2_cost_map)
        validate_problem(self.grid, self.starts, self.goals, self.max_expansions)
        check_separation(self.grid.resolution, self.min_separation_m)

    def root_node(self) -> CBSNode | None:
        """Plan once for each robot with no constraints.

        Use the supplied planner_api.plan_agent to call your timed A* and
        check its path. If any robot cannot reach its goal, return None.
        """
        paths = {}
        for name in sorted(self.starts):
            path = plan_agent(
                self.low_level, self.nav2_cost_map, self.grid,
                self.starts[name], self.goals[name],
            )
            if not path:
                return None
            paths[name] = path
        return CBSNode(paths, frozenset())

    def replan_child(self, parent: CBSNode, alternative: AgentRule) -> CBSNode | None:
        """Add one rule to this branch and replan the robot it names.

        Suppose A and B both enter the centre cell at step 1. In the child
        that forbids A from doing this, give timed A* all of A's rules,
        including the new one. Keep B's route. Leave the parent intact so
        the other child can try constraining B. Return None if A has no route.
        """
        name, _ = alternative
        constraints = parent.constraints | {alternative}
        rules = [rule for agent, rule in constraints if agent == name]
        vertices = [rule for rule in rules if isinstance(rule, VertexConstraint)]
        edges = [rule for rule in rules if not isinstance(rule, VertexConstraint)]
        path = plan_agent(
            self.low_level, self.nav2_cost_map, self.grid,
            self.starts[name], self.goals[name], vertices=vertices, edges=edges,
        )
        if not path:
            return None
        return CBSNode(parent.paths | {name: path}, constraints)

    def plan(self) -> dict[str, Path] | None:
        """Explore the cheapest candidate first, starting with the root.

        Call detect_conflict with the cell size and requested separation.
        If the paths are clear, return them. Otherwise, try one child for
        each alternative from conflict_to_constraint. Queue feasible children
        by their new costs and skip constraint sets you have already tried.

        Return None if the root is infeasible or the queue empties. Count
        each popped node against max_expansions. Raise SearchLimitReached
        if you reach the budget with nodes still in the queue.
        """
        root = self.root_node()
        if root is None:
            return None

        order = count()
        frontier = [(root.cost, next(order), root)]
        seen = {root.constraints}
        for _ in range(self.max_expansions):
            if not frontier:
                return None
            _, _, node = heappop(frontier)
            conflict = self.conflict_detector(
                node.paths,
                step_m=self.grid.resolution,
                min_separation_m=self.min_separation_m,
            )
            if conflict is None:
                return node.paths

            for alternative in conflict_to_constraint(conflict):
                constraints = node.constraints | {alternative}
                if constraints in seen:
                    continue
                seen.add(constraints)
                child = self.replan_child(node, alternative)
                if child is not None:
                    heappush(frontier, (child.cost, next(order), child))

        if frontier:
            raise SearchLimitReached(f"CBS reached the {self.max_expansions} expansion limit")
        return None


def cbs_plan(
    *, nav2_cost_map: Costmap, starts: dict[str, Cell], goals: dict[str, Cell],
    low_level: Callable[..., Path], max_expansions: int = 10000, min_separation_m: float = 0.0,
    conflict_detector: Callable[..., Conflict | None] = detect_conflict,
) -> dict[str, Path] | None:
    """Plan with your space_time_a_star as low_level. Set a positive
    min_separation_m to include the optional footprint clearance check.
    """
    return CBS(
        nav2_cost_map, starts, goals, low_level, max_expansions, min_separation_m,
        conflict_detector=conflict_detector,
    ).plan()
