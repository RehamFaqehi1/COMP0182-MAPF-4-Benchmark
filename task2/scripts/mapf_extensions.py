"""Two swap searches adapted from task2(1).zip (55b7b369), in metres.

The V2.1 planner supplies validated bay approaches and a shared visibility
roadmap. Each robot has its own directed entrance and exit so that the measured
start and the approved target can differ. All edges cost one controller step.
A repeated vertex represents a wait, including after reaching a goal.
"""
from collections import deque
from heapq import heappop, heappush
from itertools import combinations, groupby, pairwise
import math

from exercises.supplied.planner_api import SearchLimitReached
from scripts.native_schedule import segment_clearance
from scripts.passing import KEYS, PEER
from scripts.relay_plan import MIN_MOVE

METHODS = ("reservation", "parking")
START, GOAL = -1, -2


class Budget:
    def __init__(self, limit):
        self.limit = limit
        self.used = 0

    def expand(self):
        if self.used >= self.limit:
            raise SearchLimitReached("MAPF extension expansion limit reached. No plan issued.")
        self.used += 1


class Roadmap:
    """Shared central chords plus one robot's directed bay legs."""

    def __init__(self, points, links, source, target, start, goal, inner_out, inner_in):
        self.points = dict(enumerate(points))
        self.edges = {i: list(v) for i, v in links.items()}
        self.points.update({START: start, GOAL: goal})
        self.edges.update({START: [source], GOAL: []})
        if inner_out is not None:
            self.points[-3] = inner_out
            self.edges[START], self.edges[-3] = [-3], [source]
        if inner_in is not None:
            self.points[-4] = inner_in
            self.edges[-4] = [GOAL]
        self.edges[target].append(-4 if inner_in is not None else GOAL)
        self.reverse = {u: [] for u in self.points}
        for u, neighbours in self.edges.items():
            for v in neighbours:
                self.reverse[v].append(u)

    def tree(self, root, budget, *, reverse=False, fixed=None, gap=0., stop=None):
        """BFS from park_wait.Grid.tree, with an optional stationary peer."""
        edges = self.reverse if reverse else self.edges
        parent, depth = {root: None}, {root: 0}
        queue = deque([root])
        while queue:
            u = queue.popleft()
            if u == stop:
                break
            budget.expand()
            for v in edges[u]:
                if v in parent:
                    continue
                if fixed is not None and segment_clearance(
                    self.points[u], self.points[v], fixed, fixed
                ) < gap:
                    continue
                parent[v], depth[v] = u, depth[u] + 1
                queue.append(v)
        return parent, depth


def backtrack(parent, last):
    route = []
    while last is not None:
        route.append(last)
        last = parent[last]
    return route[::-1]


def reserved_search(graph, fixed, gap, budget):
    """Space-time A* from reservation.py, with persistent goal occupation."""
    _, h = graph.tree(GOAL, budget, reverse=True)
    if START not in h:
        return None
    last = len(fixed) - 1

    def safe(u, v, t, nt):
        return segment_clearance(graph.points[u], graph.points[v], fixed[t], fixed[nt]) >= gap

    # The second robot may finish early only if it can stay for all remaining steps.
    hold = [False] * (last + 1)
    hold[last] = safe(GOAL, GOAL, last, last)
    for t in range(last - 1, -1, -1):
        hold[t] = hold[t + 1] and safe(GOAL, GOAL, t, t + 1)
    initial = (START, 0)
    frontier = [(h[START], 0, initial)]
    best, parent = {initial: 0}, {initial: None}
    while frontier:
        _, neg_g, state = heappop(frontier)
        g = -neg_g
        if best[state] != g:
            continue
        u, t = state
        if u == GOAL and hold[t]:
            return [graph.points[v] for v, _ in backtrack(parent, state)]
        budget.expand()
        nt = min(t + 1, last)
        for v in (*graph.edges[u], u):
            nxt = v, nt
            if v not in h or g + 1 >= best.get(nxt, math.inf) or not safe(u, v, t, nt):
                continue
            best[nxt], parent[nxt] = g + 1, state
            heappush(frontier, (g + 1 + h[v], -(g + 1), nxt))
    return None


def reservation(graphs, first, gap, budget, delay=0):
    """Reserve a shortest route, then find a compatible timed route for its peer."""
    graph = graphs[first]
    _, d = graph.tree(GOAL, budget, reverse=True)
    if START not in d:
        return None
    fixed = [START]
    while fixed[-1] != GOAL:
        u = fixed[-1]
        fixed.append(min((v for v in graph.edges[u] if d.get(v) == d[u] - 1),
                         key=lambda v: math.dist(graph.points[v], graph.points[GOAL])))
    fixed = [graph.points[START]] * delay + [graph.points[v] for v in fixed]
    second = PEER[first]
    other = reserved_search(graphs[second], fixed, gap, budget)
    if not other:
        return None
    paths = {first: fixed, second: other}
    length = max(map(len, paths.values()))
    for p in paths.values():
        p.extend([p[-1]] * (length - len(p)))
    return paths


def parking(graphs, first, gap, budget):
    """Three legs from park_wait.Grid.solve. Only one robot moves at a time."""
    second = PEER[first]
    mover, peer = graphs[first], graphs[second]
    initial, di = mover.tree(START, budget, fixed=peer.points[START], gap=gap)
    final, df = mover.tree(GOAL, budget, reverse=True, fixed=peer.points[GOAL], gap=gap)
    # Only central vertices can be used as a temporary parking position.
    holds = sorted((v for v in initial.keys() & final.keys() if v >= 0),
                   key=lambda v: (di[v] + df[v], v))
    for hold in holds:
        middle, _ = peer.tree(START, budget, fixed=mover.points[hold], gap=gap, stop=GOAL)
        if GOAL not in middle:
            continue
        paths = {k: [graphs[k].points[START]] for k in KEYS}
        for k, leg in ((first, backtrack(initial, hold)),
                       (second, backtrack(middle, GOAL)),
                       (first, backtrack(final, hold)[::-1])):
            for v in leg[1:]:
                paths[k].append(graphs[k].points[v])
                paths[PEER[k]].append(paths[PEER[k]][-1])
        return paths
    return None


def describe(method, paths, first):
    """Check the property that distinguishes each search before review or use."""
    if method not in METHODS or first not in KEYS:
        raise ValueError("Unknown MAPF extension or priority")
    movers = [tuple(k for k in KEYS if paths[k][i] != paths[k][i + 1])
              for i in range(len(paths["A"]) - 1)]
    if not movers or not all(movers):
        raise ValueError("Empty MAPF step")
    info = dict(algorithm=method, priority_order=[first, PEER[first]],
                concurrent_steps=sum(len(m) == 2 for m in movers),
                wait_steps={k: sum(k not in m for m in movers) for k in KEYS})
    if method == "parking":
        if [m for m, _ in groupby(movers)] != [(first,), (PEER[first],), (first,)]:
            raise ValueError("Parking requires three sequential legs")
        info["holding_point_m"] = list(paths[first][movers.index((PEER[first],))])
    else:
        # Only initial waits and persistent final occupation are permitted.
        active = [i for i, group in enumerate(movers) if first in group]
        if not active or len(active) != active[-1] - active[0] + 1:
            raise ValueError("The reserved route moved after parking")
        info["initial_wait_steps"] = active[0]
    return info


def solve(method, points, starts, targets, ends, inside, straight, gap, limit):
    """Try the two priority orders without falling back to a different method."""
    if method not in METHODS:
        raise ValueError("Unknown MAPF extension")
    if any(math.dist(*p.values()) < gap for p in (starts, targets)):
        raise ValueError("Swap endpoints too close for the required separation")
    budget = Budget(limit)
    links = {i: [] for i in range(len(points))}
    # A reservation spans an entire edge. On an unobstructed crossing one
    # end-to-end chord can lock both exits for the same interval. Give the
    # follower intermediate decision points without changing separation.
    max_chord = 0.80 if method == "reservation" else math.inf
    for i, j in combinations(links, 2):
        if MIN_MOVE <= math.dist(points[i], points[j]) <= max_chord and straight(points[i], points[j]):
            links[i].append(j)
            links[j].append(i)
    graphs = {k: Roadmap(points, links, points.index(ends[k]), points.index(ends[PEER[k]]),
                         starts[k], targets[k], inside.get(k), inside.get(PEER[k])) for k in KEYS}
    options = []
    # When the two exits are close, reserving one to three initial waits
    # lets the follower clear the shared exit before the priority robot leaves.
    for delay in range(4 if method == "reservation" else 1):
        for first in KEYS:
            try:
                paths = (reservation(graphs, first, gap, budget, delay)
                         if method == "reservation" else parking(graphs, first, gap, budget))
            except SearchLimitReached:
                if not options:
                    raise
                break
            if paths:
                length = sum(math.dist(a, b) for path in paths.values() for a, b in pairwise(path))
                options.append((len(paths["A"]), length, first, paths))
        if options:
            break
    if not options:
        raise ValueError(f"No {method} swap found in either priority order on this roadmap")
    _, _, first, paths = min(options, key=lambda item: item[:3])
    return paths, describe(method, paths, first), budget.used
