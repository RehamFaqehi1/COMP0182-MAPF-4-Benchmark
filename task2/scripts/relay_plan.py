"""Find a compact, swept-safe sequence of moves on a prepared map.

The search can park one robot at a time at visible turn or passing points.
It then overlaps independent moves, preserving the order of every pair of
intersecting sweeps. This is a finite roadmap, not a completeness claim.
"""

from dataclasses import replace
from heapq import heappop, heappush
from itertools import combinations, pairwise
import math

import cv2
import numpy as np

from exercises.supplied.planner_api import SearchLimitReached
from scripts.native_schedule import segment_clearance
from scripts.passing import KEYS, PEER, clear_line
from scripts.relay import compile_relay, planned_gap

MIN_MOVE = 0.10
ARRIVAL = 0.025


def prepare(grid):
    # Use only the interior of the already cleared survey. Additional
    # margin at stationary pivots matters when AMCL updates during turning.
    h, w, r = grid.height, grid.width, grid.resolution
    mask = (np.array(grid.costs).reshape(h, w) < 253).astype("uint8")
    d = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1] * r
    valid = d > min(0.045, 0.0325 + r / math.sqrt(2))
    return replace(grid, costs=tuple(np.where(valid, 0, 253).ravel().tolist())), valid


def candidates(grid, valid, terminals):
    # Boundary corners and a coarse lattice, plus the *exact* ends.
    cells = tuple(map(grid.map_to_cell, terminals))
    if not all(grid.passable(c) for c in cells):
        raise ValueError("Relay needs an open turn at both measured starts and both approved goals")
    _, labels = cv2.connectedComponents(valid.astype("uint8"), connectivity=4)
    component = labels[cells[0][1], cells[0][0]]
    if any(labels[y, x] != component for x, y in cells):
        raise ValueError("Relay has no connected interior between these measurements")
    region = (labels == component).astype("uint8")
    contours, _ = cv2.findContours(region, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    step = max(1, round(0.15 / grid.resolution), math.ceil(math.sqrt(region.sum() / 90)))
    pivots = set((int(x) * step, int(y) * step) for y, x in np.argwhere(region[::step, ::step]))
    for c in contours:
        for x, y in cv2.approxPolyDP(c, max(0.8, 0.024 / grid.resolution), True).reshape(-1, 2):
            pivots.add((int(x), int(y)))
    points = list(dict.fromkeys(terminals))
    if len(pivots) > 220:
        raise ValueError("Relay roadmap too large for a two-robot arena. Check the map extent.")
    for c in sorted(pivots):
        p = grid.cell_to_map(c)
        if all(math.dist(p, t) >= MIN_MOVE for t in terminals):
            points.append(p)
    return points


def search(grid, points, start, goal, gap, budget):
    """A* on ordered pairs. Only move along clear segments past a stopped peer."""
    if math.dist(*(points[x] for x in start)) < gap or math.dist(*(points[x] for x in goal)) < gap:
        raise ValueError("Relay end poses leave insufficient separation")
    graph = [[] for p in points]
    xy = np.array(points, dtype=float)
    for u, v in combinations(range(len(points)), 2):
        a, b = points[u], points[v]
        length = math.dist(a, b)
        if length < MIN_MOVE or not clear_line(grid, a, b):
            continue
        # Project every possible peer hold onto this segment once.
        direction = (xy[v] - xy[u]) / length
        offsets = xy - xy[u]
        projection = np.clip(offsets @ direction, 0.0, length)
        allowed = (np.linalg.norm(offsets - projection[:, None] * direction, axis=1) >= gap).tolist()
        graph[u].append((v, length, allowed))
        graph[v].append((u, length, allowed))
    costs = {start: 0.0}
    back = {}
    queue = [(0.0, 0.0, start)]
    expanded = 0
    while queue:
        _, cost, pair = heappop(queue)
        if costs[pair] != cost:
            continue
        if pair == goal:
            moves = []
            while pair != start:
                previous, turn = back[pair]
                moves.append((KEYS[turn], points[previous[turn]], points[pair[turn]]))
                pair = previous
            return list(reversed(moves)), expanded
        if expanded >= budget:
            raise SearchLimitReached("Relay search reached its limit. No route certified.")
        expanded += 1
        for i in range(2):
            peer = pair[1 - i]
            for end, dist, allowed in graph[pair[i]]:
                if not allowed[peer]:
                    continue
                target = (peer, end) if i else (end, peer)
                new_cost = cost + dist + 0.28  # metres equivalent for each stop and pivot
                if new_cost >= costs.get(target, math.inf):
                    continue
                costs[target] = new_cost
                back[target] = pair, i
                remaining = sum(math.dist(points[x], points[y]) for x, y in zip(target, goal))
                heappush(queue, (new_cost + remaining, new_cost, target))
    raise ValueError("No relay route certified on this roadmap. Compare joint and inspect the bays.")


def parallel_moves(points, start, target, gap, budget, straight, *, weights=(1.,1.), stop=.32):
    """Search a joint edge for each arm, including intentional wait actions.

    For every pair of sweeps compare all four endpoint-to-segment distances
    and test for an interior intersection. Edges sharing only part of the
    same straight line are covered by the endpoint tests.
    """
    n = len(points)
    x = np.asarray(points)
    difference = x[None, :, :] - x[:, None, :]
    length = np.linalg.norm(difference, axis=-1)
    visible = np.eye(n, dtype=bool)
    for i, j in combinations(range(n), 2):
        if length[i, j] >= MIN_MOVE:
            visible[i, j] = visible[j, i] = straight(points[i], points[j])
    room = np.zeros((n, n, n), dtype=bool)
    side = np.zeros((n, n, n), dtype=np.int8)
    for u in range(n):
        d = difference[u]
        unit = d / np.maximum(length[u], 1.0e-8)[:, None]
        projections = np.clip(unit @ d.T, 0.0, length[u, :, None])
        err = d[None, :, :] - unit[:, None, :] * projections[:, :, None]
        room[u] = np.linalg.norm(err, axis=-1) >= gap
        side[u] = np.sign(d[:, 0, None] * d[None, :, 1] - d[:, 1, None] * d[None, :, 0])
    # A segment costs distance plus a stop penalty. Minimise the longer
    # cost per round plus a smaller sum term to avoid gratuitous moves.
    # Independent shortest path costs give an admissible lower bound.
    weight = length + stop * (length > 0)
    to_go = np.where(visible, weight, np.inf)
    for i in range(n):
        np.minimum(to_go, to_go[:, i, None] + to_go[None, i, :], out=to_go)
    # A second search can value a shorter remaining route for the slower
    # car. Scale both the edge and its independent lower bound, never gap.
    tail_a = to_go[:, target[0], None]*weights[0]
    tail_b = to_go[None, :, target[1]]*weights[1]
    h = np.maximum(tail_a,tail_b) + 0.10*(tail_a+tail_b)
    step_a,step_b = weight*weights[0],weight*weights[1]
    if not math.isfinite(h[start]) or min(length[start], length[target]) < gap:
        return None
    costs = np.full((n, n), np.inf)
    costs[start] = 0.0
    queue = [(h[start], 0.0, start)]
    prev = {}
    expanded = 0
    while queue:
        _, value, pair = heappop(queue)
        if value > costs[pair]:
            continue
        if pair == target:
            pairs = [pair]
            while pair != start:
                pair = prev[pair]
                pairs.append(pair)
            routes = {k: [points[v[i]] for v in reversed(pairs)] for i, k in enumerate(KEYS)}
            return routes, expanded
        if expanded >= budget:
            raise SearchLimitReached("Joint relay expansion limit. No route certified.")
        expanded += 1
        a, b = pair
        good = (
            (visible[a] & room[a, :, b])[:, None]
            & (visible[b] & room[b, :, a])[None, :]
            & room[a]
            & room[b].T
        )
        cross = (side[a, :, b][:, None] * side[a] < 0) & (side[b, :, a][:, None] * side[b] < 0).T
        longest = np.maximum(step_a[a, :, None], step_b[b, None, :])
        score = value + longest + 0.10 * (step_a[a, :, None] + step_b[b, None, :])
        improve = good & ~cross & (score < costs - 1e-10)
        costs[improve] = score[improve]
        for p in zip(*np.nonzero(improve)):
            prev[p] = pair
            heappush(queue, (score[p] + h[p], score[p], p))
    return None


def pack(starts, moves, minimum):
    """Earliest legal round of each move in the serial solution."""
    edges = {k: [] for k in KEYS}
    for k, a, b in moves:
        rank = edges[k][-1][0] + 1 if edges[k] else 1
        for j, c, d in reversed(edges[PEER[k]]):
            if j < rank:
                break
            if segment_clearance(a, b, c, d) < minimum:
                rank = j + 1
                break
        edges[k].append((rank, a, b))
    paths = {k: [tuple(starts[k])] for k in KEYS}
    for k in KEYS:
        for rank, a, b in edges[k]:
            if a != paths[k][-1]:
                raise ValueError("Broken relay chronology")
            paths[k].extend([a] * (rank - len(paths[k])))
            paths[k].append(b)
    return paths


def critical_length(schedule):
    """Rank paths in metres equivalent. No nominal timings enter the gate."""
    times = {k: [0.0] for k in KEYS}
    last_yaw = dict.fromkeys(KEYS)
    for i in range(len(schedule.phases)):
        for k in KEYS:
            a, b = schedule.segment(k, i)
            length = math.dist(a, b)
            cost = 0.0
            if length:
                yaw = math.atan2(b[1] - a[1], b[0] - a[0])
                turn = 0.0 if last_yaw[k] is None else abs(math.remainder(yaw - last_yaw[k], math.tau))
                cost = length + 0.32 + 0.16 * turn
                last_yaw[k] = yaw
            peer = schedule.needs[k][i]
            # Waits can depend on the peer completing THIS phase. Update
            # them after both movement costs below.
            earliest = max(times[k][-1], times[PEER[k]][min(peer, i)])
            times[k].append(earliest + cost)
        for k in KEYS:
            if schedule.needs[k][i] == i + 1:
                times[k][-1] = max(times[k][-1], times[PEER[k]][-1])
    return max(t[-1] for t in times.values())


def optimise_progress(grid, starts, moves, gap):
    """Try one measured release point on a long leg through a crossing.

    A new stop costs effort. Only keep a shorter critical path, on the
    same surveyed grid, after certifying *all* staggered progress states.
    """
    paths = pack(starts, moves, gap)
    sched, cert = compile_relay(paths, gap)
    original = critical_length(sched)
    best = original, paths, cert, None
    for i, (k, a, b) in enumerate(moves):
        length = math.dist(a, b)
        if length < 0.72:
            continue
        n = min(32, math.ceil(length / 0.08))
        unit = (np.array(b) - a) / length
        side = np.array([-unit[1], unit[0]])
        choices = set()
        for j in range(1, n):
            for offset in (0.0, -0.05, 0.05, -0.10, 0.10):
                try:
                    choices.add(grid.map_to_cell(a + unit * length * j / n + side * offset))
                except ValueError:
                    continue
        for cell in sorted(choices):
            p = grid.cell_to_map(cell)
            if min(math.dist(p, end) for end in (a, b)) < 0.30:
                continue
            if not clear_line(grid, a, p) or not clear_line(grid, p, b):
                continue
            options = moves[:i] + [(k, a, p), (k, p, b)] + moves[i + 1 :]
            alternative = pack(starts, options, gap)
            try:
                candidate, stats = compile_relay(alternative, gap)
            except ValueError:
                continue
            if stats["swept_m"] < cert["swept_m"] - 1e-9:
                continue
            effort = critical_length(candidate)
            if effort < original - 0.10 and effort < best[0]:
                best = effort, alternative, stats, (k, p)
    effort, paths, cert, extra = best
    return (
        paths,
        cert,
        dict(
            gate=extra,
            effort_before=round(original, 3),
            effort_after=round(effort, 3),
            moves=len(moves) + int(extra is not None),
        ),
    )


def plan(grid, starts, goals, radius, budget):
    safe, valid = prepare(grid)
    terminals = [tuple(poses[k]) for poses in (starts, goals) for k in KEYS]
    points = candidates(safe, valid, terminals)
    root = tuple(map(points.index, terminals[:2]))
    target = tuple(map(points.index, terminals[2:]))
    if any(a == b for a, b in zip(root, target)):
        raise ValueError("Relay requires two different starts and goals")
    gap = planned_gap(radius, ARRIVAL)
    moves, expanded = search(safe, points, root, target, gap, budget)
    paths, cert, details = optimise_progress(safe, starts, moves, gap)
    return paths, cert, dict(expanded=expanded, candidates=len(points), **details)


def validate(grid, paths, radius):
    """Replay the certificate on the current union of surveyed and fixed walls."""
    safe, _ = prepare(grid)
    terminals = {tuple(p[i]) for p in paths.values() for i in (0, -1)}
    for route in paths.values():
        for p in route:
            if tuple(p) not in terminals and math.dist(grid.cell_to_map(grid.map_to_cell(p)), p) > 1e-6:
                raise ValueError("Unexpected relay pivot inside a grid cell")
        for u, v in pairwise(route):
            if (u != v and math.dist(u, v) < MIN_MOVE) or not clear_line(safe, u, v):
                raise ValueError("Relay chord too short or outside the surveyed interior")
    return compile_relay(paths, planned_gap(radius, ARRIVAL))[1]


def export(grid, robots, start, goal, radius, budget):
    paths, cert, stats = plan(grid, start, goal, radius, budget)
    if validate(grid, paths, radius) != cert:
        raise ValueError("Relay verification changed before export")
    origin = grid.origin.position
    return dict(
        schema=1,
        planner="relay",
        frame_id=grid.frame_id,
        cell_size_m=grid.resolution,
        origin_m=[origin.x, origin.y],
        radius_m=radius,
        minimum_planned_separation_m=cert["minimum_m"],
        paths_m={robots[k]: p for k, p in paths.items()},
        cells={robots[k]: list(map(grid.map_to_cell, p)) for k, p in paths.items()},
        relay=cert,
        search=stats,
    )
