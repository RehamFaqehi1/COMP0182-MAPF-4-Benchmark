"""Find two passing places on a cleared grid and release by measured progress.

Each robot has two polylines, start -> bay and bay -> opposite goal.
Entry/entry and exit/exit must be clear for *all* relative speeds. An
exit crossing the other entry needs a separate release check (see Gate).
No ROS, timers or knowledge of the arena layout is used here.
"""

import math
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import pairwise

import cv2
import numpy as np

from scripts.native_schedule import segment_clearance

KEYS = ("A", "B")
PEER = {"A": "B", "B": "A"}
TRACK_M = 0.09       # maximum estimated cross-track error per robot
SPARE_M = 0.05       # reserve after both tracking allowances
ARRIVE_M = 0.05


class NoPassingPair(ValueError):
    """The two-bay heuristic failed even though the endpoints are connected."""


def required_gap(radius):
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Need a finite positive footprint radius")
    return 2 * radius + 2 * TRACK_M + SPARE_M


def length(points):
    return sum(math.dist(a, b) for a, b in pairwise(points))


def poly_gap(a, b):
    """Distance between polyline sweeps, without assuming synchronized motion."""
    return min(segment_clearance(p, q, r, s) for p, q in pairwise(a) for r, s in pairwise(b))


def distance_to(point, path):
    return min(segment_clearance(point, point, a, b) for a, b in pairwise(path))


def short_correction(grid, positions, targets, moving, radius):
    """Eligible SIM-only CBS correction after completed actions, never a lost link.

    Keep the peer parked. Require a cleared chord, one small endpoint miss
    and two extra stationary error allowances beyond the reserve.
    """
    if any(not math.isfinite(v) for points in (positions, targets)
           for k in KEYS for v in points[k]):
        return None
    outside = [k for k in KEYS if math.dist(positions[k], targets[k]) > ARRIVE_M]
    if len(outside) != 1 or outside[0] not in moving:
        return None
    key = outside[0]
    segment = (positions[key], targets[key])
    if (math.dist(*segment) > TRACK_M or not clear_line(grid, *segment)
            or distance_to(positions[PEER[key]], segment) < 2*radius + SPARE_M + 2*ARRIVE_M):
        return None
    return key, segment


def subdivide(path, step=0.04):
    points = [path[0]]
    for a, b in pairwise(path):
        n = max(1, math.ceil(math.dist(a, b) / step))
        for i in range(1, n):
            points.append(tuple(x + i / n * (y - x) for x, y in zip(a, b)))
        points.append(b)
    return points


def covered_cells(grid, a, b):
    """Visit every crossed grid interval, including both sides of a diagonal corner.

    Grid cells are already cleared over their full square by prepare_costmap.
    Break at every grid line rather than checking a few sampled points.
    """
    start = grid.map_to_cell(a)
    end = grid.map_to_cell(b)
    origin = grid.origin.position
    cuts = [0., 1.]
    for u, v, lo in zip(a, b, (origin.x, origin.y)):
        if u == v:
            continue
        low, high = sorted(((u - lo) / grid.resolution, (v - lo) / grid.resolution))
        for k in range(math.floor(low) + 1, math.ceil(high)):
            t = (lo + k * grid.resolution - u) / (v - u)
            if 0 < t < 1:
                cuts.append(t)
    cuts.sort()
    cells = [start]
    for t0, t1 in pairwise(cuts):
        if t1 - t0 > 1e-12:
            t = (t0 + t1) / 2
            cells.append(grid.map_to_cell((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))))
    cells.append(end)
    yield start
    for (x, y), (u, v) in pairwise(cells):
        if x != u and y != v:
            yield (x, v)
            yield (u, y)
        if (x, y) != (u, v):
            yield (u, v)


def clear_line(grid, a, b):
    return all(grid.passable(cell) for cell in covered_cells(grid, a, b))


def wavefront(grid, source, weights):
    """Dijkstra tree reused for every proposed bay, with a soft wall penalty."""
    root = grid.map_to_cell(source)
    if not grid.passable(root):
        raise ValueError(f"Point {source} is blocked on the prepared grid")
    dist = {root: 0.}
    parent = {root: None}
    queue = [(0., root)]
    while queue:
        cost, cell = heappop(queue)
        if cost > dist[cell]:
            continue
        x, y = cell
        for nxt in grid.neighbours(cell):
            u, v = nxt
            step = grid.resolution * math.hypot(u - x, v - y)
            candidate = cost + step * (weights[y, x] + weights[v, u]) / 2
            if candidate < dist.get(nxt, math.inf):
                dist[nxt], parent[nxt] = candidate, cell
                heappush(queue, (candidate, nxt))
    return dist, parent


def simplify(grid, points):
    """Replace a cell staircase by successive farthest visible vertices."""
    result = [points[0]]
    i = 0
    while i < len(points) - 1:
        j = len(points) - 1
        while j > i + 1 and not clear_line(grid, points[i], points[j]):
            j -= 1
        result.append(points[j])
        i = j
    return result


def rounded(grid, path, cut=0.32):
    """Round a heading change with a small quadratic arc if every chord is clear."""
    result = [path[0]]
    for a, p, b in zip(path, path[1:], path[2:]):
        da, db = math.dist(a, p), math.dist(p, b)
        radius = min(cut, 0.45 * da, 0.45 * db)
        if radius < 0.04:
            result.append(p)
            continue
        start = tuple(x + radius / da * (y - x) for x, y in zip(p, a))
        end = tuple(x + radius / db * (y - x) for x, y in zip(p, b))
        n = math.ceil(2 * radius / 0.06)
        curve = [tuple((1-t)**2 * u + 2 * t * (1-t) * v + t*t * w
                       for u, v, w in zip(start, p, end))
                 for t in (i / n for i in range(n + 1))]
        result.extend(curve if all(clear_line(grid, u, v) for u, v in pairwise(curve)) else [p])
    result.append(path[-1])
    return result


def approach(grid, point, tree, bay):
    cells = [bay]
    while tree[cells[-1]] is not None:
        cells.append(tree[cells[-1]])
    raw = [point] + [grid.cell_to_map(c) for c in reversed(cells[:-1])]
    if not clear_line(grid, raw[0], raw[1]):
        raw.insert(1, grid.cell_to_map(cells[-1]))
    return simplify(grid, raw)


def route_cost(route, yaw):
    """A ranking heuristic, not a prediction of measured seconds."""
    incoming, outgoing = route
    headings = [math.atan2(b[1] - a[1], b[0] - a[0])
                for a, b in pairwise(incoming + outgoing[1:])]
    if yaw is not None:
        headings.insert(0, yaw)
    turns = sum(abs(math.remainder(q - p, 2 * math.pi)) for p, q in pairwise(headings))
    return length(incoming) + length(outgoing) + 0.30 * turns


def swept_gap(routes):
    return min(poly_gap(routes["A"][leg], routes["B"][leg]) for leg in (0, 1))


def later_stop_lines(routes, radius):
    """Move SIM rolling fallback stops *along* each existing exit.

    This increases the time available for an early grant. Shorten the
    extension until the full entry sweeps still clear one another. Only a
    collinear vertex is added and no map shortcut is taken.
    """
    for centimetres in range(28, 3, -4):
        new = {}
        for k, (entry, out) in routes.items():
            start, end = out[:2]
            segment = math.dist(start, end)
            advance = min(centimetres / 100., segment - 0.15)
            if advance < .04:
                new[k] = (entry, out)
                continue
            target = tuple(u + advance * (v-u) / segment for u, v in zip(start, end))
            new[k] = (entry + [target], [target] + out[1:])
        if swept_gap(new) >= required_gap(radius) + 0.03:
            return new
    return routes


def validate_routes(grid, routes, starts, goals, radius):
    """Independently recheck a proposed pair before any control action."""
    if grid.frame_id != "map" or set(routes) != set(KEYS):
        raise ValueError("Need two named routes on the shared map")
    for key in KEYS:
        entry, exit_path = routes[key]
        for line in (entry, exit_path):
            if len(line) < 2 or not all(
                len(p) == 2 and all(type(v) in (int, float) and math.isfinite(v) for v in p)
                for p in line
            ):
                raise ValueError(f"{key}: invalid passing polyline")
            for a, b in pairwise(line):
                if a == b or not clear_line(grid, a, b):
                    raise ValueError(f"{key}: zero-length or blocked segment {a} -> {b}")
        if entry[0] != starts[key] or exit_path[-1] != goals[key] or entry[-1] != exit_path[0]:
            raise ValueError(f"{key}: inconsistent start, bay or goal")
        if min(length(entry), length(exit_path)) < 2 * ARRIVE_M:
            raise ValueError("Passing legs too short to distinguish")
    gap = swept_gap(routes)
    if gap < required_gap(radius):
        raise ValueError(f"Passing routes too close ({gap:.3f} m)")
    return gap


def find_routes(grid, starts, goals, radius, yaws=None):
    """Search both assignments of open passing places, including one-sided bays.

    Shortlist central cells per spatial bin. Score the slower route, the total
    effort, and clearance up to a preferred margin. This is a bounded heuristic;
    an empty shortlist does not prove that a general MAPF problem is infeasible.
    """
    gap = required_gap(radius)
    yaws = yaws or {}
    costs = np.array(grid.costs).reshape(grid.height, grid.width)
    free = (costs < 253).astype(np.uint8)
    room = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * grid.resolution
    weights = 1 + 1.6 * np.exp(-room / 0.13) + 0.25 * costs / 252
    fields = {}
    for kind, endpoints in (("start", starts), ("goal", goals)):
        for key in KEYS:
            point = endpoints[key]
            if not grid.passable(grid.map_to_cell(point)):
                raise ValueError(f"{key} {kind} {point} blocked after footprint clearance")
            if point not in fields:
                fields[point] = wavefront(grid, point, weights)
    possible = set.intersection(*(set(dist) for dist, _ in fields.values()))
    if not possible:
        raise ValueError("Starts and goals disconnected on the cleared grid; check survey and map")
    da, db = (fields[starts[key]][0] for key in KEYS)
    direct = da[grid.map_to_cell(starts["B"])]
    bins = {}
    width = max(1, round(0.15 / grid.resolution))
    for x, y in sorted(possible):
        p = (x, y)
        detour = da[p] + db[p]
        if (min(da[p], db[p]) < 0.19 * direct or detour > 1.65 * direct + 0.5
                or any(math.dist(point, grid.cell_to_map(p)) < 0.20 for point in fields)):
            continue
        rank = detour + 0.17 * abs(da[p] - db[p]) - 0.50 * min(room[y, x], 0.40)
        index = x // width, y // width
        bins[index] = min(bins.get(index, (math.inf, None)), (rank, p))
    candidates = [p for _, p in sorted(bins.values())[:160]]
    arms = {p: {point: approach(grid, point, tree, p) for point, (_, tree) in fields.items()}
            for p in candidates}
    options = {k: [] for k in KEYS}
    for bay in candidates:
        x, y = bay
        for key in KEYS:
            legs = (arms[bay][starts[key]], arms[bay][goals[key]][::-1])
            score = route_cost(legs, yaws.get(key)) - 0.15 * min(room[y, x], 0.3)
            options[key].append((score, legs))
    pairs = []
    for ca, a in options["A"]:
        for cb, b in options["B"]:
            if math.dist(a[0][-1], b[0][-1]) >= gap:
                balance = min(length(path[0]) / (length(path[0]) + length(path[1])) for path in (a, b))
                score = max(ca, cb) + 0.25 * (ca + cb) + 2 * max(0., 0.40 - balance)
                pairs.append((score, a, b))
    best, result = math.inf, None
    for lower_bound, a, b in sorted(pairs):
        if lower_bound >= best:
            break
        routes = {"A": a, "B": b}
        separation = swept_gap(routes)
        if separation < gap:
            continue
        score = lower_bound + 2 * max(0., gap + 0.26 - separation)
        if score < best:
            best, result = score, routes
    if not result:
        raise NoPassingPair(f"No certified passing pair found with {gap:.3f} m gap; do not dispatch")
    # Smooth corners within a leg. Never roll across a waiting point here.
    for cut in (0.32, 0.18, 0.09):
        smooth = {k: tuple(rounded(grid, path, cut) for path in legs) for k, legs in result.items()}
        if swept_gap(smooth) >= gap:
            result = smooth
            break
    validate_routes(grid, result, starts, goals, radius)
    return result


@dataclass
class Gate:
    """The peer must clear the last conflict with my entire exit sweep."""
    before: list
    after: list
    outgoing: list
    gap: float

    @classmethod
    def build(cls, routes, key, radius):
        peer = subdivide(routes[PEER[key]][0])
        outgoing = routes[key][1]
        gap = required_gap(radius)
        last = max((i + 1 for i, (a, b) in enumerate(pairwise(peer))
                    if poly_gap([a, b], outgoing) < gap), default=0)
        return cls(peer[:last + 1], peer[last:], outgoing, gap)

    def peer_clear(self, position):
        """Only early-release when the observed peer is unambiguously past the cut.

        Otherwise wait for its actual, settled arrival in the certified bay.
        """
        return (
            len(self.after) >= 2
            and distance_to(position, self.after) <= TRACK_M
            and (len(self.before) < 2 or distance_to(position, self.before) > TRACK_M + SPARE_M)
            and distance_to(position, self.outgoing) >= self.gap
        )


class Crossing:
    """One-way release. Before it opens both entries are reserved. After it
    opens only the two suffixes and the exits remain reserved, including goals.
    """
    def __init__(self, routes, radius, barrier=False, confirm=False):
        self.routes = routes
        self.gates = {k: Gate.build(routes, k, radius) for k in KEYS}
        self.barrier = barrier
        self.confirm = confirm
        self.proposed_ns = None
        self.floor = {}
        self.proofs = {}
        self.open = False
        self.stop_m = 2 * radius + SPARE_M

    def clear_now(self, positions, states):
        for k in KEYS:
            if states[k] == "wait":
                if math.dist(positions[k], self.routes[k][0][-1]) > ARRIVE_M:
                    return False
            elif (self.barrier or states[k] != "entry"
                  or not self.gates[PEER[k]].peer_clear(positions[k])):
                return False
        return True

    def withdraw(self):
        self.proposed_ns = None
        self.floor.clear()
        self.proofs.clear()

    def permit(self, positions, states, *, now_ns=None, samples=None):
        """Confirm geometry twice, with new information from both robots.

        Compare source times in one ROS clock. A packet queued before the
        proposal must not count, even if it is delivered after the proposal.
        """
        if self.open:
            return True
        if not self.clear_now(positions, states):
            self.withdraw()
            return False
        if self.confirm:
            if (not now_ns or now_ns <= 0 or not samples
                    or any(len(samples.get(k, ())) != 3 for k in KEYS)):
                self.withdraw()
                return False
            if self.proposed_ns is None:
                self.proposed_ns = now_ns
                # A sensor can lead the last /clock tick. Any sample we have
                # already seen at the proposal is still old for this purpose.
                self.floor = {k: [max(ns, now_ns) for ns in samples[k]] for k in KEYS}
                self.proofs = {k: [0, 0, 0] for k in KEYS}
                return False
            if now_ns < self.proposed_ns:
                self.withdraw()
                return False
            # Let each source prove progress independently. Remember the first
            # new sample until ROS time catches up, even if the next one is
            # again ahead of /clock. Freshness and geometry are still checked
            # for the current frame by check_motion() and clear_now().
            for k in KEYS:
                for i, ns in enumerate(samples[k]):
                    if ns <= self.floor[k][i]:
                        self.proofs[k][i] = 0
                    elif not self.proofs[k][i] or ns < self.proofs[k][i]:
                        self.proofs[k][i] = ns
            if any(ns <= 0 or ns > now_ns for k in KEYS for ns in self.proofs[k]):
                return False
        self.open = True
        return True

    def check(self, positions, states):
        if math.dist(positions["A"], positions["B"]) < self.stop_m:
            raise RuntimeError("Separation reserve exhausted")
        for k in KEYS:
            entry, exit_path = self.routes[k]
            state = states[k]
            if state in ("start", "delay", "wait", "parked"):
                target = {"start": entry[0], "delay": entry[0],
                          "wait": entry[-1], "parked": exit_path[-1]}[state]
                if math.dist(positions[k], target) > ARRIVE_M:
                    raise RuntimeError(f"{k}: moved away from its {state} position")
            else:
                if self.open:
                    path = self.gates[PEER[k]].after + exit_path[1:]
                else:
                    path = entry
                error = distance_to(positions[k], path)
                if error > TRACK_M:
                    raise RuntimeError(f"{k}: {error:.3f} m outside reserved path")
