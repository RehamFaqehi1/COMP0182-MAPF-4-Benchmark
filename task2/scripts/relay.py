"""Independent progress for a validated two-robot step schedule.

A gate protects an entire pair of swept segments, including both endpoints.
Progress means the robot is *measured stopped* at the end, not that its
action has been sent. No clocks, simulator poses or fruit labels here.
"""

from dataclasses import dataclass
import math

from exercises.supplied.paths import position_at
from scripts.native_schedule import physical_phases, segment_clearance
from scripts.passing import KEYS, PEER


def track_limit(arrival, sim):
    # SIM uses the coarse 0.5 m classroom grid. The physical tracker retains
    # the original surveyed phase bound, with extra reserve between bodies.
    return 0.035 if sim else max(arrival, 0.0325)


def planned_gap(radius, arrival, sim=False):
    return 2 * (radius + track_limit(arrival, sim)) + (0.005 if sim else 0.04)


def project(point, segment):
    a, b = segment
    dx, dy = b[0] - a[0], b[1] - a[1]
    norm = dx * dx + dy * dy
    u = min(1.0, max(0.0, ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / norm)) if norm else 0.0
    return a[0] + u * dx, a[1] + u * dy


@dataclass(frozen=True)
class Relay:
    phases: tuple  # (first, last), inclusive, original CBS move indices
    stops: dict  # starts, then one endpoint per phase, padded when parked
    needs: dict  # minimum completed peer phases before starting phase i
    minimum: float

    def enabled(self, key, done):
        i = done[key]
        return i < len(self.phases) and done[PEER[key]] >= self.needs[key][i]

    def segment(self, key, i):
        return self.stops[key][i : i + 2]

    def verify(self):
        """Check every reachable relative progress, including either robot freezing.

        At a pair of counters, cover the whole next segment of *each* enabled
        robot. A delayed/unreleased robot occupies the start of that segment.
        A disabled or finished robot occupies its stop. One completion at a
        time covers simultaneous finishes too, since permissions are monotone.
        """
        n = len(self.phases)
        if n == 0 or not math.isfinite(self.minimum) or self.minimum <= 0:
            raise ValueError("Empty relay or invalid separation")
        for k in KEYS:
            requires = self.needs[k]
            if (
                len(requires) != n
                or len(self.stops[k]) != n + 1
                or any(type(i) is not int or not 0 <= i <= n for i in requires)
                or any(x > y for x, y in zip(requires, requires[1:]))
            ):
                raise ValueError("Malformed relay dependencies")
        stack = [(0, 0)]
        seen = set()
        smallest = math.inf
        concurrent = 0
        while stack:
            a, b = stack.pop()
            if (a, b) in seen:
                continue
            seen.add((a, b))
            done = {"A": a, "B": b}
            go = {k: self.enabled(k, done) for k in KEYS}
            if not any(go.values()) and (a, b) != (n, n):
                raise ValueError(f"Relay deadlock after {a}/{b}")
            end_a, end_b = a + int(go["A"]), b + int(go["B"])
            gap = segment_clearance(
                self.stops["A"][a], self.stops["A"][end_a], self.stops["B"][b], self.stops["B"][end_b]
            )
            if not math.isfinite(gap) or gap < self.minimum - 1e-10:
                raise ValueError(f"Insufficient relay separation after {a}/{b}")
            smallest = min(smallest, gap)
            if go["A"]:
                stack.append((end_a, b))
            if go["B"]:
                stack.append((a, end_b))
            concurrent += int(
                all(go.values())
                and self.stops["A"][a] != self.stops["A"][end_a]
                and self.stops["B"][b] != self.stops["B"][end_b]
            )
        return dict(
            reachable=len(seen),
            concurrent=concurrent,
            minimum_m=self.minimum,
            swept_m=smallest,
            phases=[list(p) for p in self.phases],
            needs={k: list(self.needs[k]) for k in KEYS},
        )


def compile_relay(paths, minimum, *, barrier=False, split_step=None):
    """Keep the original phase order for conflicts only. Do not cut corners.

    A repeated cell is a scheduled wait. Even far from a crossing, it can
    only finish after the peer's corresponding move. Paired waits require
    both previous moves, not one another. Parked tails remain occupied.
    """
    if set(paths) != set(KEYS) or not math.isfinite(minimum) or minimum <= 0:
        raise ValueError("Expected A/B routes and positive clearance")
    if any(
        not p or any(len(pt) != 2 or not all(map(math.isfinite, pt)) for pt in p) for p in paths.values()
    ):
        raise ValueError("Expected non-empty, finite metric paths")
    paths = {k: tuple(map(tuple, path)) for k, path in paths.items()}
    phases, _ = physical_phases(paths, minimum)
    if split_step is not None:
        phases = tuple(
            part
            for i, j in phases
            for part in (((i, split_step - 1), (split_step, j)) if i < split_step <= j else ((i, j),))
        )
    stops = {k: (path[0], *(position_at(path, j) for _, j in phases)) for k, path in paths.items()}
    needs = {}
    for k in KEYS:
        x, y = stops[k], stops[PEER[k]]
        required = 0
        needs[k] = []
        for i, (start, _) in enumerate(phases):
            if barrier:
                required = i
            else:
                for j in range(i - 1, required - 1, -1):
                    if segment_clearance(x[i], x[i + 1], y[j], y[j + 1]) < minimum - 1e-10:
                        required = j + 1
                        break
            if x[i] == x[i + 1] and start < len(paths[k]):
                required = max(required, i + int(y[i] != y[i + 1]))
            needs[k].append(required)
        needs[k] = tuple(needs[k])
    schedule = Relay(phases, stops, needs, minimum)
    return schedule, schedule.verify()
