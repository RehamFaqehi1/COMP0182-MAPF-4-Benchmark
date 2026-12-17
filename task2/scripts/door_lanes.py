"""Straight approaches to the exchange in a narrow surveyed arena.

The car must already face out of its bay. Each doorway gets two *different*
swept rectangles (out and back from the exact requested endpoints). An optional
short inner leg requires a fully open turning disk at both ends. The static
map remains intact. A parked peer can be represented as a moving body.
"""

from copy import copy
from functools import cached_property, partial
from dataclasses import replace
from itertools import pairwise, product
import math
import os
from time import perf_counter

import cv2
import numpy as np

from exercises.supplied.costmap import prepare_costmap
from exercises.supplied.grid import Grid
from scripts.passing import KEYS, PEER, clear_line
from scripts.passing_plan import check_registration, check_swap, map_data, survey_mask
from scripts.schedule_io import footprint_dimensions, footprint_radius
from scripts.relay import compile_relay, planned_gap
from scripts.relay_plan import ARRIVAL, MIN_MOVE, candidates, parallel_moves, prepare


# Additional room outside the *padded* square, not a change in body size.
REQUIRED = 0.005           # reserve outside a padded square for planning
CORRECTION = 0.010         # retain the larger reserve for steering > 4 degrees
LANE_PADDING = 0.010       # per side, only for doors and their aligned starts
TRACK_RESERVE = 0.002
DRIFT_ANGLE = math.radians(4)  # sensitivity report, not an entry veto
MAX_ANGLE = math.radians(10)
OPEN_ANGLE = math.radians(20)  # only with a full turning circle plus 2 cm
MAX_SPEED = 0.07


def combine(survey, path):
    """Original, uninflated obstacles. Keep lethal + unknown from both layers."""
    source, checksum = map_data(path)
    check_registration(survey, source)
    return replace(source, costs=tuple(map(max, source.costs, survey.costs))), checksum


class Walls:
    """Separating-axis lower bound against closed obstacle squares and map edges."""

    def __init__(self, grid, radius):
        self.half = radius / math.sqrt(2)
        self.full = self
        self.origin = np.array([grid.origin.position.x, grid.origin.position.y])
        self.step = grid.resolution
        self.size = np.array([grid.width, grid.height])
        self.blocked = np.asarray(grid.costs).reshape(grid.height, grid.width) >= 254

    @cached_property
    def lane(self):
        """Keep the complete body. Only borrow from the configured padding."""
        body, padding = footprint_dimensions()
        if not (body > 0 and padding >= 0 and math.isfinite(body + padding)):
            raise ValueError("Invalid footprint dimensions")
        view = copy(self)
        view.half = max(body + LANE_PADDING, self.half - max(0., padding - LANE_PADDING))
        view.lane = view  # repeated selection never reduces the envelope again
        return view

    def margin(self, mid, yaw, length=0.0):
        """A padded square moving along its heading sweeps one exact rectangle."""
        if not all(math.isfinite(v) for v in (*mid, yaw, length)) or length < 0:
            raise ValueError("Non-finite door geometry")
        h, r = self.half, self.step
        u = np.array([math.cos(yaw), math.sin(yaw)])
        v = np.array([-u[1], u[0]])
        span = np.abs(u) * (h + 0.5 * length) + np.abs(v) * h
        local = np.asarray(mid) - self.origin
        edge = min(0.10, float(np.minimum(local - span, self.size * r - local - span).min()))
        if edge <= 0:
            return edge
        lo, hi = (
            np.maximum(0, np.floor((local - span - edge) / r).astype(int)),
            np.minimum(self.size, np.ceil((local + span + edge) / r).astype(int)),
        )
        y, x = np.where(self.blocked[lo[1] : hi[1], lo[0] : hi[0]])
        if not len(x):
            return edge
        q = (np.column_stack((x, y)) + lo + 0.5) * r - local
        a = np.max(np.abs(q) - span - r / 2, axis=1)
        pad = h + 0.5 * r * np.abs(u).sum()
        b = np.abs(q @ u) - pad - length / 2
        c = np.abs(q @ v) - pad
        return min(edge, float(np.maximum(a, np.maximum(b, c)).min()))

    def turn_room(self, point, extra):
        """Distance to closed cells, including unknowns and the map boundary."""
        limit = self.full.half * math.sqrt(2) + extra
        local = np.asarray(point) - self.origin
        if not np.isfinite(local).all() or np.minimum(local, self.size*self.step-local).min() <= limit:
            return False
        lo = np.maximum(0, np.floor((local-limit) / self.step).astype(int) - 1)
        hi = np.minimum(self.size, np.ceil((local+limit) / self.step).astype(int) + 1)
        y, x = np.where(self.blocked[lo[1]:hi[1], lo[0]:hi[0]])
        centres = (np.column_stack((x, y)) + lo + .5) * self.step
        distances = np.maximum(np.abs(centres - local) - self.step/2, 0.)
        return bool(np.all((distances**2).sum(axis=1) > limit**2))

    def line(self, a, b):
        return self.margin((np.array(a) + b) / 2, angle(a, b), math.dist(a, b))

    def open_chord(self, raw, a, b):
        # The padded square projects at least half its width on every
        # unit axis. Requiring the difference to the circumscribed radius
        # covers even the full turning circle along the entire segment.
        return self.full.line(a, b) >= self.full.half * (math.sqrt(2) - 1) and clear_line(raw, a, b)


def angle(a, b):
    return math.atan2(b[1] - a[1], b[0] - a[0])


def correction_limit(walls, start):
    """Allow a wider cone only at a fully open start, never at a tight jamb."""
    return OPEN_ANGLE if walls.turn_room(start, .02) else MAX_ANGLE


def inner_leg(a, b):
    # Ordinary door lanes are at least 30 cm long. A shorter first/last
    # segment must be a separately validated in-room manoeuvre.
    return MIN_MOVE <= math.dist(a, b) <= .24


def inner_clear(raw, walls, a, b):
    return (inner_leg(a, b) and walls.turn_room(a, ARRIVAL + .002)
            and walls.turn_room(b, ARRIVAL + .002) and walls.full.line(a, b) >= ARRIVAL
            and clear_line(raw, a, b))


def aligned_start(walls, start, pivot, yaw):
    """Also cover the small steering correction before exiting the bay.

    Every corner moves by <= radius * d_angle on a fixed-centre rotation.
    Use this bound between the measured and the planned headings.
    """
    if not math.isfinite(yaw):
        return False
    change = math.remainder(angle(start, pivot) - yaw, math.tau)
    theta = abs(change)
    if inner_leg(start, pivot):
        return (theta <= math.radians(60) and walls.turn_room(start, ARRIVAL + .002)
                and walls.turn_room(pivot, ARRIVAL + .002) and walls.full.line(start, pivot) >= ARRIVAL)
    if not math.isfinite(theta) or theta > OPEN_ANGLE + 1e-12 or walls.margin(start, yaw) < REQUIRED:
        return False
    if theta > MAX_ANGLE + 1e-12 and theta > correction_limit(walls, start) + 1e-12:
        return False
    # Preserve the original bound for small errors. For a larger correction
    # prove the whole arc in <= 1 degree slices, including between samples.
    # The new cases must retain the full extra centimetre at every angle.
    limit = CORRECTION if theta > DRIFT_ANGLE + 1e-12 else TRACK_RESERVE
    radius = math.sqrt(2) * walls.half
    if walls.margin(start, yaw + change / 2) - radius * theta / 2 > limit:
        return True
    if theta <= DRIFT_ANGLE + 1e-12:
        return False
    parts = math.ceil(theta / math.radians(1))
    return all(walls.margin(start, yaw + change * (i + .5) / parts)
               - radius * theta / (2 * parts) > limit for i in range(parts))


def pivot_options(grid, walls, pivots, start, goal, yaw):
    """Rank lane shoulders in the main open component. Check BOTH sweeps."""
    u = np.array([math.cos(yaw), math.sin(yaw)])
    to = pivots - start
    lengths = np.linalg.norm(to, axis=1)
    limit = correction_limit(walls, start)
    aligned = to @ u >= lengths * math.cos(limit) - 1e-12
    keep = aligned & (lengths >= 0.30) & (lengths <= 1.45)
    options = []
    for x, y in pivots[keep]:
        p = float(x), float(y)
        score = min(walls.line(start, p), walls.line(goal, p))
        if score < REQUIRED:
            continue
        if not clear_line(grid, start, p) or not clear_line(grid, goal, p):
            continue
        theta = abs(math.remainder(angle(start, p) - yaw, math.tau))
        if not aligned_start(walls, start, p, yaw):
            continue
        # Prefer margin and alignment, but do not drive across the whole hall.
        rank = min(0.045 + walls.full.half - walls.half, score) - 0.015 * math.dist(p, start) - 0.065 * theta
        # Use a large correction only when the original cone has no path.
        if theta > MAX_ANGLE + 1e-12:
            # At the edge of a bay, rank by the narrower of the two
            # sweeps instead of trading away clearance for a shorter leg.
            rank = score - 1. - 1e-5 * theta
        options.append((rank, p, score))
    return sorted(options, reverse=True)


def inner_option(raw, walls, pivots, start, goal, yaw):
    """Try one short forward diagonal in a deep bay. No endpoint is moved."""
    if not all(walls.turn_room(p, ARRIVAL + .002) for p in (start, goal)):
        return None
    x, y = raw.map_to_cell(start)
    n = math.ceil(.24 / raw.resolution)
    offsets = []
    for j in range(max(0, y-n), min(raw.height, y+n+1)):
        for i in range(max(0, x-n), min(raw.width, x+n+1)):
            q = raw.cell_to_map((i, j))
            if not inner_leg(start, q) or not inner_leg(goal, q):
                continue
            turn = abs(math.remainder(angle(start,q) - yaw, math.tau))
            if turn <= math.radians(60) and inner_clear(raw, walls, start, q) and inner_clear(raw, walls, goal, q):
                offsets.append((turn, q))
    # Bounded fallback. Test neighbouring directions, not every grid cell
    # of an open starting room on a finely subdivided map.
    best = None
    for turn, q in sorted(offsets)[:24]:
        options = pivot_options(raw, walls, pivots, q, q, yaw)
        if options:
            # The arriving peer can stop a little off centre at the outer
            # turn. A longer approach may make the same error less costly
            # at the jamb. Probe both lateral directions, without changing
            # either endpoint or overriding the actual release measurement.
            for _, p, spare in options:
                yaw_out = angle(q, p)
                side = np.array([-math.sin(yaw_out), math.cos(yaw_out)]) * .02
                robust = min(spare, walls.line(q, p + side), walls.line(q, p - side))
                rank = (min(.025, robust) - .002*turn - .001*math.dist(q,p), q, p, spare, len(options))
                if best is None or rank > best:
                    best = rank
    return best


def lane_reserve(raw, radius, outbound, inbound):
    """Offline sensitivity of a fixed straight lane, from the exit's viewpoint.

    A square of half width h rotated by up to 4 degrees fits in an aligned
    square of half width h*(cos(4°)+sin(4°)). Allow another cm in any
    direction. A nonpositive result does not prove a collision. It means
    the planned sweep has not also cleared this larger envelope.
    """
    walls = Walls(raw, radius).lane
    extra = 0.01
    drift = Walls(raw, math.sqrt(2) * walls.half * (math.cos(DRIFT_ANGLE) + math.sin(DRIFT_ANGLE)) + math.sqrt(2) * extra)
    # Always look out of the bay, including when checking the arriving peer.
    legs = (outbound, inbound[::-1])

    def shifted(distance):
        values = []
        for a, b in legs:
            yaw = angle(a, b)
            d = distance * np.array([-math.sin(yaw), math.cos(yaw)])
            values.append(walls.line(a + d, b + d))
        return min(values)

    return dict(
        left_1cm_m=shifted(extra),
        right_1cm_m=shifted(-extra),
        envelope_m=min(drift.line(a, b) for a, b in legs),
    )


def placement_hint(raw, walls, pivots, start, yaw):
    """Explain a failed *offline* bay check. Never return a new navigation goal."""
    if not math.isfinite(yaw):
        return "没有可用的车头朝向。"
    spare = walls.margin(start, yaw)
    note = f"原地带余量车身的额外净距下界 {spare * 100:.1f} cm，直线规划至少需要 {REQUIRED * 100:.1f} cm。"
    # First try the original mark with another heading. Re-seating the
    # chassis by hand is not equivalent to commanding a turn in a narrow bay.
    dx = pivots - start
    lengths = np.linalg.norm(dx, axis=1)
    valid = (lengths >= 0.30) & (lengths <= 1.45)
    near = pivots[valid]
    candidates = np.arctan2(dx[valid, 1], dx[valid, 0])
    turns = (candidates - yaw + math.pi) % math.tau - math.pi
    # At most one candidate per degree, closest alignment first.
    seen = set()
    for i in np.argsort(np.abs(turns)):
        degree = round(math.degrees(turns[i]))
        if degree in seen:
            continue
        seen.add(degree)
        p = tuple(near[i])
        if degree and walls.line(start, p) >= REQUIRED and clear_line(raw, start, p):
            side = "左" if degree > 0 else "右"
            return (
                note + f"同一点有出口方向，相对记录的车头向{side}约 {abs(degree)}°。"
                "核对摆放和朝向，别在门内发转向指令。"
            )
    # Lateral probes are deliberately local. They only explain sensitivity
    # to the map/placement, never relax a wall or edit a surveyed coordinate.
    left = np.array([-math.sin(yaw), math.cos(yaw)])
    ranked = []
    for cm in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6):
        test = tuple(np.asarray(start) + cm * 0.01 * left)
        if walls.margin(test, yaw) < REQUIRED:
            continue
        choices = pivot_options(raw, walls, pivots, test, test, yaw)
        if choices:
            ranked.append((min(choices[0][2], 0.025), -abs(cm), cm))
    if ranked:
        cm = max(ranked)[2]
        side = "左" if cm > 0 else "右"
        return (
            note + f"仅在静态图试算，沿记录的车头看，向{side}约 {abs(cm)} cm 有直线通道。"
            "先核对定位、实墙和指定标线。未经允许勿改起点。"
        )
    return note + "附近未找到可复核的替代摆位。检查门宽、墙格和起点。"


def pivot_offsets(step):
    # Keep the pivot in its original cell. Never move a user endpoint.
    d = min(.008, .4 * step)
    return product((-d, 0., d), repeat=2)


def centre_doors(grid, raw, paths, yaws, radius, stats, cert):
    """Refine a tight straight entrance after the discrete exchange is solved."""
    walls = Walls(raw, radius).lane
    for k in KEYS:
        peer = PEER[k]
        old = paths[k][1]
        start, goal = paths[k][0], paths[peer][-1]
        before = stats[k]["spare_m"]
        if before >= .025 + (walls.full.half - walls.half):
            continue
        options = []
        for dx, dy in pivot_offsets(grid.resolution):
            p = old[0] + dx, old[1] + dy
            spare = min(walls.line(start, p), walls.line(goal, p))
            if spare > before + .0005:
                options.append((spare, -math.dist(old, p), p))
        for spare, _, p in sorted(options, reverse=True):
            # Replace the shared pivot and any waits, never other grid nodes.
            trial = {a: row.copy() for a, row in paths.items()}
            for a, step in ((k, 1), (peer, -1)):
                j = 1 if step > 0 else len(trial[a]) - 2
                while 0 < j < len(trial[a]) - 1 and trial[a][j] == old:
                    trial[a][j] = p
                    j += step
            try:
                checked = validate(grid, raw, trial, yaws, radius)
            except ValueError:
                continue
            paths, cert = trial, checked
            stats[k].update(turn_at=p, spare_m=spare, original_spare_m=before,
                            shift_m=math.dist(p, old),
                            heading_correction_deg=math.degrees(math.remainder(angle(start,p)-yaws[k], math.tau)))
            break
    return paths, cert


def movement_bounds(row):
    """First and last moving edges, excluding stationary waits inside a bay."""
    moving = [i for i, (a,b) in enumerate(pairwise(row)) if a!=b]
    if not moving:
        raise ValueError("换位路径缺少出门和入门动作")
    return moving[0],moving[-1]


def stage_walls(walls, row, index):
    """Keep full padding between door sweeps, including in-room pivot moves."""
    first, last = movement_bounds(row)
    outbound = first + int(inner_leg(*row[first:first + 2]))
    inbound = last - int(inner_leg(*row[last:last + 2]))
    if index == outbound or index == inbound or (index < first and first == outbound) or (
            index > last and last == inbound):
        return getattr(walls, "lane", walls)
    return walls


def moving_path(row):
    """Geometry for door sweeps only. Preserve the timed row for release checks."""
    first,last = movement_bounds(row)
    return row[first:last+2]


def staggered(grid, raw, starts, targets, ends, yaws, points, gap, budget, straight, stats, radius, search):
    # Put the bays in the search as leaves. A can wait inside until
    # B has vacated the common shoulder, or vice versa. No transit via bays.
    leaves = {tuple(starts[k]):ends[k] for k in KEYS}
    def edge(a,b):
        if a in leaves:
            return b==leaves[a]
        if b in leaves:
            return a==leaves[b]
        return straight(a,b)
    nodes = [*leaves, *(q for q in points if q not in leaves)]
    if len(leaves)!=2:
        raise ValueError("起点重合")
    # The full search can save a fraction of a second by shuffling
    # sideways during the crossing. Prefer one stationary refuge clear
    # of the entire passing route, including the inbound bay segments.
    from scripts.native_schedule import segment_clearance
    a,b=ends["A"],ends["B"]
    lane=[(a,b)]+[(q,ends[k]) for k in KEYS for q in (starts[k],targets[PEER[k]])]
    pockets = (q for q in points if all(segment_clearance(q,q,u,v)>=gap+.045 for u,v in lane))
    result = None
    if math.dist(a,b)>=MIN_MOVE and straight(a,b):
        for q in sorted(pockets,key=lambda z:math.dist(z,a)+math.dist(z,b)):
            if straight(a,q) and straight(b,q):
                result = search([*leaves,a,b,q],(0,1),(1,0),gap,budget,edge)
                if result:
                    break
    refuge = result is not None
    if result is None:
        result = search(nodes,(0,1),(1,0),gap,budget,edge)
    if result is None:
        raise ValueError("共用出口找不到安全的先后顺序，请复核门口与侧面通道")
    paths,expanded = result
    for k,row in paths.items():
        first,last = movement_bounds(row)
        if any(q in leaves for q in row[first+1:last+1]):
            raise ValueError("不能借用起点房间作为会车区")
        row[last+1:] = [targets[k]]*(len(row)-last-1)
    cert = validate(grid,raw,paths,yaws,radius)
    count=sum(a!=b for row in paths.values() for a,b in pairwise(row))
    return paths,cert,dict(doors=stats,moves=count,staggered=True,
                           refuge=refuge,centre=dict(expanded=expanded,candidates=5 if refuge else len(nodes),moves=count-4))


def plan(grid, raw, starts, targets, yaws, radius, budget, *, explain=False, detours=None, algorithm="doors"):
    """Share door geometry and recheck every method against the same swept walls."""
    if algorithm not in ("doors", "reservation", "parking", "doors_cbs"):
        raise ValueError("Unknown swap algorithm")
    if algorithm != "doors" and detours is not None:
        raise ValueError("Detour selection only applies to doors")
    check_registration(grid, raw)
    safe, mask = prepare(grid)
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    if not mask.any():
        raise ValueError("没有可转身的开阔通道")
    c = np.bincount(labels.ravel())[1:].argmax() + 1
    pivots = np.array([safe.cell_to_map((int(x), int(y))) for y, x in np.argwhere(labels == c)])
    walls = Walls(raw, radius).lane
    ends, inside = {}, {}
    stats = {}
    for k in KEYS:
        start, goal = starts[k], targets[PEER[k]]
        choices = pivot_options(raw, walls, pivots, start, goal, yaws[k])
        # Detour alternatives require an identical single shared first leg.
        # A steep diagonal with little spare room is especially fragile
        # on the return leg. Prefer a straighter door sweep if it buys space.
        steep = choices and abs(math.remainder(angle(start, choices[0][1])-yaws[k], math.tau)) > MAX_ANGLE
        if detours is None and (not choices or (steep and choices[0][2] < .02)):
            step = inner_option(raw, walls, pivots, start, goal, yaws[k])
            if step and (not choices or step[3] > choices[0][2]):
                _, q, p, spare, count = step
                inside[k], ends[k] = q, p
                stats[k] = dict(turn_at=p, inner=q, spare_m=spare, options=count,
                                heading_correction_deg=math.degrees(math.remainder(angle(start,q)-yaws[k], math.tau)))
                continue
        if not choices:
            if explain and math.dist(start, goal) < 1e-6:
                point = "S1" if k == "A" else "S2"
                hint = placement_hint(raw, walls, pivots, start, yaws[k])
                raise ValueError(
                    f"{k} 门口（{point}）直线检查未通过。{hint}\n"
                    f"未改采点。若只重录 {point}，定位后用 note {point}，再执行 points 和 inspect doors。"
                )
            spare = walls.margin(start, yaws[k])
            limit = math.degrees(correction_limit(walls, start))
            why = ("起点车身净距不足，单改车头不一定有效" if spare < REQUIRED else
                   f"在 ±{limit:.0f}° 内没有同时满足出门、对车进门和转身的直线")
            raise ValueError(f"{k} 门口没有足够宽的直线通道。起点额外净距 {100*spare:.1f} cm，"
                             f"{why}。核对定位、地图和门边障碍")
        _, p, margin = choices[0]
        ends[k] = p
        stats[k] = dict(turn_at=p, spare_m=margin, options=len(choices),
                        heading_correction_deg=math.degrees(math.remainder(angle(start, p)-yaws[k], math.tau)))
    points = candidates(safe, mask, [ends["A"], ends["B"]])
    def straight(a,b):
        return walls.open_chord(raw,a,b)
    gap = planned_gap(radius, ARRIVAL)
    if algorithm in ("reservation", "parking"):
        from scripts.mapf_extensions import solve
        paths, method, expanded = solve(algorithm, points, starts, targets, ends, inside,
                                        straight, gap, budget)
        cert = validate(grid, raw, paths, yaws, radius, barrier=True)
        moves = sum(a != b for row in paths.values() for a, b in pairwise(row))
        return paths, cert, dict(doors=stats, moves=moves, mapf=method,
                                 centre=dict(candidates=len(points), expanded=expanded))
    # Use the requested search on both the regular and the shared-exit graphs.
    method_info = {}
    if algorithm == "doors_cbs":
        from scripts.door_cbs import solve as solve_cbs
        method_info["cbs"] = {}
        search = partial(solve_cbs, stats=method_info["cbs"])
    else:
        search = parallel_moves
    if math.dist(ends["A"],ends["B"]) < gap:
        if inside or detours is not None or ends["A"]==ends["B"]:
            raise ValueError("两个出口的转身点太近。请检查起点、朝向和通道")
        paths, cert, details = staggered(
            grid, raw, starts, targets, ends, yaws, points, gap, budget, straight, stats, radius, search)
        details.update(method_info)
        return paths, cert, details
    if detours is not None:
        from scripts.route_choice import select
        paths, expanded, branches, tested = select(
            points, gap, budget, straight, starts, targets,
            lambda row: validate(grid,raw,row,yaws,radius))
        detours.extend(branches)
    else:
        solution = search(points, (0, 1), (1, 0), gap, budget, straight)
        if solution is None:
            raise ValueError("门口可通过，但中部没有足够空间按此方案换位。复核场地和起点")
        paths, expanded = solution
        for k, path in paths.items():
            if inside:
                path = [inside.get(k, path[0]), *path, inside.get(PEER[k], path[-1])]
            paths[k] = [starts[k], *path, targets[k]]
    detail = dict(
        moves=sum(a != b for p in paths.values() for a, b in pairwise(p[1:-1])) - 2*len(inside),
        expanded=expanded,
        candidates=len(points),
    )
    if detours is not None:
        detail.update(tested=tested, alternatives=len(detours))
    cert = validate(grid, raw, paths, yaws, radius)
    if detours is None and not inside:
        paths, cert = centre_doors(grid, raw, paths, yaws, radius, stats, cert)
    return paths, cert, dict(centre=detail, doors=stats, moves=detail["moves"] + 4 + 2*len(inside), **method_info)


def validate(grid, raw, paths, yaws, radius, *, barrier=False):
    check_registration(grid, raw)
    if (
        set(paths) != set(KEYS)
        or not isinstance(yaws, dict)
        or set(yaws) != set(KEYS)
        or len(paths["A"]) != len(paths["B"])
        or len(paths["A"]) < 4
    ):
        raise ValueError("缺少门内外转身点")
    walls = Walls(raw, radius).lane
    turns, _ = prepare(grid)
    travel = {}
    for k,row in paths.items():
        travel[k]=moving_path(row)
        if len(travel[k])<3:
            raise ValueError("换位路径缺少门口转身点")
    for k, row in travel.items():
        if type(yaws[k]) not in (int, float) or not aligned_start(walls, row[0], row[1], yaws[k]):
            raise ValueError(k + " 车头未对准出口或起点余量不足")
        if row[1] != travel[PEER[k]][-2]:
            raise ValueError(k + " 进出转身点不一致")
        # Strip only proven in-room segments. The resulting two doorway
        # sweeps and the common middle retain all normal checks below.
        for side, near in ((row, True), (row[::-1], False)):
            if inner_leg(*side[:2]):
                if (len(row) < 6 or not inner_clear(raw, walls, *side[:2]) or
                        math.dist(grid.cell_to_map(grid.map_to_cell(side[1])), side[1]) > 1e-6):
                    raise ValueError(k + " 房内短程或转身净距不足")
                if near and (side[2] != travel[PEER[k]][-3] or
                             not aligned_start(walls, side[1], side[2], yaws[k])):
                    raise ValueError(k + " 房内转身点和出口不一致")
        if inner_leg(*row[:2]):
            row = row[1:]
        if inner_leg(*row[-2:]):
            row = row[:-1]
        for a, b in ((row[0], row[1]), (row[-1], row[-2])):
            if (
                not 0.30 <= math.dist(a, b) <= 1.45
                or not clear_line(raw, a, b)
                or walls.line(a, b) < REQUIRED
                or not turns.passable(turns.map_to_cell(b))
            ):
                raise ValueError(k + " 进出通道不满足带余量的车身检查")
        for i, p in enumerate(row[1:-1], 1):
            cell = grid.map_to_cell(p)
            centre = grid.cell_to_map(cell)
            if not turns.passable(cell):
                raise ValueError(k + " 转身点不可用")
            if math.dist(p, centre) > 1e-6:
                # Only the two shared door pivots and their adjacent holds
                # may be sub-cell. Check the actual circle, not just the cell.
                end = all(q == p for q in row[1:i+1]) or all(q == p for q in row[i:-1])
                if (not end or not walls.turn_room(p, ARRIVAL + .002) or not any(
                        math.dist(p, (centre[0]+dx, centre[1]+dy)) <= 1e-6
                        for dx, dy in pivot_offsets(grid.resolution))):
                    raise ValueError(k + " 转身点不可用")
        for a, b in pairwise(row[1:-1]):
            if a != b and (math.dist(a, b) < MIN_MOVE or not walls.open_chord(raw, a, b)):
                raise ValueError(k + " 中间直线路段不满足整圆余量")
    return compile_relay(paths, planned_gap(radius, ARRIVAL), barrier=barrier)[1]


def cleared(raw):
    """Use the exact same full rotating envelope as the native planner."""
    half = footprint_radius() / math.sqrt(2)
    return Grid.from_costmap(prepare_costmap(raw.as_costmap(), body_radius_m=half, body_clearance_m=0.0))


def encode(raw):
    # 253 blocks the centre but does not represent a physical wall.
    return [
        "".join("#" if v >= 254 else "+" if v == 253 else "." for v in raw.costs[i : i + raw.width])
        for i in range(0, len(raw.costs), raw.width)
    ]


def restore(data, path):
    """Reunite the recorded measured obstacles with the current approved walls."""
    source, checksum = map_data(path)
    rows = data.get("lane_mask")
    if (
        data.get("planning_factor") != 1
        or data["map_sha256"] != checksum
        or not isinstance(rows, list)
        or len(rows) != source.height
        or any(not isinstance(r, str) or len(r) != source.width or set(r) - set(".#+") for r in rows)
    ):
        raise ValueError("无效的门口障碍记录，重新规划")
    costs = {".": 0, "+": 253, "#": 254}
    raw = replace(
        source, costs=tuple(max(v, costs[c]) for v, c in zip(source.costs, "".join(rows), strict=True))
    )
    if encode(raw) != rows:
        raise ValueError("门口障碍记录缺失了核准地图的墙或未知格")
    return raw


def paired_survey(inputs, robots, now_ns):
    """Use both current grids without masking the peer or clearing any pixels.

    GetCostmap replies and TF are read sequentially while the two cars are
    parked. A bounded skew is fine for planning, never for authorising motion.
    Preserve the original union here. The planning copy may classify
    reciprocal hits at both measured centres as dynamic peer bodies.
    """
    grids, ages = [], {}
    for key in KEYS:
        costmap, current, _ = inputs[robots[key]]
        for label, message in (("map", costmap), ("pose", current)):
            stamp = getattr(message.header, "stamp", None)
            t = stamp.sec * 10**9 + stamp.nanosec if stamp else 0
            age = (now_ns - t) * 1e-9
            if t <= 0 or not -0.25 <= age <= 2.5:
                raise ValueError(f"{key} {label} 取图或定位时间异常，请确认两车停稳、时钟和导航")
            ages[key + "_" + label] = round(age, 4)
        grids.append(Grid.from_costmap(costmap))
    a, b = grids
    check_registration(b, a)
    return replace(a, costs=tuple(map(max, a.costs, b.costs))), dict(
        ages_s=ages,
        blocked_only_a=sum(x >= 253 > y for x, y in zip(a.costs, b.costs)),
        blocked_only_b=sum(y >= 253 > x for x, y in zip(a.costs, b.costs)),
    )


def separate_peer_returns(inputs, robots, survey, details):
    """Split *reciprocal* chassis returns from the stationary wall layer.

    Only inside a parked vehicle's core, only lethal pixels from the other
    robot, never unknown or shared cells. Preserve both original grids.
    combine() reinstates the static map, including all unknowns. The entire
    peer stays in the joint swept-body check even for a stationary wait.
    """
    patches = {}
    for k in KEYS:
        own,pose,_ = inputs[robots[k]]
        other = inputs[robots[PEER[k]]][0]
        p = pose.pose.position
        if pose.header.frame_id!="map" or not math.isfinite(p.x+p.y):
            return survey
        x,y = survey.map_to_cell((p.x,p.y))
        if not survey.contains((x,y)):
            return survey
        r = survey.resolution
        # Include a cell only if its whole area lies inside the robot.
        span = math.ceil(.13/r)
        indices = [j*survey.width+i for j in range(max(0,y-span),min(y+span+1,survey.height))
                   for i in range(max(0,x-span),min(x+span+1,survey.width))
                   if math.dist(survey.cell_to_map((i,j)),(p.x,p.y))+r/math.sqrt(2) <= .115]
        hits = [i for i in indices if other.data[i]==254 and own.data[i]<254]
        if len(hits)<2 or not any(math.dist(survey.cell_to_map((i%survey.width,i//survey.width)),
                                         (p.x,p.y))<=.065 for i in hits):
            return survey
        patches[k] = hits
    costs = list(survey.costs)
    for k,hits in patches.items():
        own = inputs[robots[k]][0]
        for index in hits:
            costs[index] = own.data[index]
    # Nav2 marks the inscribed halo of a lethal cell as 253. Remove
    # only the portion explained exclusively by a verified peer core.
    # A nearby remaining wall, hit or unknown always takes precedence.
    layer = np.array(costs,dtype=np.uint8).reshape(survey.height,survey.width)
    fixed = cv2.distanceTransform(np.uint8(layer<254),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)*survey.resolution
    for k,hits in patches.items():
        owner = np.asarray(inputs[robots[k]][0].data).reshape(layer.shape)
        seed = np.ones_like(layer)
        seed.flat[hits] = 0
        d = cv2.distanceTransform(seed,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)*survey.resolution
        halo = (layer==253)&(owner<253)&(d<=.16)&(fixed>.16)
        layer[halo] = owner[halo]
        details.setdefault("peer_halo_count",{})[k] = int(halo.sum())
    costs = layer.ravel().tolist()
    details["peer_core_cells"] = patches
    return replace(survey,costs=tuple(costs))


def from_inputs(inputs, robots, path, approved, budget, *, mode, barrier=False, both_at_ns=None,
                detour=False, algorithm="doors"):
    """Plan on a stored A survey or paired grids with explicit peer occupancy."""
    if algorithm != "doors":
        if algorithm not in ("reservation", "parking", "doors_cbs") or both_at_ns is None or detour:
            raise ValueError("Extension planning requires two live maps and no detours")
        if algorithm == "doors_cbs" and barrier:
            raise ValueError("Door CBS uses independent release")
        barrier = algorithm in ("reservation", "parking")
    if set(inputs) != set(robots.values()) or len(inputs) != 2:
        raise ValueError("双车规划需要两台不同的小车")
    if both_at_ns is None:
        survey = Grid.from_costmap(inputs[robots["A"]][0])
    else:
        survey, details = paired_survey(inputs, robots, both_at_ns)
        survey = separate_peer_returns(inputs,robots,survey,details)
        if "peer_core_cells" in details:
            print("双方都观测到对车中心，按动态车身核对。保留原图和所有未知区域。",flush=True)
    raw, checksum = combine(survey, path)
    starts, targets, yaws = {}, {}, {}
    for k, name in robots.items():
        _, current, goal = inputs[name]
        for pose, positions in ((current, starts), (goal, targets)):
            if pose.header.frame_id != "map":
                raise ValueError("起终点必须都是 map 坐标")
            p = pose.pose.position
            positions[k] = (p.x, p.y)
            if not raw.passable(raw.map_to_cell(positions[k])):
                raise ValueError(f"{k} 起点或目标点被占用")
        q = current.pose.orientation
        if not math.isclose(math.hypot(q.x, q.y, q.z, q.w), 1.0, abs_tol=0.001):
            raise ValueError("缺少有效车头朝向")
        yaws[k] = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    check_swap(starts, approved)
    if targets != {k: approved[PEER[k]] for k in KEYS}:
        raise ValueError("实际目标与核准的交换点不一致")
    grid = cleared(raw)
    radius = footprint_radius()
    if detour and (barrier or both_at_ns is None):
        raise ValueError("绕行复核需要 doors 和两车同场取图")
    branches=[] if detour else None
    started = perf_counter()
    paths, cert, stats = plan(grid, raw, starts, targets, yaws, radius, budget, detours=branches, algorithm=algorithm)
    stats["planner_elapsed_s"] = perf_counter() - started
    if both_at_ns is not None:
        stats["both_maps"] = details
    if barrier and algorithm == "doors":
        # The comparison changes only the release rules, after computing
        # the entire plan. Review and execution recompute them independently.
        cert = validate(grid, raw, paths, yaws, radius, barrier=True)
    origin = grid.origin.position
    return dict(
        schema=1,
        planner="doors_sync" if barrier and algorithm == "doors" else algorithm,
        **({"solver": "cbs"} if algorithm == "doors_cbs" else {}),
        mode=mode,
        robots=robots,
        frame_id="map",
        domain=os.environ.get("ROS_DOMAIN_ID"),
        map_sha256=checksum,
        mask=survey_mask(grid),
        lane_mask=encode(raw),
        lane_yaws=yaws,
        planning_factor=1,
        cell_size_m=grid.resolution,
        origin_m=[origin.x, origin.y],
        radius_m=radius,
        minimum_planned_separation_m=cert["minimum_m"],
        relay=cert,
        **({"detours":branches} if detour else {}),
        search=stats,
        paths_m={robots[k]: p for k, p in paths.items()},
        cells={robots[k]: list(map(grid.map_to_cell, p)) for k, p in paths.items()},
    )
