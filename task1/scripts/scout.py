"""Pick the camera stops and an exit-aware tour before seeing any fruit.

The recorded poses contain a line of sight that worked during the survey.
We only step back on that line, never move a board, relabel a room, or
substitute an easier parking pose. A sight line is a prior, not a detection.
"""

import itertools
import math

import numpy as np

BOARDS = ("B1", "B2", "B3")
PARKS = ("P1", "P2", "P3")
SETBACKS_CM = (0, 4, 8, 12, 16)


def itinerary(order):
    return (*zip(("A", *order[:-1]), order), *((order[-1], goal) for goal in PARKS))


class ViewBlocked(ValueError):
    """A valid survey line or view is obstructed on this snapshot."""
    def __init__(self, station, message):
        self.station = station
        super().__init__(station + message)


def view_stops(points, static, costs, origin, step, half, locked=None):
    """Rank stops by full-turn clearance, then favour the larger image.

    static: 0 free, 100 occupied, -1 unknown. Live costs may add obstacles
    but cannot clear the survey. Clearance is to *closed cell edges*, not
    their centres. Never use image IDs, room labels or the requested fruit.
    """
    if static.shape != costs.shape or min(step, half) <= 0:
        raise ValueError("请核对读牌地图和代价图分辨率")
    if locked is not None and (
        not isinstance(locked, dict)
        or locked.get("version") != 1
        or not isinstance(locked.get("setback_cm"), dict)
        or set(locked["setback_cm"]) != set(BOARDS)
        or not isinstance(locked.get("order"), list)
        or sorted(locked["order"]) != list(BOARDS)
    ):
        raise ValueError("读牌预览内容不完整，请重新预览")
    original = {key: list(points[key]) for key in BOARDS}
    if locked is not None and locked.get("original") != original:
        raise ValueError("采点已改变，请重新预览")
    picked = dict(points)
    radius = half * math.sqrt(2)
    spec = dict(version=1, original=original, setback_cm={}, candidates={}, turn_radius_m=radius)
    blocked = (static != 0) | (costs >= 254)
    origin = np.asarray(origin[:2])
    upper = np.asarray(costs.shape[::-1])

    def indices(xy):
        return np.floor((xy - origin) / step).astype(int)

    def margin(xy):
        ij = indices(xy)
        if np.any(ij < 0) or np.any(ij >= upper):
            return -radius
        # Crop around each stop, including the footprint and the full
        # extra margin we report. Cap wide-open areas at 25 cm of slack.
        n = math.ceil((radius + 0.25) / step) + 1
        low, high = np.maximum(ij - n, 0), np.minimum(ij + n + 1, upper)
        hits = np.argwhere(blocked[low[1] : high[1], low[0] : high[0]])[:, ::-1]
        edge = min(np.min(xy - origin), np.min(origin + upper * step - xy), radius + 0.25)
        if len(hits):
            delta = np.maximum(np.abs(origin + (hits + low + 0.5) * step - xy) - step / 2, 0)
            edge = min(edge, np.linalg.norm(delta, axis=1).min())
        return float(edge - radius)

    for key, (x, y, a) in original.items():
        front = np.array([math.cos(a), math.sin(a)])
        length = np.arange(0, 3.51, step / 3)
        ray = indices([x, y] + length[:, None] * front)
        ray = ray[((ray >= 0) & (ray < upper)).all(axis=1)]
        hits = np.flatnonzero(static[ray[:, 1], ray[:, 0]] != 0)
        if not len(hits) or static[ray[hits[0], 1], ray[hits[0], 0]] != 100:
            raise ValueError(f"{key} 的视线未落在已知墙上，请核对角度或用原采点预览")
        wall = float(length[hits[0]])
        line = ray[: np.searchsorted(length, wall - 0.12)]
        if wall < 0.30 or np.any(blocked[line[:, 1], line[:, 0]]):
            raise ViewBlocked(key, " 读牌视线可能被挡，请检查门口和代价图")
        ranked = []
        for cm in SETBACKS_CM:
            xy = [x, y] - 0.01 * cm * front
            spare = margin(xy)
            i, j = indices(xy)
            scale = wall / (wall + 0.01 * cm)
            ok = (
                spare > 0
                and scale >= 0.87
                and costs[j, i] < 253
                and math.dist(xy, points["P" + key[1]][:2]) >= 0.30
            )
            # Once the turn has 9 cm extra room there is little value in
            # making the board smaller. The extra room is a preference.
            value = min(0.09, spare) - 0.12 * 0.01 * cm
            ranked.append(
                dict(
                    cm=cm,
                    turn_spare_m=round(spare, 4),
                    image_ratio=round(scale, 3),
                    allowed=bool(ok),
                    value=round(value, 5),
                )
            )
        spec["candidates"][key] = ranked
        choices = [c for c in ranked if c["allowed"]]
        if locked is not None:
            cm = locked["setback_cm"][key]
            choices = [c for c in choices if type(cm) is int and c["cm"] == cm]
        if not choices:
            raise ViewBlocked(key, " 暂无能完整转身且保持视线的读牌点，请检查遮挡和定位后重新预览")
        cm = max(choices, key=lambda item: item["value"])["cm"]
        spec["setback_cm"][key] = cm
        picked[key] = (*map(float, [x, y] - 0.01 * cm * front), a)
    return picked, spec


def effort(path, start, end, step):
    """Travel + turn penalty. Use longer chords to suppress raster stair-steps."""
    xy = np.asarray(path, dtype=float) * step
    stride = max(1, round(0.14 / step))
    sampled = np.vstack([xy[::stride], xy[-1]])
    d = np.diff(sampled, axis=0)
    d = d[np.linalg.norm(d, axis=1) > 1e-8]
    headings = [start[2], *np.arctan2(d[:, 1], d[:, 0]), end[2]]
    angles = sum(abs(math.remainder(v - u, math.tau)) for u, v in zip(headings, headings[1:]))
    travel = float(np.linalg.norm(d, axis=1).sum())
    # Distance-equivalent preference, not a predicted completion time.
    return travel + 0.10 * angles


def tour(points, step, leg, spec, locked=None, *, ordered=False):
    """All three destinations must be reachable, including the worst case."""
    if locked is not None:
        if locked.get("ordered", False) != ordered or (ordered and tuple(locked["order"]) != BOARDS):
            raise ValueError("读牌顺序要求已变化，请重新预览")
        orders = [tuple(locked["order"])]
    else:
        orders = [BOARDS] if ordered else itertools.permutations(BOARDS)
    spec["ordered"] = ordered
    ranked = []
    for order in orders:
        edges = itinerary(order)
        failed, weights = [], []
        for u, v in edges:
            path = leg(u, v)["path"]
            if not path:
                failed.append(u + "-" + v)
            else:
                weights.append(effort(path, points[u], points[v], step))
        weight = None
        if not failed:
            exits = weights[3:]
            weight = round(sum(weights[:3]) + 0.5 * (sum(exits) / 3 + max(exits)), 5)
        ranked.append(dict(order=list(order), cost=weight, blocked=failed))
    # On failure keep the most informative six-leg diagnostic, never drive.
    best = min(ranked, key=lambda r: (len(r["blocked"]), r["cost"] or math.inf))
    spec.update(order=best["order"], tours=ranked)
    return itinerary(best["order"])


def describe(spec):
    mode = "按 Lab 7 顺序 " if spec.get("ordered") else "自主选择顺序 "
    text = [mode + " → ".join(spec["order"]) + "，读完三块牌再选房间"]
    for key in spec["order"]:
        cm = spec["setback_cm"][key]
        candidates = spec["candidates"][key]
        pick = next(c for c in candidates if c["cm"] == cm)
        text.append(
            f"{key} 沿原视线后移 {cm} cm，转身余量 "
            f"{100 * candidates[0]['turn_spare_m']:.1f} → {100 * pick['turn_spare_m']:.1f} cm，"
            f"预计图像边长保留 {100 * pick['image_ratio']:.0f}%"
        )
    return text


def activate(node, report):
    """Install only reviewed camera stops. Keep the room keys and parking poses."""
    if not report.get("ready", report["reachable"]) or not report["reachable"]:
        raise RuntimeError("读牌路线未全部通过，未发车")
    plan = report["scout"]
    node.visit_order = ["room_" + k[1] for k in plan["order"]]
    node.view_poses = {"room_" + k[1]: tuple(report["points"][k]) for k in BOARDS}
    node.field.data["scout"] = plan
    node.field.data["visit_order"] = node.visit_order
    node.field.data["view_poses"] = node.view_poses
    print("\n".join(describe(plan)), flush=True)
