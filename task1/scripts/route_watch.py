"""Compare consecutive stationary observations, without clearing any Nav2 layer.

A ray that continues beyond a mark is evidence of a disagreement, never
permission to cross it. Only the normal planner on each new, unmodified
costmap gets a vote. A stable preview still needs review and a fresh preflight.
"""
import math
import os
from pathlib import Path
import time

import numpy as np

from field_map import occupancy, read_map
from field_review import chassis_side, grid


def returns_at(xy, rays):
    """Number of distinct sweeps ending near, or continuing past, the same cell."""
    # Ray rows are actual per-frame laser x, y, frame index, endpoint x, y.
    if not len(rays):
        return 0, 0
    xy = np.asarray(xy)
    v = rays[:, 3:] - rays[:, :2]
    d = xy - rays[:, :2]
    length = np.linalg.norm(v, axis=1)
    heading = v / np.maximum(length, 1e-8)[:, None]
    along = np.sum(d * heading, axis=1)
    cross = abs(heading[:, 0]*d[:, 1] - heading[:, 1]*d[:, 0])
    hit = np.linalg.norm(xy - rays[:, 3:], axis=1) <= .045
    through = (along > .10) & (length > along + .08) & (cross < .018)
    # At the edge of an object adjacent beams can pass it. Do not count
    # that sweep as contradictory if a neighbour hit the object.
    end = set(rays[hit, 2])
    return len(end), len(set(rays[through, 2]) - end)


def evidence(costs, static, report, rays):
    """Localise new occupied cells by affected stops or by a reference aisle."""
    from scipy.ndimage import distance_transform_edt, label
    from scipy.spatial import cKDTree
    from runpy import run_path

    step = report["resolution_m"]
    origin = np.asarray(report["origin"])
    extra = (costs == 254) & (static == 0)
    if not extra.any():
        return []
    # The installed ROS environment exposes scripts/, not exercises/.
    guide_fn = run_path(str(Path(__file__).resolve().parents[1]/"exercises/corridor_planner.py"))["_guide"]
    ij = np.argwhere(extra)
    xy = origin + (ij[:, ::-1]+.5)*step
    wall_d = distance_transform_edt(static == 0)*step
    # The survey-only trace is for ranking marks along a failed leg. It is
    # never saved as a usable route or passed to any motion client.
    ref = {}
    for leg in report["legs"]:
        if leg["path"]:
            continue
        a, b = leg["start"], leg["end"]
        u, v = (tuple(report["stations"][k]["cell"]) for k in (a, b))
        guide = guide_fn(np.uint8(static != 0)*254, u, v,
                       1.+(np.maximum(.31-wall_d, 0)/.085)**2)
        if guide:
            ref[a+"→"+b] = origin + (np.asarray(guide)+.5)*step
    if "view_blocked" in report:
        name = report["view_blocked"]
        ref[name+" 视线"] = np.linspace(report["points"][name][:2],
                                       report["points"]["P"+name[1]][:2], 40)
    sources = {**{k:[p[:2]] for k,p in report["points"].items()}, **ref}
    dist = {k:cKDTree(val).query(xy)[0] for k,val in sources.items()}
    # Include diagonally adjacent marks in a group.
    regions, n = label(extra, structure=np.ones((3,3)))
    region = regions[tuple(ij.T)]
    by_wall = wall_d[tuple(ij.T)]
    found = []
    for i in range(1,n+1):
        indexes = np.flatnonzero(region == i)
        def near(k):
            return float(dist[k][indexes].min())
        station = min(report["points"], key=near)
        where = station
        if ref and near(station) > .22:
            where = min(ref, key=near)
        if ref and min(near(k) for k in ref) > .30 and station not in report["blocked_stations"]:
            continue
        j = indexes[np.argmin(dist[where][indexes])]
        if dist[where][j] <= .33:
            found.append(dict(where=where, xy=xy[j].tolist(), distance_m=round(float(dist[where][j]),3),
                              near_wall=bool(by_wall[j] <= .07), cells=len(indexes)))
    found.sort(key=lambda r:(r["near_wall"], r["distance_m"], -r["cells"]))
    for mark in found[:4]:
        mark["hits"], mark["through"] = returns_at(mark["xy"], rays)
    return found[:4]


def view_change(a, b):
    """Explain the first meaningful change between two plans in the same map."""
    from scipy.spatial import cKDTree
    if a.get("view_blocked") or b.get("view_blocked"):
        return "读牌视线受阻"
    if (a.get("method") != b.get("method") or a.get("frame") != b.get("frame")
            or a["resolution_m"] != b["resolution_m"] or not 0 < a["resolution_m"] < math.inf
            or not np.array_equal(a["origin"], b["origin"])):
        return "规划器或地图坐标已改变"
    if set(a["points"]) != set(b["points"]):
        return "站点列表已改变"
    if any(not np.array_equal(x, b["points"][k]) for k,x in a["points"].items() if k!="A"):
        return "读牌或停车位置已改变"
    if len(a["legs"]) != len(b["legs"]):
        return "路段数量已改变"
    for u,v in zip(a["legs"], b["legs"]):
        if (u["start"],u["end"]) != (v["start"],v["end"]):
            return "访问顺序已改变"
        if not u["path"] or not v["path"]:
            return f'{u["start"]} → {u["end"]} 缺少可用路径'
        drift = max(cKDTree(x["path"]).query(y["path"])[0].max()
                    for x,y in ((u,v),(v,u))) * a["resolution_m"]
        if drift > .10:
            return f'{u["start"]} → {u["end"]} 路线变化约 {drift*100:.1f} cm，超过 10 cm'
    return ""


def same_view(a, b):
    return not view_change(a, b)


def recheck_view(reviewed, current):
    """Keep the previous lines for a STOP diagram only, never as a new path."""
    reason = view_change(reviewed, current)
    if "watch" in reviewed and not reviewed["watch"].get("accepted"):
        reason = "上次连续预览未通过"
    if not reason:
        return
    current.update(ready=False, reason=reason)
    if (reviewed.get("frame")==current.get("frame")
            and reviewed["resolution_m"]==current["resolution_m"]
            and np.array_equal(reviewed["origin"],current["origin"])):
        routes = {(u["start"],u["end"]):u["path"] for u in reviewed["legs"]}
        for leg in current["legs"]:
            leg["reviewed_path"] = routes.get((leg["start"],leg["end"]), [])


def relevant(watch):
    """Point to the last obstruction even if only the final frame has cleared."""
    return next(((i, r) for i,r in reversed(list(enumerate(watch["samples"],1)))
                 if not r["solved"] and (r["marks"] or r["view_error"])), (None, None))


def bearing(pose, xy):
    """Relative to the chassis at that observation, regardless of RViz view angle."""
    dx, dy = xy[0]-pose[0], xy[1]-pose[1]
    d = math.hypot(dx,dy)
    if d < .05:
        return "与车中心接近，检查定位"
    a = math.atan2(dy,dx)-pose[2]
    where = chassis_side(a)
    return f"车身{where}，距车中心约 {d*100:.0f} cm"


def advice(watch):
    notes = ["连续预览 " + " → ".join(x["state"] for x in watch["samples"])]
    if watch["stop"]:
        notes.append("STOP · "+watch["stop"])
    if watch["accepted"]:
        blocked = [s for s in watch["samples"][:-2] if not s["solved"]]
        if blocked:
            notes.append("前面有阻塞，末两次规划恢复。请确认是否仍有其他车辆经过。")
        notes.append("末两次新图均通过。仍要核对实际门口、路线和车头，确认前不发车。")
    i,latest = relevant(watch)
    if latest is None:
        return notes
    if i!=len(watch["samples"]):
        notes.append(f"以下是第 {i} 次观察留下的线索，末帧情况有变化")
    if latest.get("view_error"):
        notes.append(latest["view_error"]+"。图中原点仅作诊断。")
    for n,item in enumerate(latest["marks"][:2],1):
        hit, passed = item["hits"],item["through"]
        if item["near_wall"]:
            msg = "靠近原墙。先看雷达与两面墙是否重合，再查门柱"
        elif hit >= 3:
            msg = f"5 帧里 {hit} 帧有相应回波。请检查旁车或其他实物"
        elif passed >= 3:
            msg = f"5 帧里 {passed} 帧有射线穿过。可能有旧占用或错位，核对定位后目视确认"
        else:
            msg = "回波证据不足，可能被遮挡，不能当作空地"
        ref = "" if watch["accepted"] else f"图上 #{i}.{n} · "
        at = bearing(latest["pose"],item["xy"])
        notes.append(f'{ref}{item["where"]} 附近 · {at} · {msg}')
    return notes


def watch(take, source, *, limit=4):
    """Read only. No retries of drive commands or previous review tickets."""
    info, pixels, key = read_map(source)
    static = occupancy(info,pixels)
    records, arrays = [], {}
    first = previous = None
    stop = ""
    for i in range(limit):
        costmap, result, obs = take()
        pose = obs["pose"]
        ts = obs["stamps"]
        tick = obs["map_ns"]
        if key != result["map_sha256"] or grid(costmap).shape != static.shape:
            raise RuntimeError("连续观察中地图改变。停止并核对场次")
        if (len(ts)!=5 or not 0 < ts[0] or any(b<=a for a,b in zip(ts,ts[1:]))
                or tick <= 0 or not -.25 <= (tick-ts[-1])*1e-9 <= 2.5
                or (records and (ts[0] <= records[-1]["scans_ns"][-1] or tick <= records[-1]["map_ns"]))):
            raise RuntimeError(f"雷达或代价图时间未推进或时差过大（代价图减雷达 {(tick-ts[-1])*1e-9:+.3f} s），"
                               "停稳检查时钟和链路" if ts else "未收到雷达时间戳")
        if first is None:
            first = pose
        if not result["start_error"]["ok"]:
            stop = "起点不符。先检查实际位置、定位和采点 A"
        elif (math.dist(first[:2],pose[:2]) > .03 or
              abs(math.remainder(first[2]-pose[2], math.tau)) > .08):
            stop = "停车期间位置或朝向变化过大。请先检查定位"
        elif any(x.get("issue") in ("static_footprint","live_pose","outside") for x in result["legs"]):
            stop = "先核对实测图、车位及记录点，原地多等不能解决静态冲突"
        failed = [leg["start"]+"→"+leg["end"] for leg in result["legs"] if not leg["path"]]
        good = result["ready"] and not stop
        change = view_change(previous,result) if good and previous else ""
        accepted = bool(good and previous and not change)
        state = ("通" if good else "拦截") if not failed else "、".join(failed)+" 受阻"
        if change:
            state = "可通但"+change
            if i+1==limit:
                stop = change+"。末两张图不一致，请检查现场后重新预览"
                recheck_view(previous,result)
        if result.get("view_error"):
            state = result["view_blocked"]+" 视线或转身受限"
        marks = evidence(grid(costmap),static,result,obs["rays"]) if not good else []
        records.append(dict(state=state, map_ns=tick, scans_ns=ts, pose=pose,
                            scan_lead_s=obs.get("scan_lead_s"),
                            solved=bool(good), failed=failed, marks=marks,
                            view_error=result.get("view_error")))
        arrays[f"costs_{i}"] = grid(costmap)
        arrays[f"rays_{i}"] = obs["rays"]
        print(f"停车观察 {i+1}/{limit} · {state}",flush=True)
        if accepted or stop:
            break
        previous = result if good else None
    if not accepted and not stop:
        stop = "没有连续两次得到一致且可通过的路线。检查现场再重新预览"
    result.update(ready=accepted, watch=dict(samples=records, stop=stop, accepted=accepted))
    obs["history"] = arrays
    return costmap,result,obs


def wait_for_scan(stamp_ns, now, spin):
    """At rest, request the laptop costmap only after a slightly ahead scan.

    Sensor timestamps can lead WSL by e.g. 315 ms. Do not rewrite their
    times or relax freshness. Keep spinning TF until the clocks overlap.
    """
    ahead = (stamp_ns-now())*1e-9
    if ahead > .5:
        raise RuntimeError(f"雷达时间超前 {ahead:.3f} 秒，停稳核对 WSL 和车端时钟")
    if ahead > .15:
        end = time.monotonic()+.55
        while stamp_ns > now() and time.monotonic() < end:
            spin(.02)
    return round(ahead,4)


def recent(obs, now_ns, elapsed):
    if elapsed>30:
        raise RuntimeError("连续预览时间过长。请检查链路、时钟和导航")
    if not all(-.25 <= (now_ns-t)*1e-9 <= 2.5 for t in (obs["map_ns"],obs["stamps"][-1])):
        raise RuntimeError(f"本机减代价图 {(now_ns-obs['map_ns'])*1e-9:+.3f} s，"
                           f"本机减雷达 {(now_ns-obs['stamps'][-1])*1e-9:+.3f} s。"
                           "数据过期或时间超前，请停车检查导航、链路和时钟")


def stationary_preview(settings, context, route, *, first_only=False, scout=False):
    """Test the same stops on the next fresh grid before choosing new ones.

    A one-cell change can swap the two best setbacks even when both are
    usable. Only retain the proposed stops, never a route or an approval.
    A different proposal must still pass two consecutive observations.
    """
    from check_mission_config import preview
    from scout import ViewBlocked
    preferred = None

    def plan(grid, obs):
        nonlocal preferred
        def on_grid(**options):
            return preview(grid, settings, context, route, observation=obs,
                           first_only=first_only, **options)
        if preferred:
            try:
                fixed = on_grid(scout=True, locked=preferred)
                if fixed["ready"]:
                    fixed["scout"]["retained"] = True
                    return fixed
            except ViewBlocked:
                pass  # The previously favoured stop is obstructed on this grid.
            preferred = None
        try:
            result = on_grid(scout=scout)
        except ViewBlocked as error:
            # Original positions help diagnose the problem but cannot authorise a drive.
            result = on_grid()
            result.update(ready=False, view_blocked=error.station, view_error=str(error))
        if result["ready"] and result.get("scout", {}).get("ordered"):
            preferred = result["scout"]
        return result
    return plan


def live(robot, settings, context, route, *, first_only=False, scout=False):
    """One ROS graph and one reset monitor across all samples."""
    import rclpy
    from check_mission_config import read_grid
    from mission.field_check import planner_route, verify_controller
    from scan_fit import sampler

    if os.getenv("USE_SIM_TIME")!="false" or not os.getenv("FIELD_SESSION"):
        raise RuntimeError("连续预览只在 field.py 实机场次中使用")
    source = Path(os.environ["MAP"])
    rclpy.init(args=[])
    node = rclpy.create_node("lab7_preview",namespace=robot)
    try:
        verify_controller(node,robot,float(os.environ["REAL_SPEED"]))
        sample = sampler(node,robot,source,watch_resets=True)
        plan = stationary_preview(settings, context, route, first_only=first_only, scout=scout)
        start = time.monotonic()
        def take():
            if time.monotonic()-start > 30:
                raise RuntimeError("连续预览时间过长。请检查链路、时钟和导航")
            obs = {}
            pose, hits, ts = sample(obs)
            obs["scan_lead_s"] = wait_for_scan(ts[-1], lambda: node.get_clock().now().nanoseconds,
                                               lambda t: rclpy.spin_once(node,timeout_sec=t))
            costmap = read_grid(node,robot)
            stamp = costmap.header.stamp
            obs.update(pose=pose,hits=hits,stamps=ts,map_ns=stamp.sec*10**9+stamp.nanosec)
            recent(obs,node.get_clock().now().nanoseconds,time.monotonic()-start)
            if planner_route(node) != route:
                raise RuntimeError("无法核对同一规划器。请检查本轮 nav")
            result = plan(costmap, obs)
            return costmap,result,obs
        latest=watch(take,source)
        recent(latest[2],node.get_clock().now().nanoseconds,time.monotonic()-start)
        return latest
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
