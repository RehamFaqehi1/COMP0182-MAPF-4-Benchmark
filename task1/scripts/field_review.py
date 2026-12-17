"""Explain a live field preview without changing the costmap or driving.

Coordinates are map metres. "Extra" means a marked cell which the saved raster
calls free. It may be an actual object, imperfect localisation or an older hit.
Absence of a matching return is never evidence that a space is clear.
"""
import math

import numpy as np

from field_map import check_geometry, occupancy, read_map


def chassis_side(radians):
    """Eight directions in the chassis frame. Positive angles point left."""
    sector = math.floor(radians / (math.pi / 4) + .5) % 8
    return ("正前方", "左前方", "正左侧", "左后方", "正后方", "右后方", "正右侧", "右前方")[sector]


def view_yaw(poses):
    """Positive Y faces the rooms even after A is moved to the opposite side."""
    if "P1" in poses and "P3" in poses:
        dx,dy = np.subtract(poses["P3"][:2],poses["P1"][:2])
        if math.hypot(dx,dy) > .3:
            return math.atan2(dy,dx) + math.pi/2
    return poses["A"][2]


def display_frame(saved_a, yaw):
    """Transform for plots only. ROS and the evidence continue to use map metres."""
    from matplotlib.transforms import Affine2D
    rotation = math.pi/2 - yaw
    return Affine2D().translate(-saved_a[0],-saved_a[1]).rotate(rotation), rotation


def grid(costmap):
    m = costmap.metadata
    return np.frombuffer(bytes(costmap.data), np.uint8).reshape(m.size_y, m.size_x)


def diagnose(costmap, report, source, hits):
    from scipy.ndimage import label
    info, pixels, key = read_map(source)
    check_geometry(costmap.metadata, info, pixels.shape)
    costs = grid(costmap)
    static = occupancy(info, pixels)
    step = report["resolution_m"]
    origin = np.asarray(report["origin"])
    extra = (costs == 254) & (static == 0)
    marks = origin + (np.argwhere(extra)[:, ::-1] + .5) * step
    components, _ = label(costs < 253)  # four neighbours, as in the base planner
    report["map_sha256"] = key
    report["extra_mark_count"] = len(marks)
    report["stations"] = {}
    if any(leg["start"] == "A" and not leg["path"] for leg in report["legs"]):
        from field_map import start_hint
        hint = start_hint(info, pixels, report["points"]["A"])
        if hint:
            report["start_hint"] = hint
    for name, pose in report["points"].items():
        xy = np.asarray(pose[:2])
        x, y = np.floor((xy-origin)/step).astype(int)
        item = dict(cell=[int(x),int(y)], cost=None, component=0, static=None)
        if 0 <= x < costs.shape[1] and 0 <= y < costs.shape[0]:
            item.update(cost=int(costs[y,x]), component=int(components[y,x]), static=int(static[y,x]))
        if len(marks):
            dist = np.linalg.norm(marks-xy, axis=1)
            nearest = marks[np.argmin(dist)]
            item["extra_m"] = round(float(dist.min()), 4)
            item["extra_xy"] = nearest.tolist()
            if len(hits):
                item["hit_to_extra_m"] = round(float(np.linalg.norm(hits-nearest, axis=1).min()), 4)
        report["stations"][name] = item
    affected = set()
    for leg in report["legs"]:
        if leg["path"]:
            continue
        names = (leg["start"],leg["end"])
        items = [report["stations"][name] for name in names]
        if "当前定位" in leg["error"]:
            leg["issue"] = "live_pose"
        elif "车身" in leg["error"]:
            leg["issue"] = "static_footprint"
        elif any(x["cost"] is None for x in items):
            leg["issue"] = "outside"
        elif not all(x["component"] for x in items):
            leg["issue"] = "endpoint"
            affected.update(k for k,x in zip(names,items) if not x["component"])
        elif items[0]["component"] != items[1]["component"]:
            leg["issue"] = "disconnected"
        else:
            leg["issue"] = "turn"
    report["blocked_stations"] = sorted(affected)


def advice(report):
    """Return a short reason first, followed by actions. No inferred clearances."""
    from mission.field_check import describe_start
    delta = report["start_error"]
    lines = [("PASS" if delta["ok"] else "STOP") + " · " + describe_start(delta)]
    if "watch" in report:
        from route_watch import advice as explain_watch
        lines.extend(explain_watch(report["watch"]))
    if delta["ok"] and report.get("start_hint"):
        lines.append(report["start_hint"])
    if not delta["ok"] or any(leg.get("issue")=="live_pose" for leg in report["legs"]):
        lines.append("先确认实车在 A。若地图定位错，停 nav 后在 RViz 只校准一次，等雷达贴墙再启动 nav。")
        return lines
    issues = {r.get("issue") for r in report["legs"]}
    for k in report["blocked_stations"]:
        item = report["stations"][k]
        why = {253:"靠障碍太近", 254:"障碍", 255:"未知区域"}.get(item["cost"], "地图外")
        line = f"{k} 被挡（代价 {item['cost']}，{why}）"
        if item.get("extra_m", math.inf) <= .23:
            line += f"。距最近的新增障碍格 {100*item['extra_m']:.1f} cm"
            if "hit_to_extra_m" in item:
                line += f"，该格距最近的新回波 {100*item['hit_to_extra_m']:.1f} cm"
        lines.append(line)
    if "static_footprint" in issues:
        lines.append("静态图上车身与墙或未知区重叠。先核对定位，只补录确实有问题的点，再 assemble。")
    if "outside" in issues:
        lines.append("有坐标落在地图外。核对地图原点、场次和当前定位。")
    if "disconnected" in issues:
        lines.append("通道断开。先看门口和走廊，不必把每个失败终点都重录。")
    if "turn" in issues:
        lines.append("中心可通，带车身转不过去。检查门口、拐角和读牌点是否贴墙。")
    if issues & {"turn", "endpoint", "disconnected"}:
        lines.append("红色为静态空地上的额外标记。先目视排查其他车和遮挡，雷达未扫到不代表空闲。")
        lines.append("若现场已清空且雷达贴墙，停稳后只重启 nav，再预览。若刚重设了定位，务必重新检查。")
    return lines


def draw(ax, costmap, report, hits, pixels, info, frame):
    """Overlay only. No filtering or substitution in the planning grid."""
    from matplotlib.colors import ListedColormap
    costs = grid(costmap)
    step = report["resolution_m"]
    ox, oy = report["origin"]
    static = occupancy(info, pixels)
    h, w = costs.shape
    # Saturated black in the original Greys scale hid blocked cells.
    extent = (ox, ox+w*step, oy, oy+h*step)
    ax.imshow(np.clip(costs/252.,0,1), origin="lower", extent=extent,
              cmap=ListedColormap(["#f7fafb","#ebf1f4","#dce7ed","#cadbe4","#b4cbd9"]),
              vmin=0, vmax=1, interpolation="nearest", transform=frame+ax.transData)
    kind = np.zeros_like(costs)
    kind[costs==253] = 1
    kind[static==100] = 2
    kind[(costs==255) | (static<0)] = 3
    kind[(costs==254) & (static==0)] = 4
    ax.imshow(kind, origin="lower", extent=extent, vmin=0, vmax=4,
              cmap=ListedColormap(["#00000000","#f4d397","#253648","#8494a3","#d72437"]),
              interpolation="nearest", transform=frame+ax.transData)
    if report.get("watch") and not report["ready"]:
        from route_watch import relevant
        n,last=relevant(report["watch"])
        for i,mark in enumerate(last["marks"][:2] if last else [],1):
            x,y = frame.transform(mark["xy"])
            ax.scatter(x,y,s=285,facecolors="none",edgecolors="#922769",lw=1.5,zorder=7)
            ax.annotate(f"#{n}.{i}",(x,y),xytext=(10,10),textcoords="offset points",
                        color="#922769",fontweight="bold",zorder=7)
    if hits is not None and len(hits):
        ax.scatter(*frame.transform(hits).T, s=2.5, color="#00979d", lw=0, zorder=2, alpha=.72)
    ax.scatter(*frame.transform(report["recorded_start"][:2]), s=100, marker="+", c="#773dca",
               linewidths=2, zorder=6)
