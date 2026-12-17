"""Offline reachability and route review for the Lab 9 map. No ROS or dispatch."""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exercises.supplied.planner_api import SearchLimitReached
from scripts.passing import KEYS, Gate, swept_gap
from scripts.passing_plan import LAB, cleared_map, map_data, read_cbs, read_plan, swap_coordinates
from scripts.real_robots import real_robot_names
from scripts.schedule_io import footprint_radius

# Section M3 of 9/README.md. Only valid on its specific reference image.
REFERENCE = "bc4ca003b9143412f8b72be5707cac7aae352cbf044f4f19086571d60dc0187b"
POSES = dict(S1=(.236, -.035), S2=(-1.351, 1.972), B1=(-1.124, 2.017),
             A2=(-1.598, .296), B2=(-.507, 1.598), B3=(.137, 1.591))
COLORS = dict(S1="#007b6c", S2="#c05c2b", B1="#7147a1")
EXTENSIONS = {"reservation": "Reservation-based", "parking": "Parking-and-Wait"}


# Yaws and two manually selected pairs of obstacle pixels on the hash-checked
# reference map only. These are survey landmarks, never driving waypoints.
REFERENCE_YAW = dict(S1=2.907, S2=-.105, B1=3.050, A2=-.231, B2=1.397, B3=-.066)
DOORS = {"S1": ((96, 66), (106, 67)), "S2": ((74, 93), (82, 92))}


def square_gap(raw, point, yaw, half):
    """Signed separating-axis gap for a padded square against closed wall cells.

    Positive means a separating axis exists for every obstacle. This diagnostic
    is a margin along the separating axes, not general Euclidean clearance.
    """
    x0, y0 = raw.origin.position.x, raw.origin.position.y
    x, y = point
    r = raw.resolution
    c, s = math.cos(yaw), math.sin(yaw)
    axes = np.array([[1.,0.], [0.,1.], [c,s], [-s,c]])
    edge = min(x-x0, y-y0, x0+raw.width*r-x, y0+raw.height*r-y) - half*(abs(c)+abs(s))
    ys, xs = np.where(np.asarray(raw.costs).reshape(raw.height, raw.width) >= 254)
    if not xs.size:
        return edge
    offset = np.column_stack((x0 + (xs+.5)*r - x, y0 + (ys+.5)*r - y))
    sizes = half*np.abs(axes @ axes[2:].T).sum(axis=1) + .5*r*np.abs(axes).sum(axis=1)
    return float(min(edge, (np.abs(offset @ axes.T)-sizes).max(axis=1).min()))


def optimistic_link(raw, a, b, radius, scale=10):
    """Necessary condition for any continuous disc path. Never a motion permit.

    Subdivide each source cell. The distance to just the nearest occupied
    subcell *centre*, plus the half-diagonal of the query subcell, is an
    upper bound on clearance anywhere in it. Even diagonal contact counts
    as connected. A severed link is informative, a connected link is not.
    """
    import cv2
    step = raw.resolution/scale
    free = np.uint8(np.asarray(raw.costs).reshape(raw.height, raw.width)<254)
    fine = free.repeat(scale, axis=0).repeat(scale, axis=1)
    d = cv2.distanceTransform(fine, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    maybe = np.uint8((d + math.sqrt(.5))*step + 1e-6 >= radius)
    _, labels = cv2.connectedComponents(maybe, connectivity=8)

    def region(xy):
        x,y = xy
        return labels[math.floor((y-raw.origin.position.y)/step),
                      math.floor((x-raw.origin.position.x)/step)]
    return bool(region(a) and region(a) == region(b))


def reference_checks(raw, checksum):
    if checksum != REFERENCE:
        raise ValueError("Doorway pixels apply to the original Lab 9 image only")
    radius = footprint_radius()
    gaps = {}
    for station, (left, right) in DOORS.items():
        for x,y in (left,right):
            if raw.costs[y*raw.width+x] != 254:
                raise ValueError("Reference obstacle pixels changed")
        u, v = raw.cell_to_map(left), raw.cell_to_map(right)
        x0, x1 = u[0]+raw.resolution/2, v[0]-raw.resolution/2
        gaps[station] = dict(pixels=[left,right], left_m=x0, right_m=x1, y_m=.5*(u[1]+v[1]),
                             span_m=x1-x0, span_minus_diameter_m=x1-x0-2*radius)
    return dict(door_landmarks=gaps,
                fixed_yaw_axis_gap_m={key: square_gap(raw, p, REFERENCE_YAW[key], radius/math.sqrt(2))
                                      for key,p in POSES.items()},
                optimistic_disc_S1_B1=optimistic_link(raw, POSES["S1"], POSES["B1"], radius),
                diagnostic_only=True)


def draw_landmarks(file, raw, result):
    """Show exactly which wall faces to check with a tape in the field."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon
    from matplotlib.colors import ListedColormap

    radius = result["radius_m"]
    x0, y0 = raw.origin.position.x, raw.origin.position.y
    r = raw.resolution
    costs = np.asarray(raw.costs).reshape(raw.height, raw.width)
    extent = (x0, x0+raw.width*r, y0, y0+raw.height*r)
    colors = ListedColormap(["#f5f8f9", "#183647", "#a2afba"])
    fig, axes = plt.subplots(1, 2, figsize=(10,5.4), layout="constrained")
    for ax, name in zip(axes, ["S1", "S2"]):
        x, y = POSES[name]
        ax.imshow(np.where(costs==254, 1, np.where(costs==255, 2, 0)),
                  cmap=colors, vmin=0, vmax=2, interpolation="nearest", origin="lower", extent=extent)
        item = result["reference_geometry"]["door_landmarks"][name]
        u,v,h = (item[k] for k in ["left_m","right_m","y_m"])
        ax.annotate("", (u,h), (v,h), arrowprops=dict(arrowstyle="|-|", shrinkA=0,
                    shrinkB=0, mutation_scale=12, lw=2, color="#be4616"))
        ax.text((u+v)/2, h+(.085 if name=="S1" else -.085), f'{(v-u)*100:.0f} cm',
                color="#a33911", weight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=.15", fc="white", ec="none"))
        ax.add_patch(Circle((x,y),radius,fc="none",ec="#99509b",ls="--",lw=1.7))
        a = REFERENCE_YAW[name]
        corner = np.array([[1,1],[-1,1],[-1,-1],[1,-1]])*radius/math.sqrt(2)
        hull = corner @ np.array([[math.cos(a), math.sin(a)],[-math.sin(a),math.cos(a)]])
        ax.add_patch(Polygon(hull+(x,y), lw=1.4, fc="#c1e7df", ec="#007464",alpha=.85))
        ax.text(x, y, name, ha="center", va="center", weight="bold", color="#125b57")
        end = [(u+v)/2, h]
        ax.set(xlim=(end[0]-.74,end[0]+.74), ylim=(min(y,h)-.42,max(y,h)+.42), xlabel="map x (m)")
        ax.set_title(f"{name} side  /  selected wall faces", color="#183647", weight="bold", loc="left", size=12)
        ax.tick_params(labelsize=8,length=0)
        for side in ax.spines.values():
            side.set_color("#cfdbdf")
    axes[0].set_ylabel("map y (m)")
    fig.suptitle(f'Lab 9 map only    |    padded square {math.sqrt(2)*radius*100:.1f} cm    |    turning envelope {radius*200:.1f} cm'
                 '\nMeasure both openings on site. No movement authorization.', fontsize=11)
    fig.savefig(file, dpi=160)
    plt.close(fig)


def component(grid, start):
    if not grid.passable(start):
        return set()
    seen, stack = {start}, [start]
    while stack:
        for cell in grid.neighbours(stack.pop()):
            if cell not in seen:
                stack.append(cell)
                seen.add(cell)
    return seen


def nearest(grid, point):
    """Distance to the *closed cell*, not to the obstacle pixel's centre."""
    x0, y0 = grid.origin.position.x, grid.origin.position.y
    x, y = point
    r = grid.resolution
    edge = min(x-x0, y-y0, x0 + grid.width*r-x, y0 + grid.height*r-y)
    cells = np.asarray(grid.costs).reshape(grid.height, grid.width)
    ys, xs = np.nonzero(cells >= 254)
    if xs.size:
        distances = np.hypot(np.maximum(np.abs(x - (x0 + (xs+.5)*r)) - r/2, 0),
                             np.maximum(np.abs(y - (y0 + (ys+.5)*r)) - r/2, 0))
        i = int(np.argmin(distances))
        if distances[i] <= edge:
            return dict(distance_m=float(distances[i]), cell=[int(xs[i]), int(ys[i])],
                        kind="occupied" if cells[ys[i], xs[i]] == 254 else "unknown")
    return dict(distance_m=edge, cell=None, kind="map edge")


def pinch_points(raw, prepared, first, second, radius):
    """Suggest where to remeasure on a disconnected survey. Never return a route.

    Trace a centre-favouring path on the UNPADDED raster only to locate
    narrow areas. Partition by the actual whole-cell mask and keep one
    diagnostic location per excluded stretch. This does not certify door
    width, visibility or a physically executable plan.
    """
    from heapq import heappush, heappop
    from itertools import groupby
    import cv2

    start,end=(raw.map_to_cell(p) for p in (first,second))
    report=dict(diagnostic_only=True,areas=[],optimistic_disc=None)
    if not all(raw.passable(c) for c in (start,end)):
        return dict(report,reason="endpoint")
    # Bound memory for custom/high-resolution rasters.
    if raw.width*raw.height>250000:
        return dict(report,reason="size")
    scale=min(10,max(1,int(math.sqrt(3e6/(raw.width*raw.height)))))
    report["optimistic_disc"]=optimistic_link(raw,first,second,radius,scale)
    free=np.uint8(np.asarray(raw.costs).reshape(raw.height,raw.width)<253)
    d=cv2.distanceTransform(np.pad(free,1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
    best={start:0.}
    prev={}
    queue=[(0.,start)]
    while queue:
        cost,c=heappop(queue)
        if cost!=best[c]:
            continue
        if c==end:
            break
        x,y=c
        for v in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
            if not raw.passable(v):
                continue
            step=1.+(radius/(float(d[v[1],v[0]])*raw.resolution))**3
            if cost+step<best.get(v,math.inf):
                best[v]=cost+step
                prev[v]=c
                heappush(queue,(cost+step,v))
    if end not in best:
        return dict(report,reason="raw")
    cells=[end]
    while cells[-1]!=start:
        cells.append(prev[cells[-1]])
    for blocked,group in groupby(reversed(cells),lambda c:not prepared.passable(c)):
        if not blocked:
            continue
        part=list(group)
        c=min(part,key=lambda v:d[v[1],v[0]])
        xy=raw.cell_to_map(c)
        near=nearest(raw,xy)
        report["areas"].append(dict(xy=xy,nearest=near,
                zone="S1" if start in part else "S2" if end in part else "passage"))
    return dict(report,reason="clearance")


def inspect(raw, grid, points):
    counts, groups, components = {}, {}, []
    for key, point in points.items():
        cell = grid.map_to_cell(point)
        group = None
        if grid.passable(cell):
            for i, group_cells in enumerate(components):
                if cell in group_cells:
                    group = i
                    break
            if group is None:
                group = len(components)
                components.append(component(grid, cell))
        groups[key] = group
        counts[key] = dict(xy=point, cell=cell, raw_free=raw.passable(cell),
                           prepared_free=grid.passable(cell), component=group,
                           size=len(components[group]) if group is not None else 0,
                           nearest=nearest(raw, point))
    result = dict(radius_m=footprint_radius(), resolution_m=raw.resolution, poses=counts,
                  reachable_from_S1={k: groups[k] is not None and groups[k] == groups["S1"]
                                     for k in points if k != "S1"})
    if not result["reachable_from_S1"].get("S2",True):
        result["remeasure"]=pinch_points(raw,grid,points["S1"],points["S2"],result["radius_m"])
    return result, components


def draw(file, raw, grid, result, components, routes=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Patch, Polygon
    from matplotlib.colors import ListedColormap

    x0, y0 = grid.origin.position.x, grid.origin.position.y
    h, w, r = grid.height, grid.width, grid.resolution
    shape = (h, w)
    occupied = np.array(raw.costs).reshape(shape)
    display = np.where(occupied == 254, 2, np.where(occupied == 255, 3, 0))
    prepared = np.where((display == 0) & (np.array(grid.costs).reshape(shape) >= 253), 1, display)
    s1 = result["poses"]["S1"]
    if s1["component"] is not None:
        for x, y in components[s1["component"]]:
            prepared[y, x] = 4
    extent = (x0, x0+w*r, y0, y0+h*r)
    palette = ["#f6f9fa", "#e5d9cb", "#203b4e", "#9fadb9", "#a9dfd3"]
    choices = result.get("detours", [])
    n = 2+len(choices)
    fig, axes = plt.subplots(1, n, figsize=(5*n, 4.9))
    doors = result.get("door_margins_m")
    extension = result.get("mapf")
    if extension:
        method = EXTENSIONS[extension["algorithm"]]
        first, second = extension["priority_order"]
        order = (f"movement order  {first} → {second} → {first}" if "holding_point_m" in extension
                 else f"reserved route  {first}    /    second search  {second}")
        fig.suptitle(f"{method}    /    {order}", color="#17364b", weight="bold")
    elif result.get("cbs"):
        fig.suptitle("Door CBS    /    Time-expanded A*", color="#17364b", weight="bold")
    for i, (ax, pixels) in enumerate(zip(axes, [display]+[prepared]*(n-1))):
        if i>=2:
            routes={k:[choices[i-2]["paths"][k]] for k in KEYS}
        ax.imshow(pixels, origin="lower", extent=extent, interpolation="nearest",
                  cmap=ListedColormap(palette), vmin=0, vmax=len(palette)-1)
        for name, item in result["poses"].items():
            if name not in COLORS:
                continue
            x, y = item["xy"]
            color = COLORS[name]
            ax.plot(x, y, 'o', ms=7, mec="white", color=color, zorder=6)
            dx, dy = {"S2":(-23, 19), "S1":(21, -15), "B1":(18, 19)}[name]
            ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", color=color,
                        weight="bold", ha="center", fontsize=10, zorder=7,
                        bbox=dict(fc="white", ec="none", pad=1.4, alpha=.92),
                        arrowprops=dict(arrowstyle="-", color=color, shrinkB=4))
            if not i and not doors:
                ax.add_patch(Circle((x, y), result["radius_m"], fc="none", ec=color,
                                    lw=1.1, ls="--", zorder=5))
        for j,area in enumerate([] if doors else result.get("remeasure",{}).get("areas",[]),1):
            x,y=area["xy"]
            ax.add_patch(Circle((x,y),max(.09,r*1.6),fc="none",ec="#bb302c",lw=1.6,zorder=5))
            ax.text(x,y,str(j),color="#b32c20",ha="center",va="center",size=8,weight="bold",
                    bbox=dict(fc="white",ec="none",pad=.6),zorder=8)
        if routes:
            for key, c in zip(KEYS, ("#00806b", "#ca5c21")):
                for leg in routes[key]:
                    xx, yy = zip(*leg)
                    ax.plot(xx, yy, color=c, lw=2, zorder=4)
                if len(routes[key]) == 1:
                    if doors:
                        from scripts.door_lanes import inner_leg, moving_path
                        path = moving_path(routes[key][0])
                        count = 2 if inner_leg(*path[:2]) else 1
                        for segment in range(count):
                            a,b = np.asarray(path[segment:segment+2])
                            if not i:
                                # Shade the actual outbound swept square, not a turning disc.
                                h = result["radius_m"] / math.sqrt(2)
                                u = (b-a)/np.linalg.norm(b-a)
                                v = np.array([-u[1],u[0]])
                                p,q = a-h*u,b+h*u
                                ax.add_patch(Polygon([p-h*v,q-h*v,q+h*v,p+h*v],
                                                     fc=c,ec=c,alpha=.27,zorder=3))
                                ax.annotate("",b,a,arrowprops=dict(arrowstyle="->",color=c,lw=2),zorder=7)
                            else:
                                ax.add_patch(Circle(b, result["radius_m"], fc="none", ec=c,
                                                    lw=1.3, ls="--", zorder=5))
                                ax.scatter(*b,marker="D",s=40,edgecolor="white",color=c,zorder=7)
                    ax.scatter(*routes[key][0][0], marker="s", s=25, edgecolor="white", color=c, zorder=5)
                    continue
                ax.scatter(*routes[key][0][-1], marker='D', s=42, edgecolor="white", color=c, zorder=5)
                stop = Gate.build(routes, key, result["radius_m"]).before[-1]
                ax.scatter(*stop, marker='x', s=28, color="#843a73", zorder=5)
        if extension and "holding_point_m" in extension:
            hold = extension["holding_point_m"]
            ax.scatter(*hold, marker="D", s=55, color="#7d3d81", edgecolor="white", zorder=9)
            ax.annotate("Hold", hold, xytext=(6, 6), textcoords="offset points",
                        color="#7d3d81", size=9, weight="bold", zorder=10,
                        bbox=dict(fc="white", ec="none", alpha=.9, pad=1.5))
        a, b = extent[0], extent[1]
        c, d = extent[2], extent[3]
        if result["reference"]:
            a, b, c, d = -2.42, 1.08, -.72, 2.80
        ax.set(xlim=(a, b), ylim=(c, d), xlabel="map x (m)")
        titles = (["01    Door approaches  /  padded sweeps", "02    Turn only in open space"] if doors else
                  ["01    Occupancy and centre envelopes", "02    After whole-cell clearance"])
        if choices:
            titles=["00    Shared exits  /  A & B"] + [
                f"{j:02}    Route {j}   /   {c['swept_m']:.2f} m min"
                for j,c in enumerate([result["relay"]]+[q["relay"] for q in choices],1)]
        ax.set_title(titles[i],
                     loc="left", color="#17364b", fontsize=12, weight="bold", pad=9)
        ax.tick_params(length=0, labelsize=8, colors="#425e69")
        for s in ax.spines.values():
            s.set_color("#d2dadd")
    axes[0].set_ylabel("map y (m)")
    handles = [Patch(fc=palette[j], label=label) for j, label in
               [(2, "Wall"), (3, "Unknown"), (1, "Excluded"), (4, "Connected to S1")]]
    if doors:
        handles = [Patch(fc="#00806b",label=f"A out / B in  +{100*doors['A']:.1f} cm"),
                   Patch(fc="#ca5c21",label=f"B out / A in  +{100*doors['B']:.1f} cm"),
                   Patch(fc=palette[1],label="No free rotation"),Patch(fc=palette[2],label="Wall")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(file, dpi=190, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", type=Path, default=LAB / "maps/physical_arena.yaml")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference", action="store_true", help="use only the unchanged Lab 9 map")
    mode.add_argument("--swap", type=Path, help="approved S1 and S2 on this exact map")
    plans = p.add_mutually_exclusive_group()
    plans.add_argument("--plan", type=Path, help="optional reviewed REAL passing plan")
    plans.add_argument("--doors", nargs=2, type=float, metavar=("YAW_A","YAW_B"),
                       help="offline diagonal screen with both recorded exit headings")
    plans.add_argument("--cbs-plan", type=Path, help="optional reviewed REAL step schedule")
    p.add_argument("--algorithm", choices=("doors", "doors_cbs", *EXTENSIONS),
                   help="planner for offline --doors checks")
    p.add_argument("--robots-file", type=Path)
    p.add_argument("--out", type=Path, help="new output folder")
    p.add_argument("--text", action="store_true", help="print only")
    args = p.parse_args()
    if args.algorithm and args.doors is None:
        p.error("--algorithm requires --doors YAW_A YAW_B")
    raw, checksum = map_data(args.map)
    grid, _ = cleared_map(args.map)
    if args.reference and checksum != REFERENCE:
        p.error("Lab 9 reference coordinates require the original map and occupancy image")
    points = POSES if args.reference else dict(zip(("S1", "S2"), swap_coordinates(args.swap).values()))
    routes = None
    doors = args.doors is not None
    extension = None
    cbs = None
    if doors:
        if not args.swap:
            p.error("--doors requires --swap")
        from scripts.door_lanes import plan
        starts = swap_coordinates(args.swap)
        paths,cert,stats = plan(grid,raw,starts,dict(A=starts["B"],B=starts["A"]),
                                dict(zip(KEYS,args.doors)),footprint_radius(),50000,
                                explain=True, algorithm=args.algorithm or "doors")
        if args.algorithm in EXTENSIONS:
            extension = stats["mapf"]
        if args.algorithm == "doors_cbs":
            cbs = stats["cbs"]
        routes = {k:[v] for k,v in paths.items()}
        print(f"静态直行进出可行，预计最小车心距 {cert['swept_m']:.3f} m。须重新现场勘测。")
    review = args.plan or args.cbs_plan
    if review:
        if args.reference or not args.robots_file:
            p.error("Route review requires --swap and --robots-file")
        robots = dict(zip(KEYS, real_robot_names(args.robots_file), strict=True))
        saved = json.loads(review.read_text())
        mask = saved["mask"]
        if args.cbs_plan:
            paths, cell_size, saved, lane_grid = read_cbs(review, args.map, robots, args.swap,
                                                           include_plan=True)
            doors = lane_grid is not None
            if doors:
                if saved.get("planner") in EXTENSIONS:
                    extension = saved["search"]["mapf"]
                if saved.get("planner") == "doors_cbs":
                    cbs = saved["search"]["cbs"]
                raw = lane_grid
                mask = saved["mask"]
            routes = {k: [paths[n]] for k,n in robots.items()}
            if saved["planning_factor"] == 2:
                mask = ["".join(c*2 for c in row) for row in mask for _ in range(2)]
        else:
            routes = read_plan(review, args.map, robots=robots, swap_file=args.swap)
        from dataclasses import replace
        grid = replace(grid, costs=tuple(max(v, 253 if c == "#" else 0)
                       for v, c in zip(grid.costs, "".join(mask), strict=True)))
    result, components = inspect(raw, grid, points)
    if doors:
        from scripts.door_lanes import REQUIRED, Walls, angle, inner_leg, lane_reserve, moving_path
        walls = Walls(raw,footprint_radius()).lane
        print(f"直行过门用半宽 {walls.half*1000:.0f} mm，规划另留 {REQUIRED*1000:.0f} mm。"
              f"中央通道与转身仍用半宽 {walls.full.half*1000:.0f} mm。")
        probes = result["door_sensitivity"] = {}
        margins = result["door_margins_m"] = {}
        turns = result["exit_correction_deg"] = {}
        headings = dict(zip(KEYS, args.doors)) if args.doors else saved["lane_yaws"]
        for k,other in (("A","B"),("B","A")):
            out, incoming = moving_path(routes[k][0]), moving_path(routes[other][0])
            outbound, inbound = out[:2], incoming[-2:]
            if inner_leg(*outbound):
                print(f"{k} 房内先走 {100*math.dist(*outbound):.1f} cm，停稳后对准门洞。"
                      f"对车进门后在同一点转向，再到原起点。")
                outbound = out[1:3]
            if inner_leg(*inbound):
                inbound = incoming[-3:-1]
            margin = min(walls.line(*outbound), walls.line(*inbound))
            margins[k] = margin
            print(f"{k} 出门 / 对车进门相对带余量车身，额外净距下界 {margin*100:.1f} cm。")
            turns[k] = math.degrees(math.remainder(angle(*out[:2]) - headings[k], math.tau))
            print(f"  出门起步需纠偏 {turns[k]:+.1f}°（正值向左），发车时会按实时位置重算。")
            s = probes[k] = lane_reserve(raw,footprint_radius(),outbound,inbound)
            flag = "需重点复核" if s["envelope_m"] <= 0 else "扩展包络仍有余量"
            print(f"  从门内向外看，整段偏左 1 cm 还余 {100*s['left_1cm_m']:+.1f} cm，"
                  f"偏右 1 cm 还余 {100*s['right_1cm_m']:+.1f} cm。叠加 4° 偏航试算，{flag}。")
        print("偏移只做静态试算，负值表示无法保证净距。请核对定位和实墙，勿擅自改起点。")
        print("门洞段沿直线走，房内分段需先确认有整圈转身空间。")
    result.update(reference=args.reference, map_sha256=checksum,
                  reviewed_gap_m=swept_gap(routes) if args.plan else None,
                  reviewed_type={"joint":"Joint A*", "relay":"Relay", "doors":"Doors + relay",
                                 "doors_cbs":"Doors / CBS + time-expanded A*",
                                 "doors_sync":"Doors + synchronized", **EXTENSIONS}.get(saved.get("planner"),"CBS")
                  if args.cbs_plan else "Passing" if args.plan else None)
    if cbs:
        result["cbs"] = cbs
        print("Door CBS search", cbs)
    if extension:
        result["mapf"] = extension
        print(EXTENSIONS[extension["algorithm"]], "priority", extension["priority_order"],
              "concurrent steps", extension["concurrent_steps"], "waits", extension["wait_steps"])
        if "holding_point_m" in extension:
            print("Temporary holding point (m)", extension["holding_point_m"])
    print("Offline map check only. No ROS, no commands, no dispatch file.")
    for key, info in result["poses"].items():
        if doors:
            print(f"{key} · " + ("可容纳转身圆" if info["prepared_free"] else "不能任意转身，直线已通过"))
            continue
        label = "free" if info["prepared_free"] else "BLOCKED"
        print(f"{key} {info['cell']}  {label:>7}  connected cells={info['size']:>5}  "
              f"nearest {info['nearest']['kind']}={info['nearest']['distance_m']:.3f} m")
    if not doors:
        for k, ok in result["reachable_from_S1"].items():
            print(f"S1 -> {k}   {'connected' if ok else 'NO PATH on this prepared grid'}")
    if "remeasure" in result and not doors:
        diag=result["remeasure"]
        print(dict(endpoint="起点或终点就在墙或未知格，先核对定位和图。",
                   raw="连未加车身的静态图也找不到四邻接通道，请复核墙与未知区。",
                   size="大地图跳过局部诊断。",clearance="红圈只标记优先复测区。请实量门宽和定位，不能用作导航点。")[diag["reason"]])
        for j,area in enumerate(diag["areas"],1):
            print(f"红圈 {j} · {area['zone']} 一带。图上最近 {area['nearest']['kind']} "
                  f"距该采样点 {100*area['nearest']['distance_m']:.1f} cm（单侧距离）。")
        if diag["optimistic_disc"] is False:
            print("本图连放宽采样的转身圆也不连通。优先核对真门、实测起点和地图。")
    if args.cbs_plan:
        from scripts.native_schedule import arrival_tolerance_m, physical_phases
        minimum=2*(footprint_radius()+arrival_tolerance_m(cell_size))
        phases,gap=physical_phases(paths,minimum)
        if saved.get("planner") in ("relay","doors","doors_sync","doors_cbs","reservation","parking"):
            # read_cbs has recomputed this certificate on the actual survey.
            cert = saved["relay"]
            phases,gap,minimum = cert["phases"],cert["swept_m"],cert["minimum_m"]
            result["relay"] = cert
            if "detours" in saved:
                result["detours"]=saved["detours"]
                if saved["detours"]:
                    print("核对全部备选。第一次出门到点确认后，才根据实际进度选定其中一条。")
                else:
                    print("本轮仅保留原方案，没有预计更快的绕行路线。")
                for i,d in enumerate(saved["detours"],2):
                    v=d["relay"]
                    print(f"备选 {i} · 核对 {v['reachable']} 种进度，中心距下界 {v['swept_m']:.3f} m。"
                          f"逐段前置条件 {v['needs']}")
            print(f"已检查 {cert['reachable']} 种相对进度。每段放行前，对方至少完成以下段数。")
            for k in KEYS:
                print(k,cert["needs"][k])
        result.update(reviewed_gap_m=gap,reviewed_phases=len(phases),minimum_required_m=minimum)
        print(f"合并后 {len(phases)} 段，预计最小中心距 {gap:.3f} m，要求 {minimum:.3f} m。")
        print(f"Reviewed {result['reviewed_type']}: A in green, B in orange. Use the coordinated schedule.")
        for k, n in robots.items():
            print(f"{k} {n}: {len(paths[n])-1} steps, {paths[n][0]} -> {paths[n][-1]}")
    elif routes and not doors:
        print(f"Reviewed routes, simultaneous leg minimum {swept_gap(routes):.3f} m")
    if args.reference:
        geometry = result["reference_geometry"] = reference_checks(raw, checksum)
        for key, info in geometry["door_landmarks"].items():
            print(f"{key} side: {info['span_m']:.3f} m between selected wall pixels. Remeasure on site.")
        print("S1 to B1 optimistic disc connectivity:", geometry["optimistic_disc_S1_B1"])
    if not args.text:
        directory = args.out or LAB / "results/map_checks" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        directory.mkdir(parents=True, exist_ok=False)
        draw(directory / "reachability.png", raw, grid, result, components, routes)
        if args.reference:
            draw_landmarks(directory / "doorways.png", raw, result)
        (directory / "reachability.json").write_text(json.dumps(result, indent=2) + "\n")
        print(directory)
    if doors:
        print("直线门口和中部转身路径通过。请核对实际位置、朝向和门口障碍。")
        return 0
    if not result["reachable_from_S1"]["S2"]:
        print("STOP: no certified path. Check the map and poses with staff. Do not shrink the footprint.")
        return 0 if args.reference else 2
    print("Connectivity alone does not certify a passing route. Check the live survey before dispatch.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError, SearchLimitReached) as error:
        raise SystemExit(str(error)) from error
