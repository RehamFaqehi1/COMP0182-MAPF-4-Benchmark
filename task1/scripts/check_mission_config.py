"""Offline config validation or an optional read-only live costmap review."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from runpy import run_path
import os
import yaml


def get_snapshot(robot, *, observation=None):
    """Read one global costmap. This node has no action clients or velocity publisher."""
    import rclpy
    from mission.field_check import planner_route, verify_controller

    rclpy.init(args=[])
    node = rclpy.create_node("lab7_preview", namespace=robot)
    try:
        if os.environ.get("FIELD_SESSION") and os.environ.get("USE_SIM_TIME")=="false":
            verify_controller(node,robot,float(os.environ["REAL_SPEED"]))
        if observation is not None:
            from scan_fit import collect
            pose, hits, stamps = collect(node, robot, Path(os.environ["MAP"]), watch_resets=True)
            observation.update(pose=pose, hits=hits, stamps=stamps)
        return read_grid(node,robot), planner_route(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def read_grid(node, robot):
    import time
    import rclpy
    from nav2_msgs.srv import GetCostmap
    # Lab 7 runs one global Nav2 stack with a namespaced laser. Lab 8 differs.
    service = "/global_costmap/get_costmap"
    client = node.create_client(GetCostmap, service)
    try:
        if not client.wait_for_service(timeout_sec=10.):
            raise TimeoutError(f"No {service}. Check Nav2, namespace and ROS discovery")
        end = time.monotonic()+3.
        while True:
            sources = node.get_publishers_info_by_topic("/global_costmap/costmap")
            scans = node.get_subscriptions_info_by_topic(f"/{robot}/scan")
            if len(sources) == 1 and any(s.node_namespace == "/global_costmap" for s in scans):
                break
            if time.monotonic() >= end:
                raise RuntimeError(f"Cannot verify a single global costmap listening to /{robot}/scan")
            rclpy.spin_once(node, timeout_sec=.1)
        # A newly discovered service can receive a request before its reply
        # path is ready. Retry this read once, never a movement command.
        for attempt in range(2):
            future = client.call_async(GetCostmap.Request())
            rclpy.spin_until_future_complete(node, future, timeout_sec=6.)
            if future.done():
                return future.result().map
            future.cancel()
            if attempt == 0:
                print("No costmap reply yet. Retrying this read once.", flush=True)
                if (len(node.get_publishers_info_by_topic("/global_costmap/costmap")) != 1
                        or not any(s.node_namespace == "/global_costmap"
                                   for s in node.get_subscriptions_info_by_topic(f"/{robot}/scan"))):
                    raise RuntimeError("Costmap source changed. Check Nav2 and the robot name.")
        raise TimeoutError(f"Timeout reading {service} twice. No preview available")
    finally:
        node.destroy_client(client)


def failed_recheck(folder, costmap, report, observation):
    """Record a failed recheck beside the operator's original, never as a ticket."""
    tag = datetime.now(timezone.utc).strftime("%H%M%S_%f")
    where = folder/f"recheck_{tag}"
    report["recheck"] = True
    save_preview(costmap,report,where,observation=observation)
    print("复检未通过，保留现场图",where/"routes.png",flush=True)
    return str(where)


def before_dispatch(node):
    """After the operator prompt, check the current grid, not the one on screen."""
    import math
    from field_review import advice
    from field_map import wait_map
    field = node.field
    path = Path(os.environ["FIELD_REVIEW"])
    previous = json.loads(path.read_text())
    field.data["review"] = str(path)
    if (previous.get("mode")!="REAL" or not previous.get("ready")
            or previous["robot"]!=field.name or previous["target"]!=node.target_fruit
            or previous["survey"]!=node.mission_context["survey"]
            or previous["method"]!=field.data["planner_route"]):
        raise RuntimeError("预览与本次任务不匹配。请重新预览")
    wait_map(node, Path(os.environ["MAP"]))
    costmap = read_grid(node, field.name)
    # Decoding the map and costmap blocks this single-threaded executor.
    # Drain queued TF and require new, stationary samples before planning.
    field.await_still(fresh=True)
    current = field.check()
    if not field.stopped():
        raise RuntimeError("确认期间小车未停稳，请重新预览")
    # Match the 10 cm drift bound of the single-leg review and Nav2's
    # original goal tolerance. Keep the full start and feedback checks too.
    if math.dist(previous["points"]["A"][:2],current[:2]) > .10:
        raise RuntimeError("与刚才的预览相比，车位已经变化超过 10 cm。请检查定位并重新预览")
    observation = dict(pose=current,hits=[],stamps=[])
    scout = os.getenv("LAB7_SCOUT") in ("1","123")
    if scout != ("scout" in previous) or (scout and not previous["scout"]):
        raise RuntimeError("本次读牌方式与确认的预览不一致，请重新预览")
    result = preview(costmap,(node.target_fruit,node.view_poses,node.goal_poses),
                     node.mission_context, previous["method"], observation=observation,
                     **(dict(scout=True, locked=previous["scout"]) if scout else {}))
    if scout and any(tuple(x) != tuple(previous["points"][k])
                     for k,x in result["points"].items() if k != "A"):
        raise RuntimeError("读牌或停车点已变化，请重新预览")
    if result["ready"] and "watch" in previous:
        # A later snapshot can be navigable while taking a different doorway.
        from route_watch import recheck_view
        recheck_view(previous, result)
    field.data["recheck"] = dict(ready=result["ready"],start_error=result["start_error"],
                                 blocked_stations=result["blocked_stations"],
                                 failed_legs=[f"{l['start']}-{l['end']}" for l in result["legs"] if l["error"]])
    if not result["ready"]:
        if result.get("reason"):
            print("STOP · "+result["reason"]+"。请核对新图，重新预览。", flush=True)
            field.data["recheck"]["reason"] = result["reason"]
        else:
            print("\n".join(advice(result)), flush=True)
        result.update(mode="REAL",robot=field.name,target=node.target_fruit,survey=previous["survey"])
        field.data["recheck"]["evidence"] = failed_recheck(path.parent,costmap,result,observation)
        raise RuntimeError("发车前复检失败，未发送目标。检查起点和通道后重新预览")
    # Planning may have occupied the executor. Require fresh feedback again.
    field.await_still(fresh=True)
    if math.dist(current[:2], field.check()[:2]) > .10:
        raise RuntimeError("复检时定位发生变化。确认车辆已停，检查定位后重新预览")
    field.verify_start(node.mission_context["start"])
    if scout:
        from scout import activate
        # The second pass validates exactly one order. Keep all six original
        # alternatives in the log for later comparison.
        result["scout"]["tours"] = previous["scout"]["tours"]
        activate(node,result)
    print("PASS: 发车前已用新代价图复核六段。", flush=True)


def sim_review(robot):
    """Only an isolated Gazebo practice run can supply a guided screenshot."""
    if os.getenv("LAB7_SIM_REVIEW") != "1":
        return None
    if (os.getenv("USE_SIM_TIME") != "true" or os.getenv("LAB7_ARENA_SIM") != "1"
            or os.getenv("FIELD_SESSION") or robot != "tb_exam"):
        raise RuntimeError("分步演练仅用于隔离 Gazebo")
    from field_map import read_map
    expected = json.loads(Path("guided/routes.json").read_text())
    if (expected.get("mode") != "SIM" or expected.get("robot") != robot
            or not expected.get("ready") or not expected.get("watch",{}).get("accepted")
            or read_map(Path(os.environ["MAP"]))[2] != expected.get("map_sha256")):
        raise RuntimeError("仿真预览与本轮不符，未发车")
    return expected


def check_sim_route(expected, report):
    if expected is None:
        return
    from route_watch import same_view
    if (not report["reachable"] or expected["method"] != report["method"]
            or bool(expected.get("scout")) != bool(report.get("scout"))
            or not same_view(expected, report)):
        raise RuntimeError("当前仿真路线与刚才看的图不同。未发车，请重试本轮练习")
    print("PASS: 仿真重新规划与已核对的路线一致", flush=True)


def sim_scout(node):
    """Course Gazebo only, without physical review tickets or marker truth."""
    from scout import activate
    from mission.field_check import planner_route
    if not node.get_parameter("use_sim_time").value or node.field.data["mode"] != "SIM":
        raise RuntimeError("真车选点要走 field.py 的预览和发车复核")
    route = planner_route(node)
    if route != "corridor":
        raise RuntimeError("请用 LAB7_ROUTE=corridor 启动仿真 nav")
    costmap = read_grid(node,node.field.name)
    # Match the physical preflight. The service response can arrive while
    # TF callbacks are still queued. Wait for NEW stationary samples before
    # inspecting the pose. Never change freshness limits after dispatch.
    node.field.await_still(fresh=True)
    current = node.field.check()
    scout = os.getenv("LAB7_SCOUT") in ("1","123")
    expected = sim_review(node.field.name)
    report = preview(costmap,(node.target_fruit,node.view_poses,node.goal_poses),
                     dict(start=current),route,scout=scout,
                     locked=expected.get("scout") if expected else None)
    check_sim_route(expected, report)
    node.field.data["planner_route"] = route
    if os.getenv("LAB7_ARENA_SIM") == "1":
        report.update(mode="SIM",robot=node.field.name,target=node.target_fruit)
        save_preview(costmap,report,Path("logs/previews")/node.field.file.stem)
    if not report["reachable"]:
        raise RuntimeError("仿真六段路线预检未通过")
    if scout:
        activate(node,report)
    node.field.await_still(fresh=True)


def preview(costmap, settings, context, route, *, first_only=False, observation=None,
            scout=False, locked=None):
    """Run the two A* choices on a copy of the same snapshot. No edits to Nav2."""
    from geometry_msgs.msg import PoseStamped

    lab = Path(__file__).resolve().parents[1]
    adapter = run_path(str(lab/"packages/planner/nodes/path_adapter.py"))
    select = run_path(str(lab/"exercises/clearance_planner.py"))["select_route"]
    base = run_path(str(lab/"exercises/planner.py"))["a_star_impl"]
    if costmap.header.frame_id != "map":
        raise ValueError("Expected a map-frame global costmap")
    meta = costmap.metadata
    q = meta.origin.orientation
    if not (max(abs(q.x), abs(q.y), abs(q.z)) < 1e-5 and abs(abs(q.w)-1.) < 1e-5):
        raise ValueError("Expected an axis-aligned map")
    if route not in ("shortest", "clearance", "corridor"):
        raise ValueError("LAB7_ROUTE must be shortest, clearance or corridor")
    corridor = run_path(str(lab/"exercises/corridor_planner.py")) if route=="corridor" else None
    # The controller plans from the actual TF pose. Keep the surveyed A for
    # the independent start check and for comparison in the saved evidence.
    points = {"A": context["start"] if observation is None else observation["pose"]}
    for i in ((1,) if first_only else (1,2,3)):
        points[f"B{i}"] = settings[1][f"room_{i}"]
        if not first_only:
            points[f"P{i}"] = settings[2][f"room_{i}"]

    def pose(name):
        p = PoseStamped()
        p.header.frame_id = "map"
        p.pose.position.x, p.pose.position.y = map(float, points[name][:2])
        return p

    clearance = {}
    field = bool(os.environ.get("FIELD_SESSION")) and os.environ.get("USE_SIM_TIME") == "false"
    if field or scout:
        from field_map import read_map, check_geometry, station_clearance, occupancy
        source = Path(os.environ["MAP"])
        info,pixels,_ = read_map(source,physical=field)
        check_geometry(meta, info, pixels.shape)
    if scout:
        from scout import view_stops, tour
        from field_review import grid
        if first_only or not corridor:
            raise ValueError("自主选读牌点只用于完整的 corridor 路线")
        points, plan = view_stops(points, occupancy(info,pixels), grid(costmap),
                                  info["origin"],info["resolution"],corridor["half_width"](),locked)
    if field:
        clearance = station_clearance(source, points)
    from functools import lru_cache
    @lru_cache(None)
    def leg(a,b):
        r = dict(start=a, end=b, path=[], error="")
        try:
            blocked = [key for key in (a,b) if not clearance.get(key,True)]
            if blocked:
                if observation is not None and "A" in blocked:
                    raise ValueError("当前定位下的 A 与墙或未知区重叠。先核对实车和定位，保留记录点")
                raise ValueError("、".join(blocked)+" 的带余量车身与墙或未知区重叠。核对现场并补录该点")
            u,v = adapter["poses_to_cells"](costmap, pose(a), pose(b))
            opts = dict(nav2_cost_map=costmap, start_point=u, goal_point=v)
            shortest = base(**opts)
            if not shortest:
                raise ValueError("No connected route")
            alternate, before, after = select(**opts)
            for p in (shortest, alternate):
                adapter["validate_path"](costmap, u, v, p)
            path = alternate if route=="clearance" else shortest
            if corridor:
                path, details = corridor["plan"](**opts)
                if not path:
                    raise ValueError("No corridor path with room to turn. Check the site, map and stops")
                adapter["validate_path"](costmap, u, v, path)
                r.update(**details,shortest_turns=corridor["bends"](shortest))
            r.update(path=path, shortest_steps=len(shortest)-1, clearance_steps=len(alternate)-1,
                     peak_shortest=before, peak_clearance=after)
        except ValueError as error:
            r["error"] = str(error)
        return r
    itinerary = (("A","B1"), ("B1","B2"), ("B2","B3"), ("B3","P1"), ("B3","P2"), ("B3","P3"))
    if scout:
        itinerary = tour(points,meta.resolution,leg,plan,locked,ordered=os.getenv("LAB7_SCOUT")=="123")
    legs = [leg(a,b) for a,b in (itinerary[:1] if first_only else itinerary)]
    report = dict(method=route, points=points, legs=legs, frame="map", resolution_m=meta.resolution,
                  origin=[meta.origin.position.x, meta.origin.position.y],
                  reachable=all(r["path"] for r in legs))
    if scout:
        report["scout"] = plan
    if observation is not None:
        from mission.field_check import start_error
        from mission.node import MissionNode
        from field_review import diagnose, view_yaw
        limits = ((.15,.25) if first_only else
                  (MissionNode.position_tolerance_m, MissionNode.heading_tolerance_rad))
        delta = start_error(context["start"], points["A"], *limits)
        report.update(recorded_start=context["start"], start_error=delta,
                      view_yaw=float(os.environ.get("FIELD_VIEW_YAW",
                                          view_yaw({**points,"A":context["start"]}))),
                      scan_stamps_ns=observation["stamps"])
        diagnose(costmap, report, Path(os.environ["MAP"]), observation["hits"])
        report["ready"] = report["reachable"] and delta["ok"]
    return report


def save_preview(costmap, result, directory, *, reserved=False, observation=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    if not reserved:
        directory.mkdir(parents=True, exist_ok=False)
    elif any(directory.iterdir()):
        raise FileExistsError("Preview destination must be empty")
    (directory/"routes.json").write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
    meta = costmap.metadata
    h, w = meta.size_y, meta.size_x
    costs = np.asarray(costmap.data).reshape(h,w)
    from matplotlib.transforms import Affine2D
    frame, rotation = Affine2D(), 0.
    if observation is not None:
        from field_map import read_map
        from field_review import draw, display_frame
        frame, rotation = display_frame(result["recorded_start"],result["view_yaw"])
        info, pixels, key = read_map(Path(os.environ["MAP"]))
        if result["map_sha256"] != key:
            raise ValueError("地图在预览期间已改变，请重试")
        np.savez_compressed(directory/"snapshot.npz", costs=costs.astype(np.uint8),
                            hits=observation["hits"], **observation.get("history", {}))
    x0, y0 = result["origin"]
    s = result["resolution_m"]
    single = len(result["legs"])==1
    fig, axes = plt.subplots(1,1 if single else 2,figsize=(7.2,6.6) if single else (11,5.6),
                             squeeze=False)
    axes = axes[0]
    for panel, ax in enumerate(axes):
        if observation is not None:
            draw(ax, costmap, result, observation["hits"], pixels, info, frame)
        else:
            ax.imshow(costs, origin="lower", extent=(x0,x0+w*s,y0,y0+h*s), cmap="Greys",
                      vmin=0, vmax=255, interpolation="nearest")
        names = set()
        title = "A to B1   /   check doorway and final heading" if single else ["Read all signs", "Park after B3"][panel]
        scout = result.get("scout")
        if scout:
            order = scout["order"]
            title = ("Read    " + "  →  ".join(order) if not panel
                     else f"Park after {order[-1]}   /   all 3 options")
        legs = result["legs"][panel*3:panel*3+3]
        failed = []
        for r, color in zip(legs, ("#11765A","#1F63BC","#DC6826")):
            names.update((r["start"],r["end"]))
            if r.get("reviewed_path"):
                px,py = zip(*r["reviewed_path"])
                ax.plot((np.asarray(px)+.5)*s+x0, (np.asarray(py)+.5)*s+y0,
                        color="#903680", lw=2, ls="--", transform=frame+ax.transData)
            if r["path"]:
                x,y = zip(*r["path"])
                ax.plot((np.asarray(x)+.5)*s+x0, (np.asarray(y)+.5)*s+y0,
                        color=color, lw=2.3, transform=frame+ax.transData)
            else:
                failed.append(r["start"]+"-"+r["end"])
        if failed:
            title += "  |  Check " + ", ".join(failed)
        for name in sorted(names):
            x,y = frame.transform(result["points"][name][:2])
            live = name=="A" and observation is not None
            ink = "#0463df" if live else "#132D44"
            if len(result["points"][name])>=3:
                angle=result["points"][name][2]+rotation
                ax.arrow(x,y,.19*np.cos(angle),.19*np.sin(angle),color=ink if live else "#98422a",
                         width=.012,head_width=.075,zorder=3)
            if name in result.get("blocked_stations",[]):
                ax.scatter(x, y, c="#ba0d2c", s=180, marker="X", edgecolors="white", zorder=4)
            else:
                ax.scatter(x, y, c=ink, s=44, edgecolors="white", zorder=4)
            label = "A live" if live else name
            offset, align = ((6,-13) if live else (6,6)), "left"
            if scout and name in scout["order"] and not panel:
                ox,oy = frame.transform(scout["original"][name][:2])
                ax.scatter(ox,oy,facecolors="white",edgecolors="#863822",s=36,marker="D",zorder=4)
                cm = scout["setback_cm"][name]
                label = name + (f"  −{cm} cm" if cm else "")
                offset,align = {"B1":((-4,-18),"right"), "B2":((0,-23),"center"),
                                "B3":((6,-17),"left")}[name]
            ax.annotate(label, (x,y), offset, ha=align,
                        textcoords="offset points", color=ink, zorder=5,
                        bbox={"fc":"white","ec":"none","alpha":.88,"pad":1.5})
        ax.set(title=title, xlabel="map x (m)", ylabel="map y (m)")
        coords = list(result["points"].values()) + [
            (x0+(i+.5)*s,y0+(j+.5)*s) for leg in result["legs"] for i,j in leg["path"]]
        if observation is not None:
            xy = frame.transform([p[:2] for p in coords+[result["recorded_start"]]])
            ax.set(xlabel="Right from saved A (m)", ylabel="Up from saved A (m)",
                   xlim=(xy[:,0].min()-.64,xy[:,0].max()+.64),
                   ylim=(xy[:,1].min()-.55,xy[:,1].max()+.61), facecolor="#8494a3")
            ax.set_aspect("equal")
        else:
            ax.set_xlim(max(x0,min(x[0] for x in coords)-.68),min(x0+w*s,max(x[0] for x in coords)+.68))
            ax.set_ylim(max(y0,min(x[1] for x in coords)-.68),min(y0+h*s,max(x[1] for x in coords)+.68))
    if observation is not None:
        d = result["start_error"]
        flag = "PREVIEW" if result["ready"] else "STOP"
        if result.get("recheck"):
            flag = "RECHECK / STOP"
        if any(leg.get("reviewed_path") for leg in result["legs"]):
            flag += "   |   dashed: reviewed path"
        if "watch" in result:
            flag += "  "+"/".join("ok" if item["solved"] else "x" for item in result["watch"]["samples"])
        fig.suptitle(f"{flag}    {result['robot']}   /   {result['method']} A*   /   "
                     f"A offset {d['distance_m']*100:.1f} cm    {np.degrees(d['yaw_rad']):+.1f}°")
        scan_legend = "cyan: lidar" if len(observation["hits"]) else "costmap only"
        extra = "    |    diamond: original view" if result.get("scout") else ""
        fig.text(.5,.016,f"+ saved A    |    A live    |    {scan_legend}    |    red: extra marks    |    amber: blocked margin"+extra,
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0,.065,1,1))
    else:
        fig.suptitle(f"{result['mode']}  /  {result['method']} A*   /   one costmap snapshot, no dispatch")
        fig.tight_layout()
    fig.savefig(directory/"routes.png", dpi=155)
    plt.close(fig)


def main():
    from mission.node import active_mission
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--use-sim-time", choices=("true", "false"), required=True)
    parser.add_argument("--preview", action="store_true", help="read the live global costmap, no motion")
    args = parser.parse_args()
    try:
        settings, context = active_mission(sim=args.use_sim_time == "true", robot=os.environ.get("ROBOT_NAME"))
        target, views, goals, _, _ = settings
        if context["survey"]:
            print("Survey", context["survey"].get("session"), "start", context["start"])
        if args.preview:
            robot = os.environ["ROBOT_NAME"]
            observation = {} if os.environ.get("FIELD_SESSION") and args.use_sim_time=="false" else None
            requested = os.environ.get("LAB7_ROUTE", "shortest")
            scout = os.getenv("LAB7_SCOUT") in ("1","123")
            watching = os.getenv("FIELD_WATCH") == "1"
            if watching:
                from route_watch import live
                costmap, result, observation = live(robot,settings,context,requested,scout=scout)
                actual = requested  # verified on every sample
            else:
                costmap, actual = get_snapshot(robot, observation=observation)
            if os.environ.get("FIELD_SESSION"):
                if not actual:
                    raise RuntimeError("未收到 Nav2 规划器配置。查看 E 的 nav 是否启动完成，再重新预览")
                if requested!=actual:
                    raise RuntimeError(f"当前 Nav2 规划器为 {actual}，本场要求 {requested}。请核对 E 的 nav 终端")
            if actual and requested != actual:
                print(f"NOTE: preview terminal requested {requested}. Active Nav2 uses {actual}.")
            if not actual:
                print("WARNING: active method unknown. Match the selected preview with your Nav2 log.")
            if not watching:
                result = preview(costmap, settings, context, actual or requested, observation=observation,
                                 scout=scout)
            if "scout" in result:
                from scout import describe
                print("\n".join(describe(result["scout"])), flush=True)
            result.update(active_method=actual, requested_method=requested)
            print("Active Nav2 planner:", actual or "unverified")
            mode = "SIM" if args.use_sim_time == "true" else "REAL"
            tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            out = Path("logs/previews") / f"{mode}_{tag}"
            result.update(mode=mode, robot=robot, target=target, survey=context["survey"])
            for r in result["legs"]:
                label = f"{r['start']} -> {r['end']}"
                if r["error"]:
                    print(f"{label}: STOP - {r['error']}")
                elif actual=="corridor" or (not actual and requested=="corridor"):
                    print(f"{label}: {r['style']} · {len(r['path'])-1} 格 · 规划拐点 {r['turns']} 个")
                else:
                    print(f"{label}: shortest / clearance steps {r['shortest_steps']} / {r['clearance_steps']}, "
                          f"peak costs {r['peak_shortest']} / {r['peak_clearance']}")
            save_preview(costmap, result, out, observation=observation)
            print("Review", out/"routes.png", "- snapshot only. No robot commands sent.")
            if observation is not None:
                from field_review import advice
                print("\n".join(advice(result)), flush=True)
                if not result["ready"]:
                    raise SystemExit("STOP · 本次未发车，已保存本轮代价图和雷达快照。")
            if not result["reachable"]:
                parser.error("Check the blocked leg(s) before running the mission")
    except (OSError, ValueError, KeyError, yaml.YAMLError, RuntimeError) as error:
        raise SystemExit(f"STOP · {error}") from None
    print(f"PASS: target {target} with {len(views)} viewing and {len(goals)} parking poses")


if __name__ == "__main__":
    main()
