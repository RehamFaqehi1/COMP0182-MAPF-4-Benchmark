"""Lab 9 M3. Preview and supervise a single A -> B1 without inventing six other stops.

Run via make preview-b1 and make drive-b1. A matching camera read is mandatory.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import os
import re
import sys
import time

import yaml

from field_map import check_geometry, is_reference, read_map, square_margin, wait_map
from field_notes import LAB, STOPS, room_reference

REFERENCE_A = [.236, -.035, 2.907]
REFERENCE_B1 = [-1.124, 2.017, 3.050]


def position(folder, name, expected):
    files = sorted(folder.glob(f"{name}_*.json"))
    if not files and name in STOPS[1:]:
        rooms, _ = room_reference(folder, expected)
        if name in rooms:
            return rooms[name]
    if not files:
        raise ValueError(f"先在 {name} 停稳后采点。缺少 AT={name}")
    data=json.loads(files[-1].read_text())
    if not data.get("success") or data.get("station") != name or any(
            data.get(k)!=v for k,v in expected.items()):
        raise ValueError(f"{name} 没有通过本轮检查，原地核对或重新采这个点")
    pose=data["pose"]
    if not isinstance(pose,list) or len(pose)!=3 or any(type(n) not in (float,int) or not math.isfinite(n)
                                                       for n in pose):
        raise ValueError("Invalid map pose")
    return pose


def read_targets(session, use_reference, sim):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,50}",session):
        raise ValueError("Invalid SESSION")
    mode="SIM" if sim else "REAL"
    if os.environ.get("ROS_LOCALHOST_ONLY")!=("1" if sim else "0"):
        raise ValueError("Check clock and network mode")
    robot=os.environ["ROBOT_NAME"]
    path=Path(os.environ["MAP"])
    info,pixels,key=read_map(path)
    selected=dict(mode=mode,robot=robot,domain=os.environ["ROS_DOMAIN_ID"],map_sha256=key)
    folder=LAB/"logs/poses"/f"{mode}_{session}"
    a=position(folder,"A",selected)
    if use_reference:
        if (not is_reference(path) or math.dist(a[:2],REFERENCE_A[:2])>.13
                or abs(math.remainder(a[2]-REFERENCE_A[2],2*math.pi))>.35):
            raise ValueError("参考 B1 只适用于原 Lab 9 图和经核准的 A1 起点。换图后现场采 A 和 B1")
        b=REFERENCE_B1
    else:
        b=position(folder,"B1",selected)
    if math.dist(a[:2], b[:2]) < .3:
        raise ValueError("A and B1 are too close. Review the two captures")
    tuning=yaml.safe_load((LAB/"config/nav_tuning.yaml").read_text())
    half=tuning["body_radius_m"]+tuning["body_clearance_m"]
    for name,pose in [("A",a),("B1",b)]:
        if square_margin(info,pixels,pose,half)<=0:
            raise ValueError(f"{name} 的带余量车身与图中障碍或未知区域重叠，请复核重新采点")
    camera=LAB/("config/static/sim_task.yaml" if sim else "config/real_mission.yaml")
    cfg=yaml.safe_load(camera.read_text())
    labels={int(k):v for k,v in cfg["marker_id_to_fruit"].items()}
    data=dict(**selected,session=session,start=a,goal=b,reference=use_reference,
              speed=float(os.environ.get("REAL_SPEED",".12")),route=os.environ["LAB7_ROUTE"],
              angled=os.environ.get("LAB7_ANGLED_CORRIDOR","0"),camera=camera.read_text())
    return data,labels


def plan(data, observation=None):
    from check_mission_config import get_snapshot, preview
    costmap,actual = get_snapshot(data["robot"], observation=observation)
    if not actual:
        raise RuntimeError("未收到 Nav2 规划器配置。查看 E 的 nav 是否启动完成，再重新预览")
    if actual != data["route"]:
        raise RuntimeError(f"当前 Nav2 规划器为 {actual}，应为 {data['route']}。确认开对了导航终端")
    info,pixels,_=read_map(Path(os.environ["MAP"]))
    check_geometry(costmap.metadata,info,pixels.shape)
    if data["mode"]!="SIM" and observation is None:
        import rclpy
        rclpy.init(args=[])
        node=rclpy.create_node("field_reference_check")
        try:
            wait_map(node,Path(os.environ["MAP"]))
        finally:
            node.destroy_node()
            rclpy.try_shutdown()
    result=preview(costmap,(None,{"room_1":data["goal"]}),data,actual,first_only=True,
                   observation=observation)
    result.update(mode=data["mode"],session=data["session"],robot=data["robot"],
                  domain=data.get("domain"),map_sha256=data["map_sha256"])
    if data["mode"] == "SIM" and os.getenv("LAB7_SIM_REVIEW") == "1":
        from check_mission_config import check_sim_route, sim_review
        check_sim_route(sim_review(data["robot"]), result)
    return costmap,result


def review(data,out):
    from check_mission_config import save_preview
    observation = {} if data["mode"]=="REAL" else None
    if os.getenv("FIELD_WATCH")=="1":
        from route_watch import live
        grid,report,observation=live(data["robot"],(None,{"room_1":data["goal"]}),
                                     data,data["route"],first_only=True)
        if report["map_sha256"] != data["map_sha256"]:
            raise RuntimeError("采点后地图改变，保持停车")
        report.update(mode=data["mode"],session=data["session"],robot=data["robot"],domain=data["domain"])
    else:
        grid,report=plan(data, observation)
    save_preview(grid,report,out,reserved=True,observation=observation)
    if observation is not None:
        from field_review import advice
        print("\n".join(advice(report)), flush=True)
        if not report["start_error"]["ok"]:
            raise RuntimeError("起点未通过。没有发车")
    print("请打开路线图",out/"routes.png",flush=True)
    leg=report["legs"][0]
    if not report["reachable"]:
        raise RuntimeError(f"A → B1，{leg['error']}。保持停车并检查门口或改用经许可的手动采点")
    if not report.get("ready",True):
        raise RuntimeError("A → B1 缺少连续稳定预览。未发目标")
    print(f"PASS: A → B1 预览 {len(leg['path'])-1} 步，规划器 {data['route']}，终点 {data['goal']}。未发目标")
    (out/"ticket.json").write_text(json.dumps(dict(data=data,at=time.time()),indent=2))


def match_ticket(data,out):
    ticket=json.loads((out/"ticket.json").read_text())
    if (ticket["data"]!=data or not 0<=time.time()-ticket["at"]<=300
            or (out/"attempt.json").exists()):
        raise ValueError("已试过、参数改变或已超过五分钟。先核对现场并重新预览")


def drive(data, labels, out):
    """Re-use the mission's exact cancellation, feedback, standstill and sign checks."""
    import rclpy
    from rclpy.action import ActionClient
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.signals import SignalHandlerOptions
    from tf2_ros import Buffer, TransformListener
    from nav2_msgs.action import NavigateToPose
    from action_msgs.srv import CancelGoal
    from mission.autonomous_search import load_exercise
    from mission.field_check import FieldCheck
    from mission.marker_reader import MarkerReader

    match_ticket(data,out)
    observation = {} if data["mode"]=="REAL" else None
    grid,snap=plan(data,observation)
    if not snap.get("ready",snap["reachable"]):
        if data["mode"]=="REAL":
            from field_review import advice
            print("\n".join(advice(snap)), flush=True)
            from check_mission_config import failed_recheck
            failed_recheck(out,grid,snap,observation)
        raise RuntimeError("新的起点或通路检查未通过。没有发车")
    old=json.loads((out/"routes.json").read_text())
    # Refuse a materially different route, even though the destination is unchanged.
    from route_watch import recheck_view
    recheck_view(old,snap)
    if not snap.get("ready",snap["reachable"]):
        if observation is not None:
            from check_mission_config import failed_recheck
            failed_recheck(out,grid,snap,observation)
        raise RuntimeError(snap["reason"]+"。请重新预览并确认现场")

    class FirstGoal(load_exercise()):
        goal_timeout_s=160.
        position_tolerance_m=.15
        heading_tolerance_rad=.25
        def __init__(self):
            Node.__init__(self,"single_b1_check",parameter_overrides=[
                Parameter("use_sim_time",value=data["mode"]=="SIM")])
            self.action=ActionClient(self,NavigateToPose,"/navigate_to_pose")
            self.cancel_client=self.create_client(CancelGoal,"/navigate_to_pose/_action/cancel_goal")
            self.base_frame=data["robot"]+"/base_footprint"
            self.tf_buffer=Buffer()
            self.tf_listener=TransformListener(self.tf_buffer,self)
            self.marker_reader=MarkerReader(self,data["robot"],expected=labels)
            self.field=FieldCheck(self)
            if data["mode"]=="REAL" or os.getenv("LAB7_ARENA_SIM") == "1":
                self.field.watch_resets()

    import signal
    signal.signal(signal.SIGINT, signal.default_int_handler)
    rclpy.init(args=[],signal_handler_options=SignalHandlerOptions.NO)
    node=FirstGoal()
    field=node.field
    match_ticket(data,out)
    log=out/"attempt.json"
    with log.open("x") as f:
        json.dump(dict(success=False,reason="started",robot=data["robot"]),f)
    field.file=log
    field.started=time.monotonic()
    field.data=dict(mode=data["mode"],robot=data["robot"],session=data["session"],domain=data.get("domain"),
                    planner_route=data["route"],success=False,reason="interrupted",signs=[],
                    arrivals=[],track=[],map_sha256=data["map_sha256"],start_pose=data["start"],
                    requested_B1=data["goal"],started_utc=datetime.now(timezone.utc).isoformat())
    chosen,reason=None,"interrupted"
    try:
        field.save()
        wait_map(node,Path(os.environ["MAP"]))
        node.marker_reader.wait_for_camera(10.)
        field.await_still()
        field.verify_start(data["start"])
        print("已核对地图、位姿、里程计、雷达和相机。只发送一次 B1 目标。",flush=True)
        node.navigate_to(data["goal"])
        node.marker_reader.monitor=lambda:field.check(data["goal"])
        sign=node.marker_reader.read_marker()
        if not sign:
            raise RuntimeError("已到 B1 但未读到三帧一致标记。停住并核对相机与朝向")
        field.check(data["goal"])
        field.sign("B1",sign[0],sign[1],node.marker_reader.stamps)
        chosen,reason="B1",""
        print(f"PASS: B1 已到达，ID {sign[0]}，{sign[1]}，三帧时间戳 {node.marker_reader.stamps}")
    except Exception as exc:
        reason=str(exc)
        raise
    finally:
        if chosen is None and field.data.get("goal_reply")=="accepted" and "stop_observed" not in field.data:
            node.observe_stop()
        field.finish(chosen,reason)
        node.destroy_node()
        rclpy.try_shutdown()
        print("本次证据",log)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["preview","drive"])
    p.add_argument("--session",required=True)
    p.add_argument("--reference",action="store_true",help="use the Lab 9 B1 on the verified scan only")
    args=p.parse_args()
    if os.environ.get("USE_SIM_TIME") not in ("true","false"):
        p.error("Set simulation or physical mode explicitly")
    sim=os.environ["USE_SIM_TIME"]=="true"
    data,labels=read_targets(args.session,args.reference,sim)
    base=LAB/"logs/first_leg"/(data["mode"]+"_"+args.session)
    if args.action=="preview":
        out=base/datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True,exist_ok=False)
        review(data,out)
    else:
        previews=sorted(d for d in base.glob("*") if d.is_dir())
        if not previews or not (previews[-1]/"ticket.json").exists():
            p.error("先预览同一车同一起点的 B1 路线，最新一次必须通过")
        if os.environ.get("B1_REVIEW") and previews[-1].name!=os.environ["B1_REVIEW"]:
            p.error("确认时 B1 预览已更换，请重新核对")
        drive(data,labels,previews[-1])


if __name__=="__main__":
    try:
        main()
    except (ValueError,RuntimeError,OSError,KeyError,yaml.YAMLError,KeyboardInterrupt) as exc:
        print(f"STOP: {exc or 'interrupted'}。如已发车，请按现场停机流程确认车已停稳。",file=sys.stderr)
        raise SystemExit(1)
