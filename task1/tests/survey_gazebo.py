"""A1 -> B1 rehearsal only. Extrude occupied pixels from the course scan in Gazebo.
The board is synthetic. All copies live under a fresh temporary directory; no driver calls.
From 7 after sourcing ROS and ros2_ws/install/setup.bash: python3 tests/survey_gazebo.py --run demo01
"""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import yaml
from mission_gazebo import LAB, NAME, read_log, stop_processes

REFERENCE = "bc4ca003b9143412f8b72be5707cac7aae352cbf044f4f19086571d60dc0187b"
A1 = [.236, -.035, 2.907]
B1 = [-1.124, 2.017, 3.050]
OUTSIDE = [-1.145, 1.22, 1.57079633]


def stage(root, speed, lookahead, refinement, local, outside=False):
    path = LAB.parent / "task2/maps/physical_arena.yaml"
    meta = yaml.safe_load(path.read_bytes())
    image = path.parent / meta["image"]
    if hashlib.sha256(path.read_bytes()+b"\0"+image.read_bytes()).hexdigest() != REFERENCE:
        raise ValueError("This fixture requires the original Lab 9 map")
    pixels = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)[::-1]
    occupied = ((255-pixels)/255 > meta["occupied_thresh"])
    x0, y0, _ = meta["origin"]
    step = meta["resolution"]
    tree = ET.parse(LAB / "worlds/arena.world")
    world = tree.getroot().find("world")
    for model in list(world.findall("model")):
        if model.get("name") != "ground_plane":
            world.remove(model)
    walls = ET.SubElement(world, "model", name="survey_cells")
    ET.SubElement(walls, "static").text = "true"
    link = ET.SubElement(walls, "link", name="walls")
    count = 0
    for j,row in enumerate(occupied):
        # Each occupied run is one collidable strip, preserving the scan's ragged edges.
        for filled, it in itertools.groupby(range(len(row)), key=lambda i: row[i]):
            if not filled:
                continue
            k = list(it)
            x, y = x0 + step * (k[0]+len(k)/2), y0 + step*(j+.5)
            for kind in ["collision","visual"]:
                obj = ET.SubElement(link, kind, name=f"{kind}_{count}")
                ET.SubElement(obj,"pose").text = f"{x} {y} 0.15 0 0 0"
                dim = ET.SubElement(ET.SubElement(obj,"geometry"),"box")
                ET.SubElement(dim,"size").text = f"{step*len(k)} {step} 0.30"
                if kind == "visual":
                    ET.SubElement(ET.SubElement(obj,"material"),"diffuse").text = ".2 .26 .28 1"
            count += 1
    plugin = ET.SubElement(world, "plugin", name="audit_state", filename="libgazebo_ros_state.so")
    ET.SubElement(plugin, "update_rate").text = "10"
    ET.SubElement(ET.SubElement(plugin, "ros"), "namespace").text = "/audit"
    for folder in ["scripts","models","packages","exercises","ros2_ws"]:
        (root/folder).symlink_to((LAB/folder).resolve(), target_is_directory=True)
    for folder in ["config", "launch"]:
        shutil.copytree(LAB/folder, root/folder, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(LAB/"Makefile",root/"Makefile")
    (root/"worlds").mkdir()
    tree.write(root/"worlds/arena.world", encoding="utf-8")
    (root/"maps").mkdir()
    for f in (image,path):
        shutil.copyfile(f,root/"maps"/f.name)
    if refinement > 1:
        enlarged = cv2.resize(pixels[::-1],None,fx=refinement,fy=refinement,interpolation=cv2.INTER_NEAREST)
        if not cv2.imwrite(str(root/"maps"/image.name),enlarged):
            raise IOError("Cannot save refined rehearsal map")
        meta["resolution"] = step / refinement
        (root/"maps"/path.name).write_text(yaml.safe_dump(meta))
    (root/"config/static/arena.json").write_text(json.dumps(
        dict(world_from_arena=dict(translation_m=[0,0,0], yaw_rad=0))))
    t = root/"config/static/sim_task.yaml"
    cfg = yaml.safe_load(t.read_text())
    cfg["start"]["pose_arena"] = A1
    cfg["markers"]["placements"] = dict(B1=dict(id=7,position_arena_m=[-1.66,2.06,.16],
                                                  facing_yaw_arena_rad=-.09))
    if outside:
        # A different, explicitly synthetic sign placement for the line-of-sight drill.
        cfg["markers"]["placements"]["B1"].update(position_arena_m=[-1.145,2.27,.16],
                                                   facing_yaw_arena_rad=-1.57079633)
    t.write_text(yaml.safe_dump(cfg))
    m = root/"config/sim_mission.yaml"
    demo = yaml.safe_load(m.read_text())
    demo["start_pose"] = A1
    demo["rooms"]["room_1"]["view_pose"] = OUTSIDE if outside else B1
    demo["rooms"]["room_1"]["goal_pose"] = [-1.124,1.2,0.]
    m.write_text(yaml.safe_dump(demo))
    config = root/"config/nav_tuning.yaml"
    tuning = yaml.safe_load(config.read_text())
    tuning.update(max_speed_mps=speed, path_lookahead_m=lookahead)
    config.write_text(yaml.safe_dump(tuning))
    local_config = root/"config/static/nav2.yaml"
    if local:
        row="      resolution: $(var local_resolution_m)"
        assert local_config.read_text().count(row)==1
        local_config.write_text(local_config.read_text().replace(row, f"      resolution: {local}"))
    return count


def drive(out):
    if (os.environ.get("ROS_LOCALHOST_ONLY")!="1" or os.environ.get("USE_SIM_TIME")!="true"
            or os.environ.get("ROBOT_NAME")!=NAME or os.environ.get("ROS_DOMAIN_ID") not in {"78","79"}):
        raise RuntimeError("Local fixture only")
    import rclpy
    sys.path.insert(0, str(LAB / "scripts"))
    from check_mission_config import get_snapshot
    costmap,method = get_snapshot(NAME)
    meta = costmap.metadata
    np.save(out/"before.npy", np.frombuffer(bytes(costmap.data),dtype=np.uint8).reshape(meta.size_y,meta.size_x))
    print("snapshot", method, meta.origin.position,meta.resolution,flush=True)
    from gazebo_msgs.msg import ModelStates
    from mission.autonomous_search import load_exercise
    from rclpy.qos import qos_profile_sensor_data
    from nav_msgs.msg import Path as PathMsg
    rclpy.init(args=["--ros-args","-p",f"robot_name:={NAME}", "-p","use_sim_time:=true"])
    node = load_exercise()()
    truth, plans = [], []

    def record(m):
        if NAME in m.name:
            p = m.pose[m.name.index(NAME)].position
            truth.append([round(time.monotonic()-t0,3),round(p.x,4),round(p.y,4)])

    def plan(m):
        if m.poses:
            plans.append([[round(p.pose.position.x,4),round(p.pose.position.y,4)] for p in m.poses])

    node.create_subscription(ModelStates, "/audit/model_states", record, qos_profile_sensor_data)
    node.create_subscription(PathMsg, "/plan", plan, qos_profile_sensor_data)
    node.goal_timeout_s = 125.
    chosen, reason, t0 = None, "stopped", time.monotonic()
    try:
        node.marker_reader.wait_for_camera(12.)
        node.field.start()
        node.field.verify_start(A1)
        node.navigate_to(B1)
        node.marker_reader.monitor = lambda: node.field.check(B1)
        sign = node.marker_reader.read_marker()
        if not sign:
            raise RuntimeError("Not able to read B1")
        node.field.sign("B1", *sign[:2], node.marker_reader.stamps)
        if sign[:2] != (7,"banana"):
            raise RuntimeError("Incorrect simulated sign")
        chosen, reason = "B1", ""
        print("PASS: B1, 3 fresh images", flush=True)
    except Exception as exc:
        reason = str(exc)
        raise
    finally:
        node.field.finish(chosen,reason)
        (out/"evidence.json").write_text(json.dumps(dict(**node.field.data,ground_truth=truth,
            paths=plans,fixture="SIM: Lab 9 raster extrusion, synthetic marker"),indent=1))
        node.destroy_node()
        rclpy.try_shutdown()


def main(args):
    if not re.fullmatch("[A-Za-z0-9_-]+",args.run) or os.environ.get("ROS_DISTRO")!="humble":
        raise ValueError("Use a new run name and source ROS 2 Humble")
    out = LAB/"logs/scan_bench"/args.run
    out.mkdir(exist_ok=False,parents=True)
    env = dict(os.environ, ROS_DOMAIN_ID=str(args.domain), ROS_LOCALHOST_ONLY="1", USE_SIM_TIME="true",
               ROBOT_NAME=NAME, LAB7_ROUTE=args.route, GAZEBO_MASTER_URI=f"http://127.0.0.1:{15200+args.domain}",
               GAZEBO_IP="127.0.0.1", GAZEBO_MODEL_DATABASE_URI="", PYTHONUNBUFFERED="1")
    for key in ["MAKEFLAGS","MFLAGS","MAKEOVERRIDES","MAKEFILES","MISSION_DIR","ROS_DISCOVERY_SERVER"]:
        env.pop(key,None)
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1",15200+args.domain)) == 0:
            raise RuntimeError("Gazebo port occupied")
    with tempfile.TemporaryDirectory(prefix="scan_rehearsal_") as tmp:
        root = Path(tmp)
        env["ROS_LOG_DIR"] = str(root/"ros")
        n = stage(root,args.speed,args.lookahead,args.refine,args.local,args.outside)
        if args.guard_grey:
            sys.path.insert(0,str(LAB/"scripts"))
            from field_map import preserve_unknown
            print("Grey cells retained",preserve_unknown(root/"maps/physical_arena.yaml"),flush=True)
        if args.dense:
            file=root/"config/amcl_tuning.yaml"
            settings=yaml.safe_load(file.read_text())
            settings.update(amcl_min_particles=900,amcl_max_particles=2700,amcl_scan_beams=240,
                            amcl_update_distance_m=.025,amcl_update_angle_rad=.035)
            file.write_text(yaml.safe_dump(settings))
        meta = dict(mode="SIM",scan=REFERENCE,collision_strips=n,**vars(args))
        (out/"setup.json").write_text(json.dumps(meta,indent=2))
        print(out, meta, flush=True)
        live = []
        base = ["make","ENV_FILE=/dev/null","USE_SIM_TIME=true","ROS_LOCALHOST_ONLY=1",
                f"ROBOT_NAME={NAME}",f"ROS_DOMAIN_ID={args.domain}","MAP=maps/physical_arena.yaml",
                f"LAB7_ROUTE={args.route}","CAMERA_TOPIC="]

        def start(tag,argv,until=None):
            log = out/(tag+".log")
            with log.open("x") as file:
                proc = subprocess.Popen(argv,cwd=root,env=env,stdout=file,stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL,start_new_session=True)
            live.append(proc)
            if until:
                deadline=time.monotonic()+80
                while until not in read_log(log):
                    if proc.poll() is not None or time.monotonic()>deadline:
                        raise RuntimeError(read_log(log)[-800:])
                    time.sleep(.3)
            print(tag,flush=True)
            return proc
        try:
            start("gazebo",["ros2","launch","./launch/sim.launch.py",f"robot_name:={NAME}",
                            "gui:=false","camera_transport:=raw"],f"Subscribed to [/{NAME}/cmd_vel]")
            start("vision",["bash","scripts/python.sh","scripts/aruco.py","--robot-name", NAME,
                            "--use-sim-time","true","--task-config",str(root/"config/static/sim_task.yaml")],"Reading /")
            start("localise",[*base,"localise"],"Managed nodes are active")
            start("nav",[*base,"nav"],"Managed nodes are active")
            if args.flow:
                extra = ["SESSION=bench_"+args.run,"B1_SOURCE=measured" if args.outside else "B1_SOURCE=reference",
                         f"REAL_SPEED={args.speed}"]
                for tag,command in (("note",["note","AT=A"]),("preview",["preview-b1"]),
                                    ("first",["drive-b1"])):
                    code=start(tag,[*base,*extra,*command]).wait(timeout=215)
                    print(read_log(out/(tag+".log"))[-650:],flush=True)
                    if code:
                        break
                    if tag=="note" and args.outside:
                        # Never use measured REAL records for a simulator fixture.
                        notes = LAB/"logs/poses"/("SIM_bench_"+args.run)
                        note = json.loads(sorted(notes.glob("A_*.json"))[-1].read_text())
                        assert note["mode"]=="SIM" and note["robot"]==NAME and note["success"]
                        fixture = {k:note[k] for k in ("mode","robot","domain","map_sha256")}
                        fixture.update(station="B1", pose=OUTSIDE, success=True, fixture="synthetic goal only")
                        with (notes/"B1_fixture.json").open("x") as f:
                            json.dump(fixture,f)
                return code
            code=start("first", [sys.executable, str(Path(__file__).resolve()),"--drive",str(out)]).wait(timeout=170)
            print(read_log(out/"first.log")[-520:],flush=True)
            return code
        finally:
            for proc in reversed(live):
                stop_processes(proc)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run")
    parser.add_argument("--route", choices=["clearance","shortest","corridor"],default="clearance")
    parser.add_argument("--speed",type=float,default=.10)
    parser.add_argument("--refine",type=int, choices=range(1,7),default=1)
    parser.add_argument("--local",type=float,help="optional test-only local grid override")
    parser.add_argument("--dense",action="store_true",help="test-only denser AMCL updates")
    parser.add_argument("--guard-grey",action="store_true",help="use field.py's conservative session copy")
    parser.add_argument("--lookahead",type=float,default=.30)
    parser.add_argument("--domain",type=int,choices=[78,79],default=78)
    parser.add_argument("--drive",help=argparse.SUPPRESS)
    parser.add_argument("--flow",action="store_true",help="exercise note, preview-b1 and drive-b1 through make")
    parser.add_argument("--outside",action="store_true",help="SIM only: alternate marker visible from a standoff pose")
    args=parser.parse_args()
    if args.outside and not args.flow:
        parser.error("--outside requires --flow")
    if args.drive:
        drive(Path(args.drive))
    else:
        raise SystemExit(main(args))
