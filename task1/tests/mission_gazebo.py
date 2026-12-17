"""Run the Lab 7 mission on the course's raw Gazebo camera in an isolated domain.

Run from Lab 7 after sourcing Humble and building the mission overlay. Only
the generated test task changes. SIM and REAL configuration files are read-only.
"""

import argparse
import errno
import json
import os
import re
from pathlib import Path
import signal
import socket
import shutil
import tempfile
import subprocess
import sys
import time

import yaml

LAB = Path(__file__).resolve().parents[1]
NAME = "tb_practice"


def read_log(file):
    # A concurrently written /mnt/f file can briefly return ENODATA in WSL.
    for attempt in range(5):
        try:
            return file.read_text(errors="replace")
        except OSError as exc:
            if exc.errno != errno.ENODATA or attempt == 4:
                raise
            time.sleep(.10)


def stop_processes(proc):
    # A launcher can quit before a stuck child. Own only this private session.
    for sig, seconds in ((signal.SIGINT, 12), (signal.SIGTERM, 4), (signal.SIGKILL, 2)):
        try:
            os.killpg(proc.pid, sig)
            until = time.monotonic()+seconds
            while time.monotonic() < until:
                proc.poll()
                os.killpg(proc.pid, 0)
                time.sleep(.1)
        except ProcessLookupError:
            break
    proc.poll()


def matrix(name, route, scout=False):
    if not re.fullmatch("[A-Za-z0-9_-]+", name):
        raise ValueError("Give the matrix a new short name")
    task = yaml.safe_load((LAB/"config/static/sim_task.yaml").read_text())
    fruits = sorted(set(task["marker_id_to_fruit"].values()))
    if len(fruits) != 3:
        raise ValueError("This fixture expects three distinct fruits")
    cases = []
    for i, order in enumerate(("123", "321", "231", "132", "312", "213")):
        for target in fruits[i % 3:] + fruits[:i % 3]:
            cases.append(["--order", order, "--target", target])
    cases.append(["--drop-vision", "--target", fruits[0]])
    for case in cases:
        case.extend(["--route", route])
        if scout:
            case.append("--scout")
    root = LAB/"logs"/name
    root.mkdir(parents=True, exist_ok=False)
    (root/"manifest.json").write_text(json.dumps(cases, indent=2)+"\n")
    bad = 0
    for n, args in enumerate(cases, 1):
        trial = f"{name}/run_{n:02d}"
        print(f"Case {n}/{len(cases)}", *args, flush=True)
        rc = subprocess.call([sys.executable, __file__, *args, "--trial", trial])
        if rc:
            bad += 1
        if not (LAB/"logs"/trial/"test_task.yaml").exists():
            raise RuntimeError("SIM unavailable. Check the recorded setup failure before continuing.")
    print(bad, "unexpected outcomes, including startup failures")
    return int(bad > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    signs = parser.add_mutually_exclusive_group()
    signs.add_argument("--swap-signs", action="store_true", help="exchange signs in rooms 1 and 2")
    signs.add_argument("--rotate-signs", action="store_true", help="move sign 2 to room 3, 3 to 1 and 1 to 2")
    signs.add_argument("--order", choices=("123", "132", "213", "231", "312", "321"),
                       help="permute the original three signs, e.g. 231 puts B2 in room 1")
    parser.add_argument("--target", help="override the fruit only in this test's private directory")
    parser.add_argument("--drop-vision", action="store_true", help="stop the detector after room 1")
    parser.add_argument("--check-note", action="store_true", help="exercise read-only pose capture and costmap preview before motion")
    parser.add_argument("--scout", action="store_true", help="compare all visit orders and turning room (corridor)")
    parser.add_argument("--matrix", help="new name under logs/ for 18 layout/fruit cases and 1 vision interruption")
    parser.add_argument("--video", action="store_true",
                        help="record the SIM detector stream in the new run folder (one --target trial)")
    parser.add_argument("--trial", help=argparse.SUPPRESS)
    parser.add_argument("--route", choices=("shortest", "clearance", "corridor"), default="shortest",
                        help="choose the course planner or the bounded detour experiment")
    args = parser.parse_args()
    if os.environ.get("ROS_DISTRO") != "humble":
        parser.error("source /opt/ros/humble/setup.bash first")
    if args.scout and args.route != "corridor":
        parser.error("--scout needs --route corridor")
    if args.video and (not args.target or args.matrix or args.drop_vision):
        parser.error("--video needs one --target run with a live camera")
    if args.matrix:
        if any((args.order, args.drop_vision, args.check_note, args.target, args.swap_signs, args.rotate_signs, args.trial)):
            parser.error("--matrix defines all scenarios and is used alone")
        return matrix(args.matrix, args.route, args.scout)
    if args.trial and not re.fullmatch(r"[A-Za-z0-9_-]+/run_[0-9]{2}", args.trial):
        parser.error("Invalid matrix directory")
    domain, port = (86, 15206) if args.route == "clearance" else (84, 15204)
    if args.video:
        domain, port = 88, 15208
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            parser.error("SIM port occupied")
    out = LAB / "logs" / (args.trial or "sim_" + time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=False)
    print("SIM logs", out, flush=True)
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain), ROS_LOCALHOST_ONLY="1", USE_SIM_TIME="true",
               LAB7_ROUTE=args.route, GAZEBO_MASTER_URI=f"http://127.0.0.1:{port}", GAZEBO_IP="127.0.0.1",
               GAZEBO_MODEL_DATABASE_URI="", PYTHONUNBUFFERED="1", ROS_LOG_DIR=str(out/"ros"))
    for key in ("MAKEFLAGS", "MAKEOVERRIDES", "MFLAGS", "GNUMAKEFLAGS", "MAKEFILES"):
        env.pop(key, None)
    env.update(LAB7_SCOUT=str(int(args.scout)), MAP=str(LAB/"maps/arena.yaml"))
    env["PYTHONPATH"] = str(LAB/"scripts")+os.pathsep+env.get("PYTHONPATH","")
    task = yaml.safe_load((LAB/"config/static/sim_task.yaml").read_text())
    positions = task["markers"]["placements"]
    if args.swap_signs:
        a, b = positions["B1"], positions["B2"]
        a["id"], b["id"] = b["id"], a["id"]
    if args.rotate_signs:
        a, b, c = (positions[f"B{i}"] for i in (1, 2, 3))
        a["id"], b["id"], c["id"] = c["id"], a["id"], b["id"]
    if args.order:
        ids = [positions[f"B{index}"]["id"] for index in args.order]
        for n, marker in enumerate(ids, 1):
            positions[f"B{n}"]["id"] = marker
    task_path = out / "test_task.yaml"
    task_path.write_text(yaml.safe_dump(task))
    labels = task["marker_id_to_fruit"]
    expected = [positions[f"B{n}"]["id"] for n in (1, 2, 3)]
    fixture = yaml.safe_load((LAB / "config/sim_mission.yaml").read_text())
    target = args.target or fixture["target_fruit"]
    if target not in labels.values():
        parser.error(f"Choose a fruit from the SIM key: {sorted(labels.values())}")
    room = f"room_{1+[labels[i] for i in expected].index(target)}"
    scenario = dict(expected_ids=expected, expected_room=room, target=target,
                    interrupted_vision=args.drop_vision, route=args.route, scout=args.scout)
    (out/"scenario.json").write_text(json.dumps(scenario, indent=2)+"\n")
    print("Expected observations", expected, "and parking in", room, "for", target, flush=True)
    env.pop("MISSION_DIR", None)
    base = ["make", "--no-print-directory", "ENV_FILE=/dev/null", "USE_SIM_TIME=true",
            f"ROS_DOMAIN_ID={domain}", "ROS_LOCALHOST_ONLY=1", "GUI=false", f"LAB7_ROUTE={args.route}",
            "MAP=maps/arena.yaml", f"ROBOT_NAME={NAME}", "CAMERA_TOPIC="]
    processes = []
    clip = tempfile.TemporaryDirectory(prefix="film7_") if args.video else None
    detector_script = (["tests/capture_search.py", str(Path(clip.name)/"camera")]
                       if clip else ["scripts/aruco.py"])

    def start(tag, argv, marker=None, *, cwd=LAB):
        log = out / (tag+".log")
        with log.open("x") as stream:
            proc = subprocess.Popen(argv, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=stream,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        processes.append(proc)
        if marker:
            until = time.monotonic()+85
            while marker not in read_log(log):
                if proc.poll() is not None or time.monotonic() > until:
                    raise RuntimeError(f"{tag} did not start, see {log}")
                time.sleep(.4)
        print("Started", tag, flush=True)
        return proc

    try:
        start("gazebo", ["ros2", "launch", "./launch/sim.launch.py", f"robot_name:={NAME}",
                         "gui:=false", "camera_transport:=raw", f"task_config:={task_path}"],
              f"Subscribed to [/{NAME}/cmd_vel]")
        detector = start("vision", ["bash", "scripts/python.sh", *detector_script, "--robot-name", NAME,
                         "--use-sim-time", "true", "--task-config", str(task_path)], "Reading /")
        start("localise", [*base, "localise"], "Managed nodes are active")
        start("nav", [*base, "nav"], "Managed nodes are active")
        if start("check", [*base, "check"]).wait(timeout=80):
            raise RuntimeError("No live Gazebo camera")
        if args.check_note:
            if start("preview", [*base, "preview-mission"]).wait(timeout=45):
                raise RuntimeError("Costmap route preview failed before departure")
            note = [*base, "note", f"SESSION={out.name}", "AT=A"]
            if start("note", note).wait(timeout=35):
                raise RuntimeError("Station logger failed before departure")
        if args.video:
            env["LAB7_FILM"] = "1"
        trial_dir = LAB
        mission_argv = [*base, "mission"]
        if args.target:
            # MissionNode reads config relative to the current directory.
            # Run the same installed entrypoint with a private SIM YAML.
            trial_dir = out
            (out/"config").mkdir()
            (out/"exercises").mkdir()
            source = LAB/"exercises/autonomous_search.py"
            (out/"exercises/autonomous_search.py").write_bytes(source.read_bytes())
            fixture["target_fruit"] = target
            (out/"config/sim_mission.yaml").write_text(yaml.safe_dump(fixture))
            mission_argv = ["bash", "-c", 'source "$1" && shift && exec "$@"',
                            "private-sim", str(LAB/"ros2_ws/install/setup.bash"),
                            "ros2", "run", "mission", "autonomous_search.py", "--ros-args",
                            "-r", f"__ns:=/{NAME}", "-p", f"robot_name:={NAME}", "-p", "use_sim_time:=true"]
        mission = start("mission", mission_argv, cwd=trial_dir)
        dropped = False
        if args.drop_vision:
            deadline = time.monotonic() + 220
            while time.monotonic() < deadline and mission.poll() is None:
                if re.search(r"room_[123] read ID",read_log(out/"mission.log")):
                    if detector.poll() is not None:
                        raise RuntimeError("Detector stopped before injection")
                    os.killpg(detector.pid, signal.SIGINT)
                    detector.wait(timeout=12)
                    dropped = True
                    break
                time.sleep(.2)
        code = mission.wait(timeout=600)
        log = read_log(out/"mission.log")
        print(log[-1000:], flush=True)
        evidence = next((line.split("Evidence file ", 1)[-1] for line in log.splitlines()
                         if "Evidence file " in line), None)
        if evidence is None:
            raise RuntimeError("No mission evidence")
        evidence = str((trial_dir/evidence).relative_to(LAB))
        data = json.loads((LAB/evidence).read_text())
        rooms = ["room_1","room_2","room_3"]
        order = data.get("visit_order",rooms)
        valid = sorted(order)==rooms and ("scout" in data)==args.scout
        ordered_ids = [expected[rooms.index(k)] for k in order] if valid else []
        result = dict(expected_ids=expected, expected_room=room, evidence=evidence,
                      success=(code == 0 and data["success"] and data["target"] == target
                               and data["chosen"] == room
                               and valid and [s["room"] for s in data["signs"]] == order
                               and [s["marker_id"] for s in data["signs"]] == ordered_ids
                               and all(len(set(s["image_stamps_ns"])) >= 3 for s in data["signs"])))
        if args.drop_vision:
            result["detector_drop_expected_stop"] = bool(
                dropped and code and not data["success"] and data["chosen"] is None
                and valid and [s["marker_id"] for s in data["signs"]] == ordered_ids[:1]
                and len(data["arrivals"]) == 2 and ("fresh sign at "+order[1]) in data["reason"])
        (out/"verification.json").write_text(json.dumps(result, indent=2)+"\n")
        print(result, flush=True)
        return int(not result.get("detector_drop_expected_stop", result["success"]))
    finally:
        for p in reversed(processes):
            stop_processes(p)
        if clip:
            frames = Path(clip.name)/"camera"
            if frames.is_dir():
                shutil.copytree(frames, out/"camera")
            clip.cleanup()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(str(exc)) from exc
