#!/usr/bin/env python3
"""Run one isolated Task 2 Gazebo benchmark on the team map. Default is Joint A*.

Start with python3 run_joint_rviz_v2.py. Requires the two built ROS workspaces.
This launcher uses a temporary copy of the simulation entry points. The
recording goes to the real project in task2/results/benchmark/swap1.
"""
from pathlib import Path
import argparse
import inspect
import os
import shutil
import subprocess
import sys
import tempfile
import time


def nav_details(path):
    """Include startup messages in the terminal without asking for another command."""
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return
    relevant = [s for s in lines if any(w in s.lower() for w in
                ("[error]", "[fatal]", "failed", "timed out", "not available", "waiting for service", "process has died"))]
    picks = list(dict.fromkeys(relevant[-7:] + lines[-4:]))
    print(f"Navigation log {path}", *picks, sep="\n", flush=True)


def start_stack(sim, node, box, name, tag):
    """Start one lifecycle manager once, after endpoint discovery. No motion requests."""
    from lifecycle_msgs.srv import GetState
    from nav2_msgs.srv import ManageLifecycleNodes
    from scripts.sim_configuration import SERVERS

    log = box / (tag + ".log")
    clients = {}
    pending, states = {}, {}
    started = time.monotonic()
    try:
        for key in SERVERS:
            clients[key] = node.create_client(GetState, f"/{name}/{key}/get_state")
        clients["manager"] = node.create_client(
            ManageLifecycleNodes, f"/{name}/lifecycle_manager_navigation/manage_nodes")
        def discovered():
            return all(c.service_is_ready() for c in clients.values())

        sim.wait(discovered, f"{name} | Nav2 services discovered", timeout=60)
        # Exercise the read-only reply paths before the single startup request.
        def sample():
            now = time.monotonic()
            for key in SERVERS:
                if key in pending:
                    future, sent = pending[key]
                    if not future.done() and now - sent < 4:
                        continue
                    if not future.done():
                        future.cancel()
                    else:
                        try:
                            state = future.result().current_state.label
                            states[key] = state
                        except Exception:
                            states.pop(key, None)
                    del pending[key]
                if key not in states and clients[key].service_is_ready():
                    pending[key] = (clients[key].call_async(GetState.Request()), now)
            return len(states) == len(SERVERS)

        sim.wait(sample, f"{name} | lifecycle services responding", timeout=30)
        if any(s != "unconfigured" for s in states.values()):
            raise RuntimeError(f"{name} unexpected initial Nav2 state {states}")
        # Allow the manager's own lifecycle clients time to discover the servers.
        sim.wait(lambda: time.monotonic() - started >= 5 and discovered(),
                 f"{name} | ready for activation", timeout=20)
        states.clear()
        req = ManageLifecycleNodes.Request()
        req.command = 0  # STARTUP, the same operation as the course launch file
        activation = clients["manager"].call_async(req)
        def confirmed():
            if activation.done():
                response = activation.result()
                if not response or not response.success:
                    raise RuntimeError(f"{name} Nav2 manager rejected startup")
                return True
            # A lost service reply must never cause a duplicate startup.
            return log.is_file() and "Managed nodes are active" in log.read_text(errors="replace")
        sim.wait(confirmed, f"{name} | manager reports active", timeout=120)
        def all_active():
            if not sample():
                return False
            if all(v == "active" for v in states.values()):
                return True
            bad = {k:v for k,v in states.items() if v != "active"}
            raise RuntimeError(f"{name} inactive Nav2 nodes {bad}")
        sim.wait(all_active, f"PASS {name} | all {len(SERVERS)} Nav2 nodes active", timeout=30)
    except Exception as exc:
        nav_details(log)
        absent = [key for key,c in clients.items() if not c.service_is_ready()]
        waiting = sorted(set(SERVERS) - set(states))
        raise RuntimeError(f"{name} Nav2 startup stopped. {exc}. Missing services {absent}. "
                           f"Awaiting states {waiting}. States {states}") from exc
    finally:
        for future, _ in pending.values():
            if not future.done():
                future.cancel()
        for client in clients.values():
            node.destroy_client(client)


def show_swap(sim, box):
    from scripts.sim_configuration import rviz_configuration
    cfg = rviz_configuration(LAB8, NAMES)
    ui = cfg["Visualization Manager"]
    ui["Global Options"]["Frame Rate"] = 6
    cfg["Window Geometry"].update(Width=960, Height=680)
    ui["Views"]["Current"].update(X=-0.64, Y=0.07, Scale=130)
    # Hide the point overlay only. Both laser topics stay live for navigation.
    for display in ui["Displays"]:
        if display["Class"] == "rviz_default_plugins/LaserScan":
            display["Enabled"] = False
    view = box / "swap.rviz"
    view.write_text(yaml.safe_dump(cfg))
    sim.start("rviz", ["env", "LP_NUM_THREADS=1", "nice", "-n", "6",
                       "rviz2", "-d", str(view), "--ros-args", "-p", "use_sim_time:=true"], LAB8)
    print("Opening RViz. A is blue and B is orange. Paths appear at execution.", flush=True)


def sim_sensor_rates(sdf, name):
    """Adjust only update rates in the generated Gazebo model for this run."""
    import json
    import os
    import xml.etree.ElementTree as ET
    from pathlib import Path

    if (os.getenv("LAB8_ARENA_SIM") != "1" or os.getenv("USE_SIM_TIME") != "true"
            or name not in ("tb_exam", "tb_peer")):
        raise RuntimeError("Expected a private two-robot simulation")
    model = ET.fromstring(sdf)
    settings = []
    for sensor in model.iter("sensor"):
        kind = sensor.get("type")
        is_camera = kind == "camera" and sensor.get("name") == "lab7_rgb"
        if not is_camera and kind not in ("ray", "gpu_ray", "lidar", "gpu_lidar"):
            continue
        rate = sensor.find("update_rate")
        old = None if rate is None or not rate.text else float(rate.text)
        # In Gazebo a zero/unspecified rate can mean every step. Don't limit it.
        if old is not None and old > 0:
            new = min(old, 10) if is_camera else max(old, 10)
            if old != new:
                rate.text = str(new)
        else:
            new = old
        settings.append(dict(sensor=sensor.get("name"), type=kind,
                             original_hz=old, configured_hz=new))
    out = Path(os.environ["SWAP_RUN_DIR"]) / (name + "_sensors.json")
    out.write_text(json.dumps(settings, indent=2) + "\n")
    return ET.tostring(model, encoding="unicode")


def check_scan_age(guard, now, wall, samples, tf_issue):
    """Keep the original watchdog in charge. Explain any stop using the same timestamps."""
    received, stamp, _ = samples[-1]
    header = stamp.nanoseconds
    try:
        guard.check_age(now, wall, received, header)
    except RuntimeError as exc:
        silence = wall - received
        scan_age = now - header
        matched_age = now - guard.last_scan
        reasons = []
        if silence > 0.5:
            reasons.append("scan receipt gap")
        if header <= 0 or abs(scan_age) > 500_000_000:
            reasons.append("scan timestamp")
        if not guard.last_scan or abs(matched_age) > 550_000_000:
            reasons.append("last scan with matching TF")
        extra = f" | TF lookup: {tf_issue}" if tf_issue else ""
        raise RuntimeError(
            f"{exc} | {', '.join(reasons)} | wall_gap={silence:.4f}s "
            f"scan_age={scan_age/1e9:+.4f}s paired_age={matched_age/1e9:+.4f}s{extra}"
        ) from exc


def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"Unsupported project version near {old[:48]!r}")
    return s.replace(old,new,1)


def prepare_sensors(root, task):
    # Lab 7 stages a separate world for A. Prepare its launch file separately
    # because the lab scripts in that world are symlinks to the original project.
    peer = task / "launch/spawn_robot.launch.py"
    for source, dest, marker in (
        (root / "task1/launch/sim.launch.py", task / "launch/swap_a.launch.py",
         "    model_path.write_text(sdf,"),
        (peer, peer, "    model.write_text(sdf,"),
    ):
        code = once(source.read_text(), marker, "    sdf = sim_sensor_rates(sdf, name)\n" + marker)
        code += "\n\n" + inspect.getsource(sim_sensor_rates)
        compile(code, str(dest), "exec")
        dest.write_text(code)
    feedback = task / "scripts/swap_feedback.py"
    code = feedback.read_text()
    code = once(code, '            for _, stamp, msg in reversed(samples):',
                '            tf_issue = None\n            for _, stamp, msg in reversed(samples):')
    code = once(code, '                except TransformException:\n                    continue',
                '                except TransformException as exc:\n'
                '                    if tf_issue is None:\n'
                '                        tf_issue = str(exc)[:180]\n'
                '                    continue')
    code = once(code, '                guard.check_age(now, wall, samples[-1][0], samples[-1][1].nanoseconds)',
                '                check_scan_age(guard, now, wall, samples, tf_issue)')
    code += "\n\n" + inspect.getsource(check_scan_age)
    compile(code, str(feedback), "exec")
    feedback.write_text(code)


def setup_swap_world(box):
    import cv2
    import shutil
    cv2.setNumThreads(1)
    stage(box, True)
    shutil.copyfile(LAB8 / "launch/swap_a.launch.py", box / "launch/sim.launch.py")
    os.environ["SWAP_RUN_DIR"] = str(box)


def record_sensor_rates(box, report):
    settings = {}
    for name in NAMES.values():
        settings[name] = json.loads((box / (name + "_sensors.json")).read_text())
        rates = [f"{s['type']} {s['original_hz']} -> {s['configured_hz']} Hz" for s in settings[name]]
        print(name + " | Gazebo settings | " + ", ".join(rates), flush=True)
    report["sensor_rates"] = settings


def stage_run(root, run):
    """Reuse robot assets, built overlays and map. Keep all source changes private."""
    task = run / "task2"
    task.mkdir()
    for item in ["task1", "data", "third_party"]:
        (run / item).symlink_to(root / item, target_is_directory=True)
    for item in ["Makefile", "rehearse.py", "field.py"]:
        shutil.copy2(root / item, run / item)
    for item in ["config", "maps", "exercises", "packages", "worlds", "ros2_ws", "results"]:
        (task / item).symlink_to(root / "task2" / item, target_is_directory=True)
    for item in ["scripts","launch"]:
        shutil.copytree(root / "task2" / item, task / item,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.before-*"))
    prepare_sensors(root, task)
    nav = task / "launch/nav.launch.py"
    s = nav.read_text()
    # Only this private launch copy is used. An explicit client replaces the timer.
    if '"autostart": not paired_sim' not in s:
        raise ValueError("Unexpected lifecycle settings")
    left = s.index("    if paired_sim:\n        start = ExecuteProcess(")
    right = s.index("    return actions",left)
    if "lifecycle_manager_navigation/manage_nodes" not in s[left:right]:
        raise ValueError("Navigation launcher differs from the expected version")
    s = s[:left] + s[right:]
    compile(s, str(nav), "exec")
    nav.write_text(s)

    path = task / "scripts/benchmark_relay.py"
    s = path.read_text()
    # Accommodate both the stock benchmark and the previous RViz addition.
    begin = '        from scripts.sim_configuration import rviz_configuration\n'
    if begin in s:
        i = s.index(begin)
        j = s.index('\n', s.index('        sim.start("rviz",',i))
        if 'nav(CAR)' in s[i:j] or 'nav(PEER)' in s[i:j]:
            raise ValueError("Unexpected navigation order in the existing RViz block")
        s=s[:i]+s[j+1:]
    if 'sim.start("rviz"' in s:
        raise ValueError("Custom RViz startup was found. A second window was not started.")
    s = once(s, "        sim.active(tag)\n", "        start_stack(sim, node, box, name, tag)\n")
    launch = '        nav(CAR)\n        nav(PEER)\n'
    s = once(s, launch, launch + '        show_swap(sim, box)\n')
    s = once(s, '    stage(box, True)\n', '    setup_swap_world(box)\n')
    s = once(s, '        sim.active("amcl_b")\n',
             '        sim.active("amcl_b")\n        record_sensor_rates(box, report)\n')
    helpers = "\n\n".join(inspect.getsource(fn) for fn in (
        nav_details, start_stack, show_swap, setup_swap_world, record_sensor_rates))
    s = once(s, "def exercise(box, report, args):", helpers+"\n\ndef exercise(box, report, args):")
    s = once(s, '    report = dict(\n        scene=', '    report = dict(\n        nav_start="service_ready_v1", rviz_fps=6, sim_profile="swap_v2",\n        scene=')
    compile(s, str(path), "exec")
    path.write_text(s)

    rec = task / "scripts/record_benchmark.py"
    s = rec.read_text()
    parent = 'ROOT / "task2/results/benchmark" / args.series'
    s=once(s,parent,"("+parent+").resolve()")
    s=once(s, '        archive(source, directory)\n',
           '        archive(source, directory)\n'
           '        for log_name in ("tb_exam_nav.log", "tb_peer_nav.log", "rviz.log", "gazebo.log", "spawn.log"):\n'
           '            log = source / log_name\n'
           '            if log.is_file() and not log.is_symlink():\n'
           '                try:\n'
           '                    shutil.copyfile(log, directory / log_name)\n'
           '                except OSError as exc:\n'
           '                    print(f"Could not copy {log_name}: {exc}", flush=True)\n')
    compile(s,str(rec),"exec")
    rec.write_text(s)


def main():
    labels = {"doors": "Joint A*", "reservation": "Reservation",
              "parking": "Parking-and-Wait", "doors_cbs": "CBS"}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", default="doors", choices=tuple(labels),
                        help="One simulation per invocation. Default is doors (Joint A*).")
    algorithm = parser.parse_args().algorithm
    target = Path.home() / "group37_ws/COMP0182_MAPF_4_Benchmark"
    options = [Path.cwd(), Path(__file__).resolve().parent, target]
    root = next((p for p in options if (p/"task2/scripts/benchmark_relay.py").is_file()
                 and (p/"rehearse.py").is_file()), None)
    if root is None:
        raise RuntimeError("Run this file from the COMP0182_MAPF_4_Benchmark project directory.")
    if not os.getenv("DISPLAY","").startswith(":"):
        raise RuntimeError("Open the Ubuntu WSL terminal with WSLg enabled for RViz.")
    for task in ("task1","task2"):
        if not (root/task/"ros2_ws/install/setup.bash").is_file():
            raise RuntimeError(f"Missing build in {task}. Run make -C {task} build.")
    out=root/"task2/results/benchmark/swap1"
    out.mkdir(parents=True,exist_ok=True)
    print(f"Task 2 | {labels[algorithm]} | Gazebo only | Fast DDS | swap1 | RViz 6 fps | v2", flush=True)
    print(f"Saving to {out}",flush=True)
    with tempfile.TemporaryDirectory(prefix="joint-sim-") as tmp:
        run=Path(tmp)
        stage_run(root,run)
        # Use only the simulation recorder. No automatic retry of a trial.
        return subprocess.call([sys.executable,"task2/scripts/record_benchmark.py",
                                "--series","swap1","--algorithm",algorithm],cwd=run)


if __name__=="__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError,RuntimeError,ValueError) as err:
        sys.exit(f"Simulation stopped. {err}")
