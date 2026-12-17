#!/usr/bin/env python3
"""Run one isolated Task 2 Gazebo benchmark on the team map. Default is Joint A*.

Start with python3 run_joint_rviz_v3.py. Requires the two built ROS workspaces.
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


class SwapTiming:
    """One callback executor for the isolated Gazebo trial, including cancellation."""

    wall_cap = 1.2

    def __init__(self, node):
        from rclpy.executors import SingleThreadedExecutor
        if (not node.using_sim_time or node.trial.info["mode"] != "SIM"
                or os.environ.get("LAB8_ARENA_SIM") != "1"
                or os.environ.get("ROS_LOCALHOST_ONLY") != "1"
                or os.environ.get("ROS_DOMAIN_ID") != "46"
                or set(node.robot_names.values()) != {"tb_exam", "tb_peer"}):
            raise RuntimeError("Swap timing requires the isolated Gazebo benchmark")
        self.node = node
        self.clock = node.get_clock()
        # Initialise from the first monitored sample, after /clock discovery.
        self.last_ns = 0
        self.last_wall = time.monotonic()
        self.receipts = {}
        self.stats = dict(profile="swap_v3", wall_cap_s=self.wall_cap,
                          max_wall_gap_s={}, extended_checks={})
        node.trial.info["details"]["feedback_timing"] = self.stats
        self.executor = SingleThreadedExecutor(context=node.context)
        self.executor.add_node(node)

    def close(self):
        self.executor.remove_node(self.node)
        self.executor.shutdown()

    def spin(self, timeout):
        # One blocking call. Nested goal waits and cancellation use this same executor.
        self.executor.spin_once(timeout_sec=timeout)

    def before_check(self):
        # A clock update can be serviced before queued TF, scan and odometry.
        # Service already ready messages only. Never wait for new data here.
        until = time.monotonic() + .003
        for _ in range(10):
            if time.monotonic() >= until:
                break
            self.executor.spin_once(timeout_sec=0.0)
        now, wall = self.clock.now().nanoseconds, time.monotonic()
        if now < self.last_ns:
            raise RuntimeError("Gazebo clock moved backwards")
        if now > self.last_ns:
            self.last_ns, self.last_wall = now, wall
        if now <= 0 or wall - self.last_wall > self.wall_cap:
            raise RuntimeError("Gazebo clock stopped advancing")

    def received(self, stream, key, wall):
        self.receipts[stream, key] = (wall, self.clock.now().nanoseconds)

    def wall_limit(self, stream, key, now, wall, received, normal):
        # Only scale the wall receipt limit during the active, isolated swap.
        # Never re-stamp data or relax the separate ROS header/TF checks.
        trial = self.node.trial
        if trial.start_ns is None or trial.end_ns is not None or getattr(self, "closing", False):
            return normal
        label = key + "_" + stream
        gap = wall - received
        maxima = self.stats["max_wall_gap_s"]
        maxima[label] = max(maxima.get(label, 0.0), round(gap, 5))
        if gap <= normal or gap > self.wall_cap:
            return normal
        when, ros = self.receipts.get((stream, key), (None, None))
        if (when != received or not ros or not 0 < now - ros <= round(normal*1e9)
                or now != self.last_ns or not 0 <= wall - self.last_wall <= normal):
            return normal
        counts = self.stats["extended_checks"]
        counts[label] = counts.get(label, 0) + 1
        return self.wall_cap

    def failure(self, positions):
        """Report the actual failing stream without polling or accepting a new reading."""
        from rclpy.time import Time
        node = self.node
        wall, now = time.monotonic(), self.clock.now().nanoseconds
        parts = ["map TF unavailable or invalid" if positions is None else "odometry unavailable or stale"]
        for key, name in node.robot_names.items():
            try:
                tf = node.buffer.lookup_transform("map", name + "/base_footprint", Time())
                stamp = tf.header.stamp.sec * 10**9 + tf.header.stamp.nanosec
                tf_age = f"{(now - stamp)/1e9:+.4f}s"
            except Exception as exc:
                tf_age = str(exc)[:150]
            row = node.odometry.get(key)
            odom = ("missing" if row is None else
                    f"{(now-row[2])/1e9:+.4f}s wall_gap={wall-row[0]:.4f}s")
            parts.append(f"{key} TF_age={tf_age} odom_age={odom}")
        return " | ".join(parts)


def check_scan_age(guard, now, wall, samples, tf_issue, timing=None):
    """Check scan and matching-TF ages in ROS time, with bounded wall silence."""
    received, stamp, _ = samples[-1]
    header = stamp.nanoseconds
    limit = timing.wall_limit("scan", guard.robot, now, wall, received, 0.5) if timing else 0.5
    try:
        guard.check_age(now, wall, received, header, wall_limit=limit)
    except RuntimeError as exc:
        silence = wall - received
        scan_age = now - header
        matched_age = now - guard.last_scan
        reasons = []
        if silence > limit:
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


def prepare_execution(task):
    scripts = task / "scripts"
    path = scripts / "swap_timing.py"
    code = "import os\nimport time\n\n" + inspect.getsource(SwapTiming)
    compile(code, str(path), "exec")
    path.write_text(code)

    path = scripts / "execute_schedule.py"
    code = once(path.read_text(), '    node.trial = trial\n',
                '    node.trial = trial\n'
                '    from scripts.swap_timing import SwapTiming\n'
                '    node._swap_io = SwapTiming(node)\n')
    code = once(code, '        end_ns = node.finish_ns or node.clock_ns()',
                '        node._swap_io.closing = True\n'
                '        end_ns = node.finish_ns or node.clock_ns()')
    code = once(code, '        node.destroy_node()\n',
                '        node._swap_io.close()\n        node.destroy_node()\n')
    compile(code, str(path), "exec")
    path.write_text(code)

    path = scripts / "dispatch.py"
    code = path.read_text()
    spin = 'rclpy.spin_once(self, timeout_sec=0.1)'
    if code.count(spin) != 2:
        raise ValueError("Unexpected wait or cancellation loop in simulation source")
    code = code.replace(spin, 'self._swap_io.spin(0.1)')
    code = once(code, '                (p.x, p.y),\n            )\n',
                '                (p.x, p.y),\n            )\n'
                '            self._swap_io.received("odom", key, self.odometry[key][0])\n')
    code = once(code, 'and wall - self.odometry[key][0] <= self.max_feedback_age',
                'and wall - self.odometry[key][0] <= self._swap_io.wall_limit(\n'
                '                "odom", key, now, wall, self.odometry[key][0], self.max_feedback_age)')
    code = once(code, '        self.last_motion_check = wall\n',
                '        self._swap_io.before_check()\n'
                '        self.last_motion_check = time.monotonic()\n')
    code = once(code, 'raise RuntimeError("Lost fresh map TF or odometry; cancelling")',
                'raise RuntimeError(self._swap_io.failure(positions) + " | cancelling")')
    compile(code, str(path), "exec")
    path.write_text(code)

    path = scripts / "relay_control.py"
    code = once(path.read_text(), 'rclpy.spin_once(node, timeout_sec=0.03)',
                'node._swap_io.spin(0.03)')
    compile(code, str(path), "exec")
    path.write_text(code)

    path = scripts / "feedback.py"
    code = once(path.read_text(), 'def check_age(self, now_ns, wall, received, header):',
                'def check_age(self, now_ns, wall, received, header, *, wall_limit=0.5):')
    code = once(code, 'if (wall - received > 0.5 or header <= 0',
                'if (wall - received > wall_limit or header <= 0')
    compile(code, str(path), "exec")
    path.write_text(code)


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
    code = once(code, '                        queue.append((time.monotonic(), stamp, msg))',
                '                        queue.append((time.monotonic(), stamp, msg))\n'
                '                        node._swap_io.received("scan", key, queue[-1][0])')
    code = once(code, '            for _, stamp, msg in reversed(samples):',
                '            tf_issue = None\n            for _, stamp, msg in reversed(samples):')
    code = once(code, '                except TransformException:\n                    continue',
                '                except TransformException as exc:\n'
                '                    if tf_issue is None:\n'
                '                        tf_issue = str(exc)[:180]\n'
                '                    continue')
    code = once(code, '                guard.check_age(now, wall, samples[-1][0], samples[-1][1].nanoseconds)',
                '                check_scan_age(guard, now, wall, samples, tf_issue, node._swap_io)')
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
    prepare_execution(task)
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
    s = once(s, '    report = dict(\n        scene=', '    report = dict(\n        nav_start="service_ready_v1", rviz_fps=6, sim_profile="swap_v3",\n        scene=')
    s = once(s, '    report.update(duration_s=trial.info["duration_s"], reason=trial.info["reason"])',
             '    report["feedback_timing"] = trial.info["details"].get("feedback_timing")\n'
             '    report.update(duration_s=trial.info["duration_s"], reason=trial.info["reason"])')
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
    print(f"Task 2 | {labels[algorithm]} | Gazebo only | Fast DDS | swap1 | RViz 6 fps | v3", flush=True)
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
