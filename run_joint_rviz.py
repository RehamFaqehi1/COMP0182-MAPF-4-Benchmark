#!/usr/bin/env python3
"""Run one isolated Task 2 Joint A* Gazebo benchmark on the team map.

Start with python3 run_joint_rviz.py. Requires the two built ROS workspaces.
This launcher uses a temporary copy of the simulation entry points. The
recording goes to the real project in task2/results/benchmark/swap1.
"""
from pathlib import Path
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
    ui["Global Options"]["Frame Rate"] = 12
    ui["Views"]["Current"].update(X=-0.64, Y=0.07, Scale=150)
    view = box / "swap.rviz"
    view.write_text(yaml.safe_dump(cfg))
    sim.start("rviz", ["rviz2", "-d", str(view), "--ros-args", "-p", "use_sim_time:=true"], LAB8)
    print("Opening RViz. A is blue and B is orange. Paths appear at execution.", flush=True)


def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"Unsupported project version near {old[:48]!r}")
    return s.replace(old,new,1)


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
    helpers = "\n\n".join(inspect.getsource(fn) for fn in (nav_details, start_stack, show_swap))
    s = once(s, "def exercise(box, report, args):", helpers+"\n\ndef exercise(box, report, args):")
    s = once(s, '    report = dict(\n        scene=', '    report = dict(\n        nav_start="service_ready_v1", rviz_fps=12,\n        scene=')
    compile(s, str(path), "exec")
    path.write_text(s)

    rec = task / "scripts/record_benchmark.py"
    s = rec.read_text()
    parent = 'ROOT / "task2/results/benchmark" / args.series'
    s=once(s,parent,"("+parent+").resolve()")
    s=once(s, '        archive(source, directory)\n',
           '        archive(source, directory)\n'
           '        for log_name in ("tb_exam_nav.log", "tb_peer_nav.log", "rviz.log"):\n'
           '            log = source / log_name\n'
           '            if log.is_file() and not log.is_symlink():\n'
           '                try:\n'
           '                    shutil.copyfile(log, directory / log_name)\n'
           '                except OSError as exc:\n'
           '                    print(f"Could not copy {log_name}: {exc}", flush=True)\n')
    compile(s,str(rec),"exec")
    rec.write_text(s)


def main():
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
    print("Task 2 | Joint A* | Gazebo only | Fast DDS | swap1", flush=True)
    print(f"Saving to {out}",flush=True)
    with tempfile.TemporaryDirectory(prefix="joint-sim-") as tmp:
        run=Path(tmp)
        stage_run(root,run)
        # Use only the simulation recorder. No automatic retry of a trial.
        return subprocess.call([sys.executable,"task2/scripts/record_benchmark.py",
                                "--series","swap1","--algorithm","doors"],cwd=run)


if __name__=="__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError,RuntimeError,ValueError) as err:
        sys.exit(f"Simulation stopped. {err}")
