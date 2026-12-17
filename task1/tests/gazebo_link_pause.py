"""Gazebo-only experiment. Pause only this simulation's private laptop router.
Receive Twist through a peer-side measurement relay, then forward to a remapped
Gazebo drive. Compare ordinary forwarding and a hypothetical 300 ms peer-side timeout.
No real driver is configured or tested. The simulation-only 2.4 s hard limit
invalidates the run if no stop ever arrives. Each case uses the same Gazebo
base and the original workstation code. Private network + PID namespace.
Run from the repository root: python3 task1/tests/gazebo_link_pause.py
"""

import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_gazebo_locate as sim

DURATION = 1.20
LEASE = 0.30
LABELS = tuple((mode, k) for k in (1, 5, 6) for mode in ("normal", "pause", "timeout"))


def isolated():
    sim.check_isolation()
    if os.getenv("RMW_IMPLEMENTATION") != "rmw_zenoh_cpp":
        raise RuntimeError("Only private Zenoh simulation.")
    if not Path("/proc/1").exists():
        raise RuntimeError("Private process namespace required.")


def observer(mode_file):
    isolated()
    import rclpy
    from gazebo_msgs.msg import ModelStates
    from geometry_msgs.msg import Twist
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data

    rclpy.init(args=[])
    node = Node("peer_recorder")
    pub = node.create_publisher(Twist, "/tb_exam/trial_drive", 1)
    last = None
    active = False
    timeout = False
    locked = False

    def record(*fields):
        print(json.dumps([time.monotonic(), *fields]), flush=True)

    def receive(m):
        nonlocal last, active, locked, timeout
        record("input", m.angular.z, m.linear.x, m.linear.y)
        if m.linear.x or m.linear.y or not abs(m.angular.z) <= 0.321:
            raise RuntimeError("Only simulation pivots allowed")
        if m.angular.z:
            if locked:
                record("suppressed", m.angular.z)
                return
            if not active:
                timeout = mode_file.read_text() == "timeout"
        else:
            locked = False
        active = bool(m.angular.z)
        last = time.monotonic()
        pub.publish(m)
        if active:
            record("forwarded", m.angular.z)

    def poses(m):
        if sim.CAR not in m.name:
            return
        p = m.pose[m.name.index(sim.CAR)]
        q = p.orientation
        record(
            "truth",
            float(
                math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            ),
            p.position.x,
            p.position.y,
        )

    node.create_subscription(Twist, "/tb_exam/cmd_vel", receive, 1)
    node.create_subscription(
        ModelStates, "/judge/model_states", poses, qos_profile_sensor_data
    )
    record("ready")
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            # Last resort only. Bound a simulated drive with no incoming zero.
            if active and time.monotonic() - last > (LEASE if timeout else 2.4):
                pub.publish(Twist())
                active = False
                locked = True
                record("timeout" if timeout else "limit")
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def passed(r):
    """Only call a run usable if the observer stayed connected to Gazebo."""
    if (
        not r["turn"]
        or not r["cut"]
        or r.get("limit") is not None
        or r.get("reused_feedback")
        or r.get("gap") is None
        or not 0 < r["gap"] <= 0.15
        or r["peer_zero"] is None
        or r["zero"] is None
        or not 0 < r["zero"] <= r["peer_zero"] <= r["span"] - 0.5
        or not all(math.isfinite(r[k]) for k in ("angle_1_2", "end", "span"))
    ):
        return False
    if r["mode"] == "normal":
        return (
            r["accepted"]
            and r["write"] == "verified"
            and not r["resume"]
            and r["timeout"] is None
        )
    if not r["resume"]:
        return False
    length = r["resume"][0] - r["cut"][0]
    if not (
        0.0 < r["zero"] < 0.7
        and 0.0 <= length - DURATION < 0.1
        and length - 0.01 <= r["peer_zero"] < length + 0.3
        and not r["accepted"]
        and r["write"] == "none"
        and r["requested"] == 5
        and not any(t >= length for t in r["moving_rx"])
    ):
        return False
    if r["mode"] == "timeout":
        return r["timeout"] is not None and 0 < r["timeout"] < length
    return r["mode"] == "pause" and r["timeout"] is None


def experiment():
    isolated()
    if os.getpid() != 1:
        raise RuntimeError("Needs a fresh PID namespace")
    import locate
    from geometry_msgs.msg import Twist
    from rclpy.publisher import Publisher

    processes = []
    base_stage = sim.stage
    base_routers = sim.simulation_routers
    base_amcl = sim.amcl_trial
    base_publish = Publisher.publish
    base_odom = locate.Sensor.odom
    results = []
    variants = sim.sideways_cases

    def cases(rng, n):
        poses = list(variants(rng, max(i for _, i in LABELS)))
        for kind, i in LABELS:
            name, p = poses[i - 1]
            yield name + "_" + kind, p.copy()

    def stage(box, *args, **kwargs):
        base_stage(box, *args, **kwargs)
        path = box / "launch" / "sim.launch.py"
        before = path.read_text()
        original = '    model_path.write_text(sdf, encoding="utf-8")'
        assert before.count(original) == 1 and not path.is_symlink()
        inject = """    import xml.etree.ElementTree as ET
    tree = ET.fromstring(sdf)
    drive = tree.find(".//plugin[@filename='libgazebo_ros_diff_drive.so']")
    ET.SubElement(drive.find("ros"),"remapping").text = "cmd_vel:=trial_drive"
    sdf=ET.tostring(tree,encoding="unicode")
"""
        path.write_text(before.replace(original, inject + original))

    @contextmanager
    def routers(box, on):
        with base_routers(box, on) as local:
            processes.append(local)
            with (
                (box / "peer_samples.jsonl").open("x") as f,
                (box / "recorder.log").open("x") as err,
            ):
                probe = subprocess.Popen(
                    [sys.executable, __file__, "--observer", str(box / "trial_mode")],
                    cwd=sim.LAB,
                    env=sim.gazebo_environment(),
                    stdout=f,
                    stderr=err,
                    start_new_session=True,
                )
                try:
                    yield
                finally:
                    if probe.poll() is None:
                        probe.send_signal(signal.SIGINT)
                        try:
                            probe.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            probe.kill()
                            probe.wait()

    def invoke(box, index, *a, **kw):
        if not kw.get("seek"):
            return base_amcl(box, index, *a, **kw)
        mode, pos = LABELS[index]
        isolated()
        (proc,) = processes
        (box / "trial_mode").write_text(mode)
        ref = time.monotonic()
        commands = []
        motion_stamps = []
        odometry = None
        cut = []
        resume = []
        observer_thread = []

        def send(sig):
            isolated()
            if (
                proc.poll() is not None
                or proc.pid < 2
                or os.getpgid(proc.pid) != proc.pid
                or os.getsid(proc.pid) != proc.pid
            ):
                raise RuntimeError("Only this test router may be paused")
            os.killpg(proc.pid, sig)

        def thaw():
            time.sleep(DURATION)
            send(signal.SIGCONT)
            resume.append(time.monotonic())

        def odom(s, m):
            nonlocal odometry
            base_odom(s, m)
            if s.pivot:
                odometry = s.pivot.last_odom
            if not cut and s.pivot and abs(s.pivot.angle) > 0.075:
                cut.append(time.monotonic())
                if mode != "normal":
                    send(signal.SIGSTOP)
                    t = threading.Thread(target=thaw)
                    observer_thread.append(t)
                    t.start()

        def publish(pub, m):
            if isinstance(m, Twist) and pub.topic_name == "/tb_exam/cmd_vel":
                commands.append([time.monotonic(), m.angular.z])
                if m.angular.z:
                    motion_stamps.append(odometry)
            return base_publish(pub, m)

        try:
            with (
                patch.object(locate.Sensor, "odom", odom),
                patch.object(Publisher, "publish", publish),
            ):
                r = base_amcl(box, index, *a, **kw)
        finally:
            for th in observer_thread:
                th.join(timeout=2)
            if mode != "normal" and cut and not resume:
                send(signal.SIGCONT)
        time.sleep(2.8 if mode != "normal" else 0.65)
        records = []
        for line in (box / "peer_samples.jsonl").read_text().splitlines():
            if not line.endswith("]"):
                continue
            row = json.loads(line)
            if row[0] >= ref:
                records.append(row)
        base = {
            "mode": mode,
            "anchor": pos,
            "accepted": r["accepted"],
            "write": r["write"],
            "reason": r.get("reason", ""),
            "turn": r.get("view", {}).get("commanded"),
            "requested": r.get("view", {}).get("zero_requests"),
            "reused_feedback": len(motion_stamps) - len(set(motion_stamps)),
            "cut": cut,
            "resume": resume,
        }
        (box / f"link{index}.json").write_text(
            json.dumps(
                dict(
                    **base, commands=commands, motion_stamps=motion_stamps, peer=records
                ),
                ensure_ascii=False,
            )
        )
        if cut and sum(z[1] == "truth" for z in records) >= 2:
            t = cut[0]
            truth = np.array([[z[0] - t, z[2]] for z in records if z[1] == "truth"])
            truth[:, 1] = np.unwrap(truth[:, 1])
            after = [z for z in records if z[0] >= t]

            def angle(at):
                return float(
                    np.degrees(
                        np.interp(at, truth[:, 0], truth[:, 1])
                        - np.interp(0, truth[:, 0], truth[:, 1])
                    )
                )

            def first(itr):
                return next(itr, None)

            base.update(
                post_cut_turns=sum(bool(w) and stamp >= t for stamp, w in commands),
                late_suppressed=sum(z[1] == "suppressed" for z in after),
                late_forwarded=sum(
                    z[1] == "forwarded" and z[0] - t >= DURATION for z in after
                )
                if mode != "normal"
                else None,
                zero=first(z[0] - t for z in commands if not z[1] and z[0] >= t),
                peer_zero=first(
                    z[0] - t for z in after if z[1] == "input" and z[2] == 0
                ),
                moving_rx=[
                    round(z[0] - t, 4)
                    for z in after
                    if z[1] == "input" and z[2] and mode != "normal"
                ],
                timeout=first(z[0] - t for z in after if z[1] == "timeout"),
                limit=first(z[0] - t for z in after if z[1] == "limit"),
                angle_1_2=angle(DURATION),
                end=angle(truth[-1, 0]),
                gap=max(np.diff(truth[:, 0])) if truth[0, 0] <= 0 else None,
                span=float(truth[-1, 0]),
            )
        base["expected"] = passed(base)
        print("ROUTER TEST", base, flush=True)
        results.append(base)
        (box / "link_report.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2)
        )
        return r

    with (
        patch.object(sim, "simulation_routers", routers),
        patch.object(sim, "amcl_trial", invoke),
        patch.object(sim, "stage", stage),
        patch.object(sim, "sideways_cases", cases),
    ):
        code = sim.main()
    return code or int(
        len(results) != len(LABELS) or not all(r["expected"] for r in results)
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--observer"]:
        observer(Path(sys.argv[2]))
    elif sys.argv[1:2] == ["--private"]:
        sys.exit(experiment())
    elif len(sys.argv) == 1:
        sys.exit(
            sim.private_gazebo(
                __file__, ["--zenoh", "--seek", "--sideways", "--n", str(len(LABELS))]
            )
        )
    else:
        sys.exit("No arguments expected")
