"""Repeat the same isolated headless Gazebo experiment. Never starts REAL nodes."""

import argparse
import errno
import hashlib
import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

if __package__:
    from .sim_faults import FAULTS
else:
    from sim_faults import FAULTS

LAB = Path(__file__).resolve().parents[1]
STEPS = [
    ("sim", "turtlebot3_diff_drive]: Subscribed to", 2),
    ("localise", "Managed nodes are active", 3),
    ("nav", "Managed nodes are active", 2),
]


def stop_group(process):
    """Only signal the process group this test created."""
    for sig, timeout in [(signal.SIGINT, 10), (signal.SIGTERM, 4), (signal.SIGKILL, 2)]:
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            process.poll()
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            continue
        break
    process.wait(timeout=3)


def read_log(path):
    """A concurrently written /mnt/f file can briefly return ENODATA in WSL."""
    for attempt in range(5):
        try:
            return path.read_text(errors="replace")
        except OSError as exc:
            if exc.errno != errno.ENODATA or attempt == 4:
                raise
            time.sleep(.10)


def launch(cmd, log, env):
    with log.open("x") as out:
        return subprocess.Popen(cmd, cwd=LAB, env=env, stdout=out, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)


def ready(target, marker, count, contents):
    if target == "sim":
        # In Gazebo the spawn service reply occasionally disappears even
        # though both plugins report readiness. Check each namespace once.
        return all(f"[tb_lab8_{k}.{marker} [/tb_lab8_{k}/cmd_vel]" in contents for k in "ab")
    return contents.count(marker) >= count


def expected_outcome(data, fault, folder):
    if "gazebo" not in data or not data["gazebo"]["clearance_kept"]:
        return False
    if not fault:
        return data["success"]
    events = (folder / "trial/events.csv").read_text()
    if ",pair,inject," not in events:
        return False
    if fault == "short_stop":
        if data["strategy"] == "cbs_fine":
            return data["success"] and events.count(",pair,adjusted,") == 1
        return (not data["success"] and "settled at step 1" in data["reason"]
                and ",pair,stop_observed," in events)
    if fault == "blink":
        return data["success"] and ",pair,restored," in events
    reason = {"wifi": "Lost fresh", "blackout": "Lost fresh",
              "slip": "wheel/map displacement mismatch", "laser": "LaserScan/map mismatch"}[fault]
    event = "stop_unconfirmed" if fault == "blackout" else "stop_observed"
    return (not data["success"] and reason in data["reason"] and f",pair,{event}," in events
            and "cancellation unconfirmed" not in data["reason"])


def experiment(folder, strategy, domain, delay, cap, fault, wheel_mu=None, scan_motion=False,
               fault_at=None, confirm_release=False, compact=False):
    logs = folder / "logs"
    logs.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, ROS_LOCALHOST_ONLY="1", USE_SIM_TIME="true",
               ROS_DOMAIN_ID=str(domain), PYTHONUNBUFFERED="1",
               GAZEBO_MASTER_URI=f"http://127.0.0.1:{15120 + domain}", GAZEBO_IP="127.0.0.1",
               GAZEBO_MODEL_DATABASE_URI="", ROS_LOG_DIR=str((logs / "ros").resolve()))
    env["LAB8_SCAN_MOTION"] = str(scan_motion) if scan_motion else ""
    env["LAB8_WHEEL_MU"] = str(wheel_mu) if wheel_mu is not None else ""
    env["LAB8_ARENA_SIM"] = str(int(compact))
    # Do not inherit a user's make overrides or their REAL environment file.
    for key in ("MAKEFLAGS", "MAKEOVERRIDES", "MFLAGS", "GNUMAKEFLAGS", "MAKEFILES"):
        env.pop(key, None)
    base = ["make", "--no-print-directory", "ENV_FILE=/dev/null", "OBSERVE=1",
            f"ROS_DOMAIN_ID={domain}", "USE_SIM_TIME=true", "ROS_LOCALHOST_ONLY=1",
            "CAMERA=false", "GUI=false", "ROBOTS=config/extension_robots.yaml",
            f"SIM_CAP={cap or ''}", f"SIM_FAULT={fault if fault in FAULTS else ''}", "DELAY_B_STEP=",
            f"SIM_FAULT_AT={fault_at if fault_at is not None else ''}", f"CONFIRM_PASS={int(confirm_release)}",
            f"FINE_STOP={int(strategy == 'cbs_fine')}", f"TEST_SHORT={int(fault == 'short_stop')}",
            "MAP=maps/arena.yaml", "CASE=config/endpoints.yaml",
            f"SCHEDULE={folder}/cbs.json", f"PASS_PLAN={folder}/passing.json"]
    relay = strategy.startswith("relay")
    cbs = relay or strategy in ("cbs", "cbs_delay", "cbs_fine")
    base.append(f"COORDINATION={strategy if relay else ''}")
    tests = (["execute-schedule"] if cbs else
             ["execute-pass", f"SYNC={int(strategy == 'barrier')}", f"ROLL={int(strategy == 'rolling')}",
              f"HOLD_B={delay}"])
    if strategy == "cbs_delay" or (relay and delay):
        tests.extend(["DELAY_B_STEP=1" if strategy.startswith("relay_map") else "DELAY_B_STEP=6",
                      f"DELAY_SECONDS={delay}"])
    processes = []
    log = logs / "plan.log"
    try:
        process = launch([*base, "plan" if cbs else "plan-pass"], log, env)
        processes.append(process)
        if process.wait(timeout=90):
            raise RuntimeError(f"Planning failed. See {log}")
        for target, marker, count in STEPS:
            log = logs / f"{target}.log"
            process = launch([*base, target], log, env)
            processes.append(process)
            deadline = time.monotonic() + 110
            while not ready(target, marker, count, read_log(log)):
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"{target} not ready. See {log}")
                time.sleep(0.4)
            if target == "sim" and wheel_mu is not None:
                if f"Benchmark tb_lab8_b wheel mu and mu2 = {wheel_mu}" not in read_log(log):
                    raise RuntimeError("B low traction setup not confirmed")
            print(f"  {target} ready", flush=True)
        time.sleep(2)
        log = logs / "run.log"
        process = launch([*base, *tests, f"TRIAL={folder}/trial"], log, env)
        processes.append(process)
        code = process.wait(timeout=440 + delay * 3)
        data = json.loads((folder / "trial/summary.json").read_text())
        print(" ", json.dumps({k: data.get(k) for k in
              ("strategy", "success", "duration_s", "tf", "gazebo", "reason")}), flush=True)
        # GNU make maps a failing recipe's status to 2. Retain the failed
        # navigation result, but score the expected supervisor response separately.
        outcome = expected_outcome(data, fault, folder) and (code == 0) == data["success"]
        if fault:
            print(f"  {fault} response matched expectation: {outcome}", flush=True)
        return outcome
    except (RuntimeError, OSError, subprocess.TimeoutExpired, ValueError) as error:
        print(f"  Failed: {error}\n  {read_log(log)[-800:]}", flush=True)
        (folder / "failure.txt").write_text(f"{error}\n")
        return False
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                stop_group(process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new folder, e.g. results/bench01")
    parser.add_argument("--strategies", nargs="+", default=["cbs", "barrier", "adaptive"],
                        choices=["cbs", "cbs_delay", "cbs_fine", "barrier", "adaptive", "rolling",
                                 "relay", "relay_sync", "relay_map", "relay_map_sync"])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--delay", type=float, default=0,
                        help="hold B at launch (passing) or step 6 (cbs_delay)")
    parser.add_argument("--domain", type=int, default=83)
    parser.add_argument("--compact", action="store_true", help="Test both robots with small-arena AMCL tuning")
    parser.add_argument("--cap", type=float, help="lower the SIM speed limit, e.g. 0.12")
    parser.add_argument("--faults", nargs="+", choices=(*FAULTS, "short_stop"),
                        help="separate SIM response tests, never mix with success-rate data")
    parser.add_argument("--fault-at", type=float, help="start a sensor fault N seconds after dispatch (default 3)")
    parser.add_argument("--confirm-release", action="store_true", help="require new TF, odom and scan before release")
    parser.add_argument("--wheel-mu", type=float, help="B only, set ODE mu and mu2 in a fresh SIM model")
    parser.add_argument("--scan-motion", type=float, nargs="?", const=.14, metavar="RADIANS",
                        help="SIM only. Check scan motion against TF with a yaw limit (default 0.14 rad)")
    args = parser.parse_args()
    if args.fault_at is not None and (not args.faults or "short_stop" in args.faults or not 0 <= args.fault_at <= 300):
        parser.error("Use --fault-at 0..300 with a simulated sensor fault")
    if args.confirm_release and set(args.strategies) - {"adaptive","barrier","rolling"}:
        parser.error("--confirm-release requires passing strategies")
    if args.scan_motion is not None and not .05 <= args.scan_motion <= .25:
        parser.error("Set the scan-pair yaw limit in radians from 0.05 to 0.25")
    if args.scan_motion and args.faults:
        parser.error("Test scan motion against actual SIM physics without injecting sensor faults")
    if args.wheel_mu is not None and (not 0.001 <= args.wheel_mu <= 1 or args.faults or args.delay):
        parser.error("Run ODE traction tests separately. Use --wheel-mu 0.001..1.")
    if "short_stop" in (args.faults or []) and (
            args.delay or set(args.strategies) - {"cbs", "cbs_fine"}):
        parser.error("Use --strategies cbs cbs_fine for the short-stop stress test")
    if (not 0 <= args.domain <= 100 or not math.isfinite(args.delay) or not 0 <= args.delay <= 60
            or (args.cap is not None and not 0.03 <= args.cap <= 0.25)
            or args.repeats < 1 or ("cbs_delay" in args.strategies and not args.delay)
            or (set(args.strategies) & {"cbs", "cbs_fine"} and args.delay)):
        parser.error("Use domain 0..100, a positive repeat count and 0..60 seconds; cbs is undelayed")
    out = args.out.resolve()
    if out.exists() or not out.is_relative_to((LAB / "results").resolve()):
        parser.error("Choose a new directory under Lab 8 results")
    out.mkdir(parents=True)
    files = [p for d in ("launch", "scripts", "exercises", "maps", "config", "worlds")
             for p in (LAB / d).rglob("*") if p.is_file() and
             p.suffix in (".py", ".world", ".pgm", ".yaml", ".xml")
             and not p.name.startswith("real_")]
    hashes = {str(f.relative_to(LAB)): hashlib.sha256(f.read_bytes()).hexdigest()
              for f in sorted(files + [LAB / "Makefile"])}
    if args.compact:
        file = LAB.parent / "task1/config/compact_amcl.yaml"
        hashes["../task1/config/compact_amcl.yaml"] = hashlib.sha256(file.read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(dict(settings=vars(args), files=hashes),
                                                  default=str, indent=2) + "\n")
    failures = 0
    for repeat in range(args.repeats):
        # Reverse order in alternate rounds. Each run gets fresh processes and initial poses.
        for i, strategy in enumerate(args.strategies[::(-1 if repeat % 2 else 1)]):
            for fault in args.faults or [None]:
                suffix = f"_{fault}" if fault else ""
                folder = out / f"{repeat + 1:02d}_{i + 1}_{strategy}{suffix}"
                print(f"{folder.name} | delay {args.delay:g} s", flush=True)
                if not experiment(folder, strategy, args.domain, args.delay, args.cap, fault, args.wheel_mu, args.scan_motion,
                                  args.fault_at, args.confirm_release, args.compact):
                    failures += 1
    print(f"{failures} unexpected outcomes (including launch/evaluation errors)")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
