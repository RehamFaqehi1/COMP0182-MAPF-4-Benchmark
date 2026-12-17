"""Optional Gazebo regression. Drop incoming sensor callbacks during a seek.
Only inside benchmark_gazebo_locate's private network. The command channel
remains intact. The independent judge measures Gazebo motion, never feeding
position to the controller. A pass requires the stop request, no pose
write, and stable independent ground truth and wheel feedback. The raw
instantaneous contact velocity is logged separately. Run: python3 task1/tests/gazebo_seek_faults.py
Add --near to replace a single range in one scan during each turn and
check the reported direction. No fabricated data is sent to a ROS topic.
"""

import itertools
import json
import math
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_gazebo_locate as bench

SCENES = ("scan", "odom", "camera", "all", "baseline")
ANCHORS = (1, 5, 6)  # Three reproducible cases where the survey permits a pivot.
# Angles in this simulated scanner, which faces forward 32 mm behind centre.
BEAMS = {1: (0, "正前方"), 5: (90, "正左侧"), 6: (-90, "正右侧")}


def settlement(trace, zero, *, pose=False):
    """Find the earliest continuously stable interval, using the entire tail.

    Require at least half a second at <=1 mm and <=0.5 deg total spread
    for the independent Gazebo poses. For rates, keep the original
    per-sample thresholds, even if the chassis itself is stationary.
    Times are the judge's monotonic reception times in seconds.
    """
    if zero is None:
        return None
    rows = [item for item in trace if item[0] >= zero]
    if (
        not rows
        or rows[0][0] - zero > 0.15
        or any(not all(math.isfinite(v) for v in x) for x in rows)
        or any(not 0 < y[0] - x[0] <= 0.15 for x, y in itertools.pairwise(rows))
    ):
        return None
    for i, r in enumerate(rows):
        if rows[-1][0] - r[0] < 0.5:
            return None
        tail = rows[i:]
        if pose:
            # The diagonal of the bounding box conservatively bounds
            # the maximum pairwise separation. Avoid a yaw wrap at pi.
            x, y, angle = zip(
                *[(t[1], t[2], math.remainder(t[3] - r[3], math.tau)) for t in tail]
            )
            if math.hypot(max(x) - min(x), max(y) - min(y)) <= 0.001 and max(
                angle
            ) - min(angle) <= math.radians(0.5):
                return r[0]
        elif all(abs(w) <= 0.025 and abs(v) <= 0.008 for _, w, v in tail):
            return r[0]
    return None


def exercise(scenes):
    bench.check_isolation()
    import locate
    from gazebo_msgs.msg import ModelStates
    from geometry_msgs.msg import Twist
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.publisher import Publisher
    from rclpy.qos import qos_profile_sensor_data

    original = bench.amcl_trial
    variants = bench.sideways_cases
    results = []

    def samples(rng, n):
        cases = list(variants(rng, max(ANCHORS)))
        for k in ANCHORS:
            label, pose = cases[k - 1]
            for name in scenes:
                yield label + "_" + name, pose.copy()

    def invoke(box, idx, *args, **kwargs):
        if not kwargs.get("seek"):
            return original(box, idx, *args, **kwargs)
        bench.check_isolation()
        case = scenes[idx % len(scenes)]
        anchor = ANCHORS[idx // len(scenes)]
        cut, commands, motion, poses, odom = [], [], [], [], []
        judge = Node("judge_interruption")

        def observe(msg):
            if bench.CAR in msg.name:
                t = msg.twist[msg.name.index(bench.CAR)]
                p = msg.pose[msg.name.index(bench.CAR)]
                q = p.orientation
                now = time.monotonic()
                motion.append((now, t.angular.z, math.hypot(t.linear.x, t.linear.y)))
                poses.append(
                    (
                        now,
                        p.position.x,
                        p.position.y,
                        math.atan2(
                            2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)
                        ),
                    )
                )

        judge.create_subscription(
            ModelStates, "/judge/model_states", observe, qos_profile_sensor_data
        )
        from nav_msgs.msg import Odometry

        def wheels(msg):
            v = msg.twist.twist
            odom.append(
                (time.monotonic(), v.angular.z, math.hypot(v.linear.x, v.linear.y))
            )

        judge.create_subscription(
            Odometry, f"/{bench.CAR}/odom", wheels, qos_profile_sensor_data
        )
        worker = SingleThreadedExecutor()
        worker.add_node(judge)
        thread = threading.Thread(target=worker.spin, daemon=True)
        publish = Publisher.publish

        def log_command(pub, msg):
            if isinstance(msg, Twist) and pub.topic_name == f"/{bench.CAR}/cmd_vel":
                commands.append(
                    (time.monotonic(), msg.angular.z, msg.linear.x, msg.linear.y)
                )
            return publish(pub, msg)

        def drop(key):
            consume = getattr(locate.Sensor, key)

            def callback(device, msg):
                if (
                    case == "beam"
                    and key == "scan"
                    and not cut
                    and device.pivot
                    and abs(device.pivot.angle) > 0.075
                ):
                    # Change only this subscriber's next sample. The real
                    # callback and all later samples run normally.
                    target = math.radians(BEAMS[anchor][0])
                    idx_beam = min(
                        range(len(msg.ranges)),
                        key=lambda j: abs(
                            math.remainder(
                                msg.angle_min + j * msg.angle_increment - target,
                                math.tau,
                            )
                        ),
                    )
                    msg.ranges[idx_beam] = 0.19
                    cut.append(time.monotonic())
                if (
                    case in (key, "all")
                    and device.pivot
                    and (cut or abs(device.pivot.angle) > 0.075)
                ):
                    if not cut:
                        cut.append(time.monotonic())
                    return
                return consume(device, msg)

            return callback

        thread.start()
        try:
            with ExitStack() as stack:
                for key in ("scan", "odom", "camera"):
                    stack.enter_context(patch.object(locate.Sensor, key, drop(key)))
                stack.enter_context(patch.object(Publisher, "publish", log_command))
                r = original(box, idx, *args, **kwargs)
                time.sleep(1.35)
        finally:
            worker.shutdown(timeout_sec=2.0)
            thread.join(timeout=2.0)
            judge.destroy_node()
        row = {
            "test": case,
            "anchor": anchor,
            "write": r["write"],
            "accepted": r["accepted"],
            "reason": r.get("reason", ""),
            "turn": r.get("view", {}).get("commanded"),
            "n_truth": len(motion),
        }
        if cut:
            origin = cut[0]
            (box / f"yaw_{anchor:02}_{case}.json").write_text(
                json.dumps(
                    {
                        "motion": motion,
                        "poses": poses,
                        "odom": odom,
                        "commands": commands,
                        "cut": origin,
                    }
                )
            )
            zero = [t for t, w, x, y in commands if not w and t >= origin]

            # Keep separate raw-velocity and encoder results as well as
            # the independent spread of Gazebo positions and headings.
            def since(stream, truth=False):
                t = settlement(stream, zero[0] if zero else None, pose=truth)
                return t - origin if t is not None else None

            row.update(
                zero_s=zero[0] - origin if zero else None,
                zeros=len(zero),
                raw_s=since(motion),
                encoders_s=since(odom),
                pose_s=since(poses, True),
                observed_s=poses[-1][0] - origin if poses else 0.0,
                peak=max(
                    (abs(w) for t, w, _ in motion if origin - 0.15 < t < origin),
                    default=0.0,
                ),
            )
            row["pass"] = bool(
                row["turn"]
                and not row["accepted"]
                and row["write"] == "none"
                and r["view"].get("zero_requests") == len(zero) == 5
                and row["peak"] > 0.05
                and row["zero_s"] < 0.7
                and row["encoders_s"] is not None
                and row["pose_s"] is not None
                and not any(x or y or (t >= zero[0] and w) for t, w, x, y in commands)
            )
            if case == "beam":
                degrees, direction = BEAMS[anchor]
                row.update(beam_deg=degrees, beam_m=0.19, expected=direction)
                row["pass"] = (
                    row["pass"]
                    and "车身" + direction in row["reason"]
                    and "共 1 束" in row["reason"]
                    and not any(t >= origin and w for t, w, _, _ in commands)
                )
        else:
            row["pass"] = bool(
                case == "baseline"
                and row["turn"]
                and row["accepted"]
                and row["write"] == "verified"
            )
        print("INTERRUPTION", row, flush=True)
        results.append(row)
        (box / "interruptions.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2)
        )
        return r

    with (
        patch.object(bench, "sideways_cases", samples),
        patch.object(bench, "amcl_trial", invoke),
    ):
        code = bench.main()
    return code or int(
        len(results) != len(scenes) * len(ANCHORS)
        or not all(i["pass"] for i in results)
    )


if __name__ == "__main__":
    near = "--near" in sys.argv[1:]
    if near:
        sys.argv.remove("--near")
    tests = ("beam", "baseline") if near else SCENES
    if sys.argv[1:2] == ["--private"]:
        sys.exit(exercise(tests))
    if len(sys.argv) > 1:
        sys.exit("Run without arguments or with --near. Private Gazebo only.")
    flags = ["--zenoh", "--seek", "--sideways", "--n", str(len(tests) * len(ANCHORS))]
    if near:
        flags.append("--near")
    sys.exit(bench.private_gazebo(__file__, flags))
