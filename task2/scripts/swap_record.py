"""One directory per attempt. All distances below are sampled centre distances."""

import csv
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Trial:
    """Write the plan before moving and retain partial data even on interruption."""

    def __init__(self, directory, *, mode, strategy, robots, paths, minimum_m, details):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.start_ns = None
        self.end_ns = None
        if mode == "SIM" and os.environ.get("LAB8_WHEEL_MU"):
            details = dict(details, wheel_mu=float(os.environ["LAB8_WHEEL_MU"]))
        if os.environ.get("LAB8_SCAN_MOTION"):
            if (mode != "SIM" or not details.get("observe_sim")
                    or os.environ.get("ROS_LOCALHOST_ONLY") != "1"):
                raise ValueError("Scan motion is restricted to observed isolated SIM trials")
            details = dict(details, scan_motion=float(os.environ["LAB8_SCAN_MOTION"]))
        self.info = dict(
            mode=mode, strategy=strategy, robots=robots, minimum_m=minimum_m,
            recorded_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            details=details, success=False, reason="incomplete", duration_s=None,
        )
        write_json(self.directory / "plan.json", paths)
        write_json(self.directory / "summary.json", self.info)
        self.files = {}
        self.streams = {}
        self.states = dict(A="start", B="start")
        self.stats = {}
        self.previous = {}
        self.goals = {k: route[-1] for k, route in paths.items()}
        self.events = []
        self.stream("events", ["t_s", "agent", "event", "detail"])

    def feedback(self, stamp_ns, key, scan_age, odom_age, returns, score, wheel_error, pair=None):
        if self.start_ns is None or self.end_ns is not None:
            return
        if "feedback" not in self.streams:
            self.stream("feedback", ["t_s", "agent", "scan_age_s", "odom_age_s",
                                     "returns", "wall_fit", "wheel_map_delta_m",
                                     "pair_s", "pair_error_m", "pair_yaw_rad", "pair_points",
                                     "pair_rms_m", "pair_bad"])
        self.streams["feedback"].writerow([
            self.seconds(stamp_ns), key, scan_age, odom_age, returns, round(score, 5),
            round(wheel_error, 5), *(pair or ("",)*6)
        ])

    def stream(self, key, headers):
        file = (self.directory / f"{key}.csv").open("x", newline="", encoding="utf-8")
        self.files[key] = file
        self.streams[key] = csv.writer(file)
        self.streams[key].writerow(headers)

    def seconds(self, stamp_ns):
        return round((stamp_ns - self.start_ns) / 1e9, 6)

    def event(self, stamp_ns, agent, action, detail=""):
        if self.start_ns is None or self.end_ns is not None:
            return
        if agent in self.states:
            self.states[agent] = action
        row = [self.seconds(stamp_ns), agent, action, detail]
        self.streams["events"].writerow(row)
        self.files["events"].flush()
        self.events.append(row)

    def sample(self, stamp_ns, positions, *, source="tf"):
        if self.start_ns is None or self.end_ns is not None:
            return
        t = self.seconds(stamp_ns)
        a, b = positions["A"], positions["B"]
        if not all(math.isfinite(x) for x in (*a, *b)):
            raise ValueError("Non-finite position in telemetry")
        distance = math.dist(a, b)
        if source not in self.streams:
            self.stream(source, ["t_s", "ax", "ay", "bx", "by", "centre_m", "state_a", "state_b"])
            self.stats[source] = dict(samples=0, min_m=distance, min_at_s=t, max_gap_s=t,
                                      last_s=0.0, distance_m={"A": 0., "B": 0.})
        stats = self.stats[source]
        if t < stats["last_s"]:
            raise RuntimeError("Clock moved backwards during recording")
        if stats["samples"] and t == stats["last_s"]:
            return
        if distance < stats["min_m"]:
            stats["min_m"], stats["min_at_s"] = distance, t
        stats["max_gap_s"] = max(stats["max_gap_s"], t - stats["last_s"])
        stats["last_s"], stats["samples"] = t, stats["samples"] + 1
        if source in self.previous:
            for k, p in positions.items():
                stats["distance_m"][k] += math.dist(p, self.previous[source][k])
        self.previous[source] = dict(positions)
        self.streams[source].writerow([t, *a, *b, distance, self.states["A"], self.states["B"]])
        # The optional field viewer reads the existing TF trace, never robot topics.
        batch = 4 if source=="tf" and self.info["mode"]=="REAL" else 20
        if stats["samples"] % batch == 1:
            self.files[source].flush()

    def finish(self, stamp_ns, success, reason):
        self.end_ns = stamp_ns
        duration = self.seconds(stamp_ns) if self.start_ns is not None else None
        for source, stats in self.stats.items():
            stats["max_gap_s"] = round(max(stats["max_gap_s"], duration - stats["last_s"]), 6)
            stats["clearance_kept"] = stats["min_m"] >= self.info["minimum_m"]
            stats["end_error_m"] = {k: math.dist(self.previous[source][k], goal)
                                     for k, goal in self.goals.items()}
        if success and self.info["details"].get("observe_sim"):
            truth = self.stats.get("gazebo")
            if not truth or truth["max_gap_s"] > .5:
                success, reason = False, "Gazebo observation missing or a gap over 0.5 s"
            elif max(truth["end_error_m"].values()) > .10:
                success, reason = False, "Gazebo final centre error over 0.10 m"
        if success and ("tf" not in self.stats or not all(
            stats["clearance_kept"] for stats in self.stats.values()
        )):
            success, reason = False, "Missing position data or sampled clearance breach"
        if self.info["mode"] == "SIM":
            self.info["sim_origin_ns"] = self.start_ns
        self.info.update(duration_s=duration, success=success, reason=reason, **self.stats)
        for file in self.files.values():
            file.close()
        write_json(self.directory / "summary.json", self.info)
        return success
