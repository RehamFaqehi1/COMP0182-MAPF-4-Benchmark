#!/usr/bin/env python3
"""Read-only analysis of one Task 2 series. No ROS imports or motion commands."""

import argparse
import csv
import json
import math
import re
from itertools import pairwise
from pathlib import Path

if __package__:
    from .benchmark_page import NAMES, render
else:
    from benchmark_page import NAMES, render

RESULTS = Path(__file__).resolve().parents[1] / "results"
ROBOTS = ("A", "B")
FIELDS = [
    "mode", "run_id", "algorithm", "outcome", "check", "eligible", "reference_id",
    "planning_s", "duration_s", "phases", "planned_m", "travelled_m", "min_separation_m",
    "cbs_expanded", "cbs_conflicts", "cbs_low_calls", "cbs_low_expanded",
    "max_goal_error_m", "samples", "max_gap_s", "map_sha256", "tolerance_m", "tolerance_deg",
] + [f"{k}_{suffix}" for k in "ab" for suffix in (
    "x_m", "y_m", "yaw_deg", "shift_m", "turn_deg", "goal_x_m", "goal_y_m", "goal_shift_m",
    "planned_m", "travelled_m", "goal_error_m", "speed_cap_mps",
)] + ["note"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, issue):
    if not condition:
        raise ValueError(issue)


def number(value):
    x = float(value)
    require(math.isfinite(x), "Non-finite measurement")
    return x


def xy(point):
    x, y = point
    return number(x), number(y)


def put_paths(row, paths, poses):
    for key in ROBOTS:
        k = key.lower()
        route = list(map(xy, paths[key]))
        x, y, yaw = map(number, poses[key])
        row.update({k+"_x_m": x, k+"_y_m": y, k+"_yaw_deg": math.degrees(yaw),
                    k+"_goal_x_m": route[-1][0], k+"_goal_y_m": route[-1][1],
                    k+"_planned_m": sum(math.dist(p, q) for p, q in pairwise(route))})
    row["planned_m"] = row["a_planned_m"] + row["b_planned_m"]


def solver_check(row, plan, *records):
    """Keep the original exercise CBS and mislabeled schedules out of the comparison."""
    search = plan.get("search", {})
    if row["algorithm"] != "doors_cbs":
        require("cbs" not in search and all(r.get("solver") != "cbs" for r in (plan, *records)),
                "CBS identity on a different planner")
        return
    require(all(r.get("solver") == "cbs" for r in (plan, *records)), "Missing CBS identity")
    stats = search.get("cbs", {})
    for key, minimum in (("expanded", 1), ("conflicts", 0), ("low_calls", 2), ("low_expanded", 0)):
        require(type(stats.get(key)) is int and stats[key] >= minimum, "Missing CBS search statistics")
        row["cbs_"+key] = stats[key]


def offline(row, path):
    data = read(path)
    row["algorithm"] = data["algorithm"]
    require(data["mode"] == "OFFLINE" and data["outcome"] == "PLAN_VALIDATED_NOT_EXECUTED"
            and row["algorithm"] in NAMES, "Invalid offline record")
    solver_check(row, data)
    routes = data["paths_m"]
    for k, peer in (("A", "B"), ("B", "A")):
        require(routes[k][0] == data["starts_xy_m"][k] and
                routes[k][-1] == data["goals_xy_m"][k] == data["starts_xy_m"][peer],
                "Plan endpoints differ from the requested swap")
    put_paths(row, routes, {k: (*routes[k][0], data["start_yaw_rad"][k]) for k in ROBOTS})
    row.update(phases=len(data["phases"]), planning_s=number(data["planning_time_s"]),
               map_sha256=data["planning_map_sha256"], trace=routes, outcome="PASS",
               controls=dict(map=data["planning_map_sha256"], frame=data["frame"],
                             resolution=data["resolution_m"], minimum=data["validation"]["minimum_m"]))


def first_poses(directory, sim):
    if sim:
        truth = read(directory.parent / "truth.json")
        for k in ROBOTS:
            require(len(truth[k]) >= 2 and 0 <= number(truth[k][0][0]) <= .5,
                    "Missing initial Gazebo observation")
        return {k: truth[k][0][1:4] for k in ROBOTS}
    # The supervisor records both headings before the first release.
    poses = {}
    with (directory / "door_tracking.csv").open(encoding="utf-8", newline="") as f:
        for entry in csv.DictReader(f):
            k = entry["agent"]
            if k in ROBOTS and k not in poses:
                require(0 <= number(entry["t_s"]) <= .5, "Missing initial heading")
                poses[k] = number(entry["yaw_rad"])
            if len(poses) == 2:
                break
    return poses


def measurements(row, directory, summary, sim, paths):
    source = "gazebo" if sim else "tf"
    poses = first_poses(directory, sim)
    trace = {k: [] for k in ROBOTS}
    with (directory / (source + ".csv")).open(encoding="utf-8", newline="") as f:
        for item in csv.DictReader(f):
            if not trace["A"]:
                start = number(item["t_s"])
                require(0 <= start <= .5 if sim else start == 0, "Missing initial position")
            for k in ROBOTS:
                prefix = k.lower()
                trace[k].append(xy([item[prefix+"x"], item[prefix+"y"]]))
    metrics = summary[source]
    require(len(trace["A"]) == metrics["samples"] >= 2, "Incomplete trajectory")
    if not sim:
        poses = {k: (*trace[k][0], poses[k]) for k in ROBOTS}
    put_paths(row, paths, poses)
    row.update(trace=trace, samples=metrics["samples"], max_gap_s=number(metrics["max_gap_s"]),
               duration_s=number(summary["duration_s"]), min_separation_m=number(metrics["min_m"]))
    for k in ROBOTS:
        row[k.lower()+"_travelled_m"] = number(metrics["distance_m"][k])
        row[k.lower()+"_goal_error_m"] = number(metrics["end_error_m"][k])
    row["travelled_m"] = row["a_travelled_m"] + row["b_travelled_m"]
    row["max_goal_error_m"] = max(row["a_goal_error_m"], row["b_goal_error_m"])
    require(row["max_gap_s"] <= .5, "Position sampling gap exceeds 0.5 s")
    require(row["duration_s"] > 0 and row["min_separation_m"] >= 0, "Invalid execution metrics")


def execution(row, root, group, results):
    sim = row["mode"] == "simulation"
    directory = root / "trial" if sim else root
    if sim:
        attempt = read(root / "attempt.json")
        row["algorithm"] = attempt["algorithm"]
        require(attempt["series"] == group and attempt["mode"] == "simulation"
                and attempt["run_id"] == root.name, "Attempt metadata mismatch")
        require(attempt["returncode"] is not None, "Recording in progress or interrupted")
        if attempt["returncode"]:
            row["note"] = f"Runner exited with code {attempt['returncode']}. Check the replay and logs."
        require(not attempt.get("error"), attempt.get("error"))
        report = read(root / "verification.json")
        require(report["planner"] == row["algorithm"], "Recorded planner mismatch")
        if report["success"] is not True:
            row.update(outcome="FAIL", note=report.get("reason") or "Simulator verification failed")
        plan_file = root / "survey.json"
    summary = read(directory / "summary.json")
    details = summary["details"]
    if not sim:
        row["algorithm"] = summary["strategy"]
        field = results / "field" / group
        profile = read(field / "profile.json")
        require(details["session"] == profile["session"] == group and profile["mode"] == "pair"
                and summary["robots"] == dict(zip(ROBOTS, profile["robots"], strict=True))
                and str(details["domain"]) == str(profile["domain"])
                and details["map_sha256"] == profile["map_sha256"], "Field session mismatch")
        plan_file = field / (row["algorithm"] + "_" + row["run_id"] + ".json")
    algorithm = row["algorithm"]
    expected = "relay" if sim and algorithm == "doors" else algorithm
    require(algorithm in NAMES and summary["strategy"] == expected
            and summary["mode"] == ("SIM" if sim else "REAL"), "Wrong trial mode or method")
    require(summary.get("reason") != "incomplete", "Trial did not finish recording")
    if summary["success"] is not True:
        row.update(outcome="FAIL", note=summary.get("reason") or "Trial did not finish")
    plan = read(plan_file)
    solver_check(row, plan, details, *([report] if sim else []))
    paths = read(directory / "plan.json")
    robots = summary["robots"]
    require(plan["planner"] == algorithm and plan["robots"] == robots
            and plan["mode"] == summary["mode"] and plan["map_sha256"] == details["map_sha256"]
            and all(paths[k] == plan["paths_m"][robots[k]] for k in ROBOTS),
            "Reviewed plan and run differ")
    require("both_maps" in plan["search"] and "detours" not in plan
            and not details.get("fault") and not details.get("delay_s"), "Use standard paired costmaps")
    row.update(phases=len(details["relay"]["phases"]), map_sha256=details["map_sha256"])
    controls = {"robots": robots, "minimum": summary["minimum_m"]}
    for key in ("map_sha256", "domain", "controller_mps", "bay_stop", "pivot_goal_m"):
        controls[key] = details[key]
    for k in ROBOTS:
        row[k.lower()+"_speed_cap_mps"] = number(details["controller_mps"][robots[k]])
    if sim:
        require(report["both_maps"] and report["diagonal"] and not report["detour"],
                "Expected the diagonal dual-costmap experiment")
        controls.update(zenoh=attempt["zenoh"], wheel_mu=details.get("wheel_mu"),
                        scan_motion=details.get("scan_motion"))
        for key in ("starts", "inset_cm", "b_yaw_deg", "placement_hint", "rmw", "local_grid_m"):
            controls[key] = report[key]
    else:
        require(details["both_maps"] is True, "Physical plan needs both live costmaps")
    # The older simulator plan_s includes compression and survey preparation.
    # Use the same timed door_lanes.plan call in every mode, or leave it blank.
    if "planner_elapsed_s" in plan["search"]:
        row["planning_s"] = number(plan["search"]["planner_elapsed_s"])
    measurements(row, directory, summary, sim, paths)
    require(summary["success"] is not True or summary["gazebo" if sim else "tf"]["clearance_kept"] is True,
            "Clearance check inconsistent")
    row["controls"] = controls
    if row["outcome"] != "FAIL":
        row["outcome"] = "PASS"


def compare(rows, tolerance_m, tolerance_deg):
    """Use the first complete passing run as a fixed reference, even after retries."""
    ref = next((r for r in rows if r["outcome"] == "PASS"), None)
    for r in rows:
        r.update(check="UNKNOWN", eligible=False, tolerance_m=tolerance_m, tolerance_deg=tolerance_deg,
                 reference_id=ref["run_id"] if ref else None)
        if ref is None or "controls" not in r:
            continue
        differences = [name for name in ref["controls"] if ref["controls"][name] != r["controls"].get(name)]
        for k in "ab":
            for label, suffix in (("", "start"), ("goal_", "goal")):
                delta = math.hypot(*(r[k+"_"+label+c+"_m"] - ref[k+"_"+label+c+"_m"] for c in "xy"))
                r[k+"_"+label+"shift_m"] = delta
                if delta > tolerance_m + 1e-12:
                    differences.append(k.upper()+" "+suffix)
            angle = abs(math.remainder(r[k+"_yaw_deg"] - ref[k+"_yaw_deg"], 360))
            r[k+"_turn_deg"] = angle
            if angle > tolerance_deg + 1e-12:
                differences.append(k.upper()+" heading")
        r["check"] = "MISMATCH" if differences else ("REFERENCE" if r is ref else "MATCH")
        r["eligible"] = r["outcome"] == "PASS" and not differences
        if differences:
            r["note"] = (r["note"] + " Different " + ", ".join(differences) + ".").strip()
    return {r["algorithm"] for r in rows if r["eligible"]} == set(NAMES)


def collect(results, mode, group, trials):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", group), "Provide a group name such as swap1")
    base = results / "benchmark"
    if mode == "physical":
        require(trials and len(set(trials)) == len(trials) and
                all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,31}", t) for t in [group, *trials]),
                "Supply unique physical trial IDs in run order")
        files = [(t, results / "runs" / f"REAL_{group}_{t}") for t in trials]
        dest = base / "_physical" / group
    elif mode == "simulation":
        dest = base / group
        files = [(p.name, p) for p in sorted(dest.glob("[0-9]*")) if p.is_dir()]
    else:
        dest = base / "_offline" / group
        files = [(p.stem, p) for p in sorted(dest.glob("[0-9]*.json"))]
    require(files, f"No {mode} records for {group}. Check the series name and mode.")
    rows = []
    for identifier, path in files:
        row = dict(mode=mode, run_id=identifier, algorithm="Unknown", outcome="INCOMPLETE", note="")
        try:
            if mode == "offline":
                offline(row, path)
            else:
                execution(row, path, group, results)
        except (OSError, KeyError, ValueError, TypeError, IndexError, AttributeError, OverflowError, csv.Error) as e:
            row["note"] = (row["note"] + f" Evidence missing or invalid ({e})").strip()
            if row["outcome"] != "FAIL":
                row["outcome"] = "INCOMPLETE"
            row.pop("controls", None)
        rows.append(row)
    return dest, rows


def write(dest, rows, group, mode, tolerance_m, tolerance_deg):
    matched = compare(rows, tolerance_m, tolerance_deg)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            # Keep text supplied by runners and exception messages literal in spreadsheets.
            writer.writerow({k: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                             else v for k, v in row.items()})
    page = render(rows, group, mode, tolerance_m, tolerance_deg, matched)
    (dest / "comparison.html").write_text(page, encoding="utf-8")
    for r in rows:
        print(r["run_id"], r["algorithm"], r["outcome"], r["check"], r["note"])
    missing = [label for algorithm, label in NAMES.items()
               if not any(r["eligible"] and r["algorithm"] == algorithm for r in rows)]
    print("Matched passes from all four planners." if matched else "Still needed  " + ", ".join(missing))
    print(dest / "comparison.csv", dest / "comparison.html", sep="\n")
    return matched


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--series", default="")
    p.add_argument("--session", default="")
    p.add_argument("--trials", default="", help="Space-separated physical IDs in quotes, in run order")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--tolerance-m", type=float, default=.02)
    p.add_argument("--tolerance-deg", type=float, default=5.)
    args = p.parse_args(argv)
    if (bool(args.series) == bool(args.session) or bool(args.session) != bool(args.trials)
            or (args.session and args.offline)):
        p.error('Use SERIES=swap1 or SESSION=duo1 TRIALS="r01 r02 r03"')
    mode = "offline" if args.offline else ("physical" if args.session else "simulation")
    group = args.session or args.series
    try:
        m, deg = (0., 0.) if args.offline else (number(args.tolerance_m), number(args.tolerance_deg))
        require(m >= 0 and 0 <= deg <= 180, "Invalid matching tolerance")
        dest, rows = collect(RESULTS, mode, group, args.trials.split())
        write(dest, rows, group, mode, m, deg)
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
