"""Audit paired run folders, tabulate all attempts and create a portable replay.

Offline only, independent of ROS. Example from the Lab 8 directory:
python3 scripts/compare_swaps.py --out results/review results/normal results/delayed
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics as stats
import sys
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.passing_plan import LAB, map_data
from scripts.sim_inputs import read_arena

ORDER = ["cbs", "barrier", "adaptive", "rolling", "cbs_fine", "joint",
         "relay_sync", "relay", "relay_map_sync", "relay_map", "doors", "doors_sync",
         "reservation", "parking", "doors_cbs"]
LABELS = dict(cbs="CBS", barrier="Both stop", adaptive="Progress", rolling="Rolling", cbs_fine="CBS + trim", joint="Joint A*")
LABELS.update(doors="Doors | conflict", doors_sync="Doors | sync", relay_sync="Legs | sync", relay="Legs | conflict",
              relay_map_sync="Pivots | sync", relay_map="Pivots | conflict",
              reservation="Reservation-based", parking="Parking-and-Wait", doors_cbs="CBS + A*")
AGENTS = ("A", "B")
COLORS = ("#008572", "#d16829")
PALETTE = dict(zip(ORDER, ("#67748a", "#547bb0", "#027b73", "#c85d23", "#7850a0", "#3465cd",
                           "#b78430", "#093c87", "#a95338", "#197753", "#5e4bad", "#a55871",
                           "#176d89", "#a74715", "#9c2566"), strict=True))
INK = "#17364b"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_rows(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def transform(scene, x, y):
    tx, ty, yaw = scene["pose"]
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x - tx) * c + (y - ty) * s, -(x - tx) * s + (y - ty) * c]


def scene_for(file, mode):
    grid, checksum = map_data(file)
    if mode == "SIM" and checksum == map_data(LAB / "maps/arena.yaml")[1]:
        pose, walls = read_arena(LAB / "worlds/arena.world")
        return dict(pose=pose, walls=walls, unknown=[], checksum=checksum,
                    box=[0, 0, max(w[2] for w in walls), max(w[3] for w in walls)])
    r = grid.resolution
    x0, y0 = grid.origin.position.x, grid.origin.position.y
    walls, unknown = [], []
    for j in range(grid.height):
        row = grid.costs[j * grid.width:(j + 1) * grid.width]
        i = 0
        while i < len(row):
            start = i
            i += 1
            while i < len(row) and row[i] == row[start]:
                i += 1
            if row[start]:
                (walls if row[start] == 254 else unknown).append(
                    [x0 + start * r, y0 + j * r, x0 + i * r, y0 + (j + 1) * r])
    return dict(pose=(0, 0, 0), walls=walls, unknown=unknown, checksum=checksum,
                box=[x0, y0, x0 + grid.width * r, y0 + grid.height * r])


def trace(file, scene):
    if not file.is_file():
        return []
    rows = []
    with file.open(encoding="utf-8", newline="") as f:
        for data in csv.DictReader(f):
            t, ax, ay, bx, by, gap = [float(data[k]) for k in ("t_s", "ax", "ay", "bx", "by", "centre_m")]
            if not all(math.isfinite(v) for v in (t, ax, ay, bx, by, gap)):
                raise ValueError(f"Non-finite sample in {file}")
            if (rows and t <= rows[-1][0]) or t < 0:
                raise ValueError(f"Invalid timeline in {file}")
            if abs(math.hypot(ax - bx, ay - by) - gap) > 1e-6:
                raise ValueError(f"Centre distance disagrees with coordinates in {file}")
            rows.append([t, *transform(scene, ax, ay), *transform(scene, bx, by), gap])
    return rows


def path_length(path):
    return sum(math.dist(a, b) for a, b in pairwise(path))


def measure(rows, duration, plan):
    """Recompute from CSV, including the head/tail gaps and both end errors."""
    if not rows:
        return {}
    closest = min(rows, key=lambda row: row[5])
    times = [0.0, *(row[0] for row in rows), duration]
    if duration is not None and duration < rows[-1][0] - 1e-5:
        raise ValueError("Run ended before its final sample")
    out = dict(min_m=closest[5], min_at_s=closest[0], samples=len(rows),
               max_gap_s=max(b - a for a, b in pairwise(times) if b is not None))
    for i, k in enumerate(AGENTS):
        travelled = [row[i * 2 + 1:i * 2 + 3] for row in rows]
        out[f"path_{k}_m"] = path_length(travelled)
        out[f"error_{k}_m"] = math.dist(travelled[-1], plan[k][-1])
    return out


def audit(metadata, measured, name):
    """Never turn a partial or inconsistent record into a successful trial."""
    for field in ("min_m", "min_at_s", "samples", "max_gap_s"):
        if field in metadata and (not measured or abs(metadata[field] - measured[field]) > 1e-5):
            raise ValueError(f"{name} inconsistent {field}")
    for k in AGENTS:
        for source, field in (("distance_m", "path"), ("end_error_m", "error")):
            if k in metadata.get(source, {}) and abs(
                    metadata[source][k] - measured[f"{field}_{k}_m"]) > 1e-5:
                raise ValueError(f"{name} inconsistent {source} for {k}")


def read_events(file):
    if not file.exists():
        return []
    with file.open(encoding="utf-8", newline="") as f:
        return [[float(row["t_s"]), row["agent"], row["event"], row["detail"]]
                for row in csv.DictReader(f)]


def event_time(events, what):
    return next((e[0] for e in events if e[2] == what), None)


def relay_timing(events, certificate, complete):
    """Audit release order, then replay only the precedence constraints.

    A leg costs move -> confirmed arrival, including any injected delay
    immediately before that move. A stationary phase costs zero. The two
    replays reuse *this* run's leg times, not another robot's measurements.
    They omit scheduler overhead and are not measured time savings.
    """
    blank = dict.fromkeys(("wait_A_s", "wait_B_s", "early_legs", "max_lead_s",
                           "sync_replay_s", "progress_replay_s", "release_opportunity_s"))
    needs = (certificate or {}).get("needs")
    if not complete or not needs or not events:
        return blank
    n = len(needs["A"])
    if not n or len(needs["B"]) != n:
        raise ValueError("Incomplete relay certificate")
    costs = {k: [] for k in AGENTS}
    replay = {k: [0.] for k in AGENTS}
    finish = {k: [0.] for k in AGENTS}
    waiting, active, delays, advances = {}, {}, {}, []
    waited = dict.fromkeys(AGENTS, 0.)
    last = 0.
    for t, k, what, detail in events:
        if k not in AGENTS or what not in ("move", "wait", "arrived", "hold_done", "delay"):
            continue
        if not math.isfinite(t) or t < last:
            raise ValueError("Out-of-order relay timestamps")
        last = t
        peer = "B" if k == "A" else "A"
        i, j = len(costs[k]), len(costs[peer])
        if i >= n or (what == "arrived") != (k in active):
            raise ValueError(f"Unexpected relay event: {k} {what} {detail}")
        if what == "wait":
            waiting.setdefault(k, t)
            continue
        waited[k] += t - waiting.pop(k, t)
        required = needs[k][i]
        if type(required) is not int or not 0 <= required <= j:
            raise ValueError(f"Unconfirmed dependency: {k} {i + 1} needs {peer} {required}")
        if what == "delay":
            if k in delays:
                raise ValueError("Duplicate delay")
            delays[k] = t
            continue
        if what == "move":
            if detail != f"{i + 1} after {peer} {j}":
                raise ValueError(f"Move disagrees with confirmed progress: {k} {detail}")
            active[k] = delays.pop(k, t)
            if j < i:
                advances.append((peer, i, t))
            continue
        if detail != str(i + 1) or k in delays:
            raise ValueError(f"Relay phase mismatch: {k} {what} {detail}")
        duration = t - active.pop(k) if what == "arrived" else 0.
        costs[k].append(duration)
        finish[k].append(t)
        # Completion order is topological, even when a hold requires the
        # peer's *current* phase, not just its previous one.
        replay[k].append(max(replay[k][-1], replay[peer][required]) + duration)
    if any(len(row) != n for row in costs.values()):
        raise ValueError("Missing confirmed relay arrival")
    sync = sum(max(a, b) for a, b in zip(costs["A"], costs["B"]))
    progress = max(row[-1] for row in replay.values())
    lead = max((finish[peer][i] - t for peer, i, t in advances), default=0.)
    return dict(wait_A_s=round(waited["A"], 4), wait_B_s=round(waited["B"], 4),
                early_legs=len(advances), max_lead_s=round(lead, 4),
                sync_replay_s=round(sync, 4), progress_replay_s=round(progress, 4),
                release_opportunity_s=round(sync - progress, 4))


def response(fault, ok, events, reason, safe, method):
    if not fault:
        return None
    if not safe or event_time(events, "inject") is None:
        return False
    if fault == "blink":
        return ok and event_time(events, "restored") is not None
    if fault == "short_stop":
        if method == "cbs_fine":
            return ok and sum(e[2] == "adjusted" for e in events) == 1
        return not ok and "settled at step 1" in reason and event_time(events, "stop_observed") is not None
    expected = {"wifi": "Lost fresh", "blackout": "Lost fresh",
                "slip": "wheel/map displacement mismatch", "laser": "LaserScan/map mismatch"}
    stop = "stop_unconfirmed" if fault == "blackout" else "stop_observed"
    return (not ok and fault in expected and expected[fault] in reason
            and "cancellation unconfirmed" not in reason
            and event_time(events, "abort") is not None and event_time(events, stop) is not None)


def scan_limit(settings):
    """Early pilot used a fixed 0.14 rad check, later trials log the value."""
    v = settings.get("scan_motion")
    return .14 if v is True else (v or None)


def crossing_events(fault, events):
    """What was dispatched while odometry was actually hidden?

    Distinguish a decision from movement and use event order to resolve events
    logged during the same /clock tick. Never count a failed startup as a hold.
    """
    lost = False
    sent = released = None
    proposal = confirmed = None
    for t, agent, event, _ in events:
        if event == "propose":
            proposal = t
        elif event == "withdraw":
            proposal = None
        elif event == "confirm" and proposal is not None:
            confirmed = t - proposal
        elif event == "inject" and fault in ("wifi", "blackout"):
            lost, sent, released = True, False, False
        elif event == "restored":
            lost = False
        elif lost and event == "release":
            released = True
        elif lost and event == "exit" and agent in AGENTS:
            sent = True
    return dict(exit_during_loss=sent, release_during_loss=released, confirm_delay_s=confirmed)


def injection_time(fault, value):
    return (3. if value is None else value) if fault and fault != "short_stop" else None


def attempts(root):
    """Keep each declared trial, including startup failures and missing output."""
    if (root / "manifest.json").is_file():
        cfg = read_json(root / "manifest.json")["settings"]
        for j in range(cfg["repeats"]):
            for i, method in enumerate(cfg["strategies"][::(-1 if j % 2 else 1)]):
                for fault in cfg.get("faults") or [None]:
                    name = f"{j+1:02d}_{i+1}_{method}" + (f"_{fault}" if fault else "")
                    path = root / name
                    yield (root.name + "/" + name, path / "trial",
                           dict(mode="SIM", strategy="cbs" if method == "cbs_delay" else method, fault=fault or "",
                                delay_s=cfg["delay"] if method != "cbs" else 0,
                                step=(6 if method == "cbs_delay" or
                                      (method in ("relay","relay_sync") and cfg["delay"])
                                      else int(method.startswith("relay_map") and bool(cfg["delay"]))),
                                cap=cfg.get("cap") or .25,
                                wheel_mu=cfg.get("wheel_mu"), scan_motion=scan_limit(cfg), trial_no=j + 1,
                                confirm_release=cfg.get("confirm_release", False),
                                compact=cfg.get("compact", False),
                                fault_at_s=injection_time(fault, cfg.get("fault_at"))))
    else:
        if (root / "trial" / "summary.json").is_file():
            root = root / "trial"
        if not (root / "summary.json").is_file():
            raise ValueError(f"Supply a benchmark or an individual run directory: {root}")
        meta = read_json(root / "summary.json")
        d = meta["details"]
        caps = set(d.get("controller_mps", {}).values())
        if len(caps) > 1:
            raise ValueError("Controller limits differ between robots. Examine the record separately.")
        yield (root.parent.name if root.name == "trial" else root.name, root,
               dict(mode=meta["mode"], strategy=meta["strategy"], fault=d.get("fault") or "",
                    delay_s=d.get("delay_s", 0), step=d.get("delay_b_step") or 0,
                    cap=next(iter(caps), None), wheel_mu=d.get("wheel_mu"), scan_motion=scan_limit(d), trial_no=1,
                    confirm_release=d.get("confirm_release", False),
                    compact=d.get("compact", False),
                    fault_at_s=injection_time(d.get("fault"), d.get("fault_at_s"))))


def diagnostics(track, tf, walls, events):
    """Extra checks, not inputs to control or claims of continuous safety.

    Linear relative motion tests between adjacent samples only. Report actual
    sampled wall distances to the known rectangles. Compare pose streams only
    on the same logged tick. No alignment across gaps or offset clocks.
    """
    linear = min((r[5] for r in track), default=None)
    for r, s in pairwise(track):
        if s[0] - r[0] > .5:
            continue
        dx, dy = r[1]-r[3], r[2]-r[4]
        ux, uy = s[1]-s[3]-dx, s[2]-s[4]-dy
        norm = ux*ux + uy*uy
        if norm > 0:
            u = min(1., max(0., -(dx*ux+dy*uy)/norm))
            linear = min(linear, math.hypot(dx+u*ux, dy+u*uy))
    wall = min((math.hypot(max(0., x0-x, x-x1), max(0., y0-y, y-y1))
                for r in track for x,y in (r[1:3], r[3:5]) for x0,y0,x1,y1 in walls), default=None)
    poses = {r[0]:r for r in tf}
    differences = [math.hypot(r[i]-poses[r[0]][i], r[i+1]-poses[r[0]][i+1])
                   for r in track if r[0] in poses for i in (1,3)]
    a_wait = next((t for t,k,act,_ in events if k == "A" and act == "wait"), None)
    gate = event_time(events,"release")
    abort = event_time(events, "abort")
    halt = event_time(events, "stop_observed")
    return dict(linear_min_m=linear, nearest_wall_centre_m=wall,
                matched_pose_pairs=len(differences)//2,
                max_pose_difference_m=max(differences, default=None),
                wait_A_to_release_s=gate-a_wait if gate is not None and a_wait is not None else None,
                cancel_to_still_s=halt-abort if halt is not None and abort is not None else None)


def read_run(identifier, path, cfg, scene):
    meta_file = path / "summary.json"
    meta = read_json(meta_file) if meta_file.exists() else {}
    d = meta.get("details", {})
    if meta:
        if (meta["mode"] != cfg["mode"] or meta["strategy"] != cfg["strategy"] or
                (d.get("fault") or "") != cfg["fault"] or d.get("delay_s", 0) != cfg["delay_s"]
                or (d.get("delay_b_step") or 0) != cfg["step"] or d.get("wheel_mu") != cfg.get("wheel_mu")
                or scan_limit(d) != scan_limit(cfg)
                or d.get("confirm_release", False) != cfg.get("confirm_release", False)
                or d.get("compact", False) != cfg.get("compact", False)
                or injection_time(d.get("fault"), d.get("fault_at_s")) !=
                   injection_time(cfg.get("fault"), cfg.get("fault_at_s"))):
            raise ValueError(f"{identifier} differs from its declared treatment")
        if d.get("map_sha256") != scene["checksum"]:
            raise ValueError(f"{identifier} map mismatch. Pass the original --map.")
        if any(abs(value - cfg["cap"]) > 1e-6 for value in d.get("controller_mps", {}).values()):
            raise ValueError(f"{identifier} controller speed differs from its declared treatment")
    plan = ({k: [transform(scene, x, y) for x, y in route]
             for k, route in read_json(path / "plan.json").items()} if meta else {})
    def points(key):
        return {k: transform(scene, *v) for k, v in d.get(key, {}).items()}
    events = read_events(path / "events.csv")
    duration = meta.get("duration_s")
    tf, gz = (trace(path / (s + ".csv"), scene) for s in ("tf", "gazebo"))
    if cfg["mode"] == "REAL" and gz:
        raise ValueError("Gazebo observations in a physical record")
    source = "gazebo" if gz or d.get("observe_sim") or (not meta and cfg["mode"] == "SIM") else "tf"
    measures = {"gazebo": measure(gz, duration, plan), "tf": measure(tf, duration, plan)}
    for key, observed in measures.items():
        audit(meta.get(key, {}), observed, identifier + "/" + key)
    m = measures[source]
    ok = bool(meta.get("success", False))
    minimum = meta.get("minimum_m")
    clearance = bool(m and m["min_m"] >= minimum)
    if ok and (not duration or not clearance or not tf or measures["tf"]["min_m"] < minimum
               or (source == "gazebo" and (m["max_gap_s"] > .5 or
                   max(m[f"error_{k}_m"] for k in AGENTS) > .10))):
        raise ValueError(f"{identifier} success conflicts with the trajectory")
    reason = meta.get("reason", "")
    state = "complete" if ok else "aborted" if duration is not None else "preflight"
    if not meta:
        fail = path.parent / "failure.txt"
        if fail.exists():
            hint = fail.read_text(encoding="utf-8", errors="replace").split(" See ")[0]
            # Don't embed local user names or absolute log paths in the replay.
            reason = hint if re.fullmatch(r"[a-zA-Z0-9 ._-]{1,64}", hint) else "No complete run record"
            state = "startup"
        else:
            state, reason = "missing", "No trial or failure record"
    inj, abort = event_time(events, "inject"), event_time(events, "abort")
    stop = next((e[2] for e in events if e[2] in ("stop_observed", "stop_unconfirmed")), "")
    r = dict(run=identifier, **cfg, source=source, status=state, success=ok, reason=reason,
             duration_s=duration, threshold_m=minimum, min_m=m.get("min_m"),
             min_at_s=m.get("min_at_s"), max_gap_s=m.get("max_gap_s"),
             samples=m.get("samples", 0), tf_min_m=measures["tf"].get("min_m"),
             tf_gap_s=measures["tf"].get("max_gap_s"), release_s=event_time(events, "release"),
             proposed_s=event_time(events, "propose"), confirmed_s=event_time(events, "confirm"),
             handovers=sum(e[2] == "handover" for e in events), inject_s=inj,
             response_s=abort - inj if None not in (inj, abort) else None, stop=stop,
             expected=response(cfg["fault"], ok, events, reason, clearance, cfg["strategy"]),
             swept_m=d.get("swept_m"), map_sha256=d.get("map_sha256"))
    r["both_maps"] = bool(d.get("both_maps", False))
    for k in AGENTS:
        r.update({f"planned_{k}_m": path_length(plan[k]) if plan else None,
                  f"path_{k}_m": m.get(f"path_{k}_m"), f"error_{k}_m": m.get(f"error_{k}_m")})
    r.update(crossing_events(cfg["fault"], events))
    r.update(relay_timing(events, d.get("relay"), ok))
    r.update(diagnostics(gz if source == "gazebo" else tf, tf if gz else [], scene["walls"], events))
    return dict(row=r, plan=plan, bays=points("bays"), cuts=points("cuts"), events=events,
                track=gz if source == "gazebo" else tf, tf=tf if source == "gazebo" else [])


def group_rows(records):
    groups = defaultdict(list)
    keys = ["mode", "source", "strategy", "cap", "delay_s", "step", "fault"]
    if any(r["row"].get("both_maps") for r in records):
        keys.append("both_maps")
    if any(r["row"].get("confirm_release") for r in records):
        keys.append("confirm_release")
    if any(r["row"].get("fault_at_s") not in (None, 3.) for r in records):
        keys.append("fault_at_s")
    if any(r["row"].get("wheel_mu") is not None for r in records):
        keys.append("wheel_mu")
    if any(r["row"].get("scan_motion") for r in records):
        keys.append("scan_motion")
    for rec in records:
        row = rec["row"]
        groups[tuple(row[k] for k in keys)].append(row)
    rows = []
    for key, attempts_ in groups.items():
        success = [r for r in attempts_ if r["success"]]
        times = [r["duration_s"] for r in success]
        gaps = [r["min_m"] for r in success]
        observed = [r["min_m"] for r in attempts_ if r["min_m"] is not None]
        fault = attempts_[0]["fault"]
        losses = [r["exit_during_loss"] for r in attempts_ if r.get("exit_during_loss") is not None]
        holds = [r["confirm_delay_s"] for r in success if r.get("confirm_delay_s") is not None]
        rows.append(dict(zip(keys, key), attempts=len(attempts_), completed=len(success),
                         started=sum(r["duration_s"] is not None for r in attempts_),
                         missing=sum(r["status"] == "missing" for r in attempts_),
                         success_rate=len(success) / len(attempts_),
                         median_s=stats.median(times) if times else None, min_s=min(times, default=None),
                         max_s=max(times, default=None), median_gap_m=stats.median(gaps) if gaps else None,
                         worst_gap_m=min(observed, default=None), observed=len(observed),
                         responses_ok=sum(bool(r["expected"]) for r in attempts_) if fault else None,
                         odom_losses=len(losses), exits_during_loss=sum(losses) if losses else None,
                         median_confirm_delay_s=stats.median(holds) if holds else None))
    return rows


def representative(runs):
    ok = [r for r in runs if r["row"]["success"] and r["track"]]
    if not ok:
        return next((r for r in runs if r["track"]), None)
    median = stats.median(r["row"]["duration_s"] for r in ok)
    return min(ok, key=lambda r: (abs(r["row"]["duration_s"] - median), r["row"]["run"]))


def select_examples(records):
    # Single treatment per comparison. Do not compare different limits or delays by default.
    first = next((r["row"] for r in records if not r["row"]["fault"] and r["track"]), None)
    if not first:
        return [r for r in records if r["track"]][:4]
    match = [r for r in records if all(r["row"][k] == first[k]
             for k in ("cap", "delay_s", "step", "fault", "source"))]
    return [r for r in (representative([x for x in match if x["row"]["strategy"] == m])
              for m in ORDER) if r is not None]


def draw_scene(ax, scene):
    from matplotlib.patches import Rectangle
    for kind, color in (("unknown", "#e5ecee"), ("walls", "#a1b2bc")):
        for x0, y0, x1, y1 in scene[kind]:
            ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, linewidth=0, fc=color))
    x0, y0, x1, y1 = scene["box"]
    ax.set(xlim=(x0-.07, x1+.07), ylim=(y0-.07, y1+.07), aspect="equal")
    ax.tick_params(labelsize=8, length=0, colors="#516979", pad=2)
    for s in ax.spines.values():
        s.set_visible(False)


def figures(out, scene, records, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                         "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "xtick.color": "#496476", "ytick.color": "#496476",
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.edgecolor": "#ccd6dd", "pdf.fonttype": 42})

    def save(fig, stem):
        for extension in ("png", "pdf"):
            fig.savefig(out / f"{stem}.{extension}", dpi=190, facecolor="white",
                        bbox_inches="tight", pad_inches=.09)
        plt.close(fig)

    choices = select_examples(records)
    if not choices:
        return
    (out / "examples.txt").write_text("".join(r["row"]["run"] + "\n" for r in choices),
                                      encoding="utf-8")
    n = len(choices)
    cols = min(n, 2)
    rows = math.ceil(n / cols)
    source = "Gazebo" if choices[0]["row"]["source"] == "gazebo" else "map TF"
    label = f"{choices[0]['row']['mode']}  /  {source}"
    if choices[0]["row"].get("scan_motion"):
        label += f"  /  scan pairs {choices[0]['row']['scan_motion']:g} rad"
    if choices[0]["row"].get("wheel_mu") is not None:
        label += f"  /  B ODE mu {choices[0]['row']['wheel_mu']:g}"
    has_truth = any(r["tf"] for r in choices)
    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 3.95 * rows + .40),
                             squeeze=False)
    for ax, record in zip(axes.flat, choices):
        r = record["row"]
        draw_scene(ax, scene)
        for i, (k, color) in enumerate(zip(AGENTS, COLORS)):
            route = record["plan"][k]
            xx, yy = zip(*route)
            ax.plot(xx, yy, color=INK, ls="--", lw=1.45, zorder=2)
            x, y = zip(*[row[1+2*i:3+2*i] for row in record["track"]])
            ax.plot(x, y, lw=2.5, color=color, alpha=.86, zorder=3)
            if record["tf"]:
                xf, yf = zip(*[row[1+2*i:3+2*i] for row in record["tf"]])
                ax.plot(xf, yf, lw=1.0, color="#713682", ls=":", zorder=4)
            if k in record["bays"]:
                ax.scatter(*record["bays"][k], s=68, color=color, marker="D",
                           facecolors="none", edgecolors=color, zorder=5)
            ax.text(xx[0], yy[0] + .27, k, ha="center", va="center", fontsize=10, weight="bold",
                    color=color, zorder=6, bbox=dict(fc="white", ec="none", pad=.7))
            ax.scatter(xx[0], yy[0], marker="o", s=50, color=color, edgecolors="white", zorder=6)
            ax.scatter(x[-1], y[-1], marker="x", s=40, color=color, linewidth=1.6, zorder=7)
        end = f"{r['duration_s']:.1f} s" if r["success"] else "incomplete"
        ax.set_title(f"{LABELS[r['strategy']]}    /    {end}    /    {r['min_m']:.3f} m", size=11,
                     loc="left", weight="bold", pad=7)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    key = [Line2D([], [], color=INK, ls="--", label="Plan"),
           Line2D([], [], color=COLORS[0], lw=2.5, label="Robot A"),
           Line2D([], [], color=COLORS[1], lw=2.5, label="Robot B")]
    if has_truth:
        key.append(Line2D([], [], color="#713682", ls=":", label="TF"))
    fig.legend(handles=key, ncol=len(key), loc="lower center", frameon=False, fontsize=9)
    fig.text(.04, .99, label + "  /  arena axes (m)  /  circle = start, cross = end",
             fontsize=9 if cols == 2 else 7, va="top")
    fig.tight_layout(rect=(0, .055, 1, .97), h_pad=1.6)
    save(fig, "paths")

    fig, ax = plt.subplots(figsize=(9.2, 3.5))
    threshold = choices[0]["row"]["threshold_m"]
    ax.axhspan(0, threshold, color="#fbeae7")
    ax.axhline(threshold, color="#ad4142", lw=1.2, ls="--", label=f"Envelope {threshold:.3f} m")
    for record in choices:
        r = record["row"]
        m = r["strategy"]
        t = [p[0] for p in record["track"]]
        d = [p[5] for p in record["track"]]
        ax.plot(t, d, color=PALETTE[m], label=LABELS[m], lw=1.8)
        ax.scatter(r["min_at_s"], r["min_m"], s=36, color=PALETTE[m], zorder=5, edgecolors="white")
    ax.set(xlabel="Elapsed time (s)", ylabel="Centre separation (m)", xlim=(0, None), ylim=(0, None))
    ax.yaxis.grid(color="#d2dfe2", alpha=.6)
    ax.set_title(label + "    /    Sampled centre distance", loc="left", size=12, weight="bold")
    ax.legend(ncol=5, fontsize=9, loc="upper left", bbox_to_anchor=(0, -.18),
              frameon=False, columnspacing=1.7, borderaxespad=0)
    fig.tight_layout()
    save(fig, "separation")

    matched = [r for r in records if all(r["row"][k] == choices[0]["row"][k]
               for k in ("cap", "delay_s", "step", "fault", "source"))]
    if not any(r["row"]["success"] for r in matched):
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.4))
    methods = [m for m in ORDER if any(x["row"]["strategy"] == m for x in matched)]
    tags = []
    for i, m in enumerate(methods):
        all_rows = [x["row"] for x in matched if x["row"]["strategy"] == m]
        completed = [r for r in all_rows if r["success"]]
        tags.append(f"{LABELS[m]}  {len(completed)}/{len(all_rows)}")
        for ax, key in [(ax1, "duration_s"), (ax2, "min_m")]:
            values = [r[key] for r in completed]
            if not values:
                continue
            y = [i + .07 * (j - (len(values)-1)/2) for j in range(len(values))]
            ax.scatter(values, y, ec="white", fc=PALETTE[m], zorder=3, s=40, lw=.7)
            med = stats.median(values)
            ax.plot([med, med], [i-.28, i+.28], color=INK, lw=1.7, zorder=4)
            ax.annotate(f"{med:.1f}" if ax is ax1 else f"{med:.3f}",
                        (max(values), i), xytext=(9, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK, weight="bold")
    ax2.axvline(threshold, color="#ad4142", lw=1.3, ls="--")
    for ax, key, title in [(ax1, "duration_s", "Completion (s)"), (ax2, "min_m", "Closest approach (m)")]:
        ax.set_yticks(list(range(len(methods))), tags if ax is ax1 else [""] * len(tags))
        ax.set_ylim(len(methods)-.5, -.5)
        lo = 0 if ax is ax1 else min(threshold, min(r["row"][key] for r in matched
                                                            if r["row"]["success"])) * .92
        hi = max(r["row"][key] for r in matched if r["row"]["success"])
        ax.set_xlim(lo, hi + max(.1, .28 * (hi - lo)))
        ax.xaxis.grid(color="#e1e8ea")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis="y", length=0, pad=7, labelsize=10)
        ax.spines["left"].set_visible(False)
        ax.set_title(title, loc="left", size=12, weight="bold")
    fig.text(.02, .02, label + "    /    Dots = successful trials, bars = medians. Counts include every attempt.",
             fontsize=9)
    fig.tight_layout(rect=(0, .08, 1, 1))
    save(fig, "outcomes")


def compact(obj):
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, (list, tuple)):
        return [compact(o) for o in obj]
    if isinstance(obj, dict):
        return {k: compact(v) for k, v in obj.items()}
    return obj


def report(folders, out, map_file=None, plots=True):
    rows = [args for root in folders for args in attempts(root.resolve())]
    if not rows or len({x[2]["mode"] for x in rows}) != 1:
        raise ValueError("Use one mode per report. Do not combine SIM and REAL.")
    if len(set(r[1].resolve() for r in rows)) != len(rows) or len(set(r[0] for r in rows)) != len(rows):
        raise ValueError("Duplicate attempt or identifier")
    if len({r[2].get("scan_motion") for r in rows}) != 1:
        raise ValueError("Make a separate report for each scan motion setting")
    if len({r[2].get("wheel_mu") for r in rows}) != 1:
        raise ValueError("Make a separate report for each wheel traction setup")
    if len({r[2].get("compact",False) for r in rows}) != 1:
        raise ValueError("Make a separate report for each localisation tuning")
    mode = rows[0][2]["mode"]
    if mode == "REAL" and not map_file:
        raise ValueError("Pass the approved --map used for the REAL trial")
    scene = scene_for(map_file or LAB / "maps/arena.yaml", mode)
    records = [read_run(*args, scene) for args in rows]
    if len({r["row"]["source"] for r in records if r["track"]}) > 1:
        raise ValueError("Do not mix measured TF-only runs and Gazebo truth runs")
    groups = group_rows(records)
    out.mkdir(parents=True, exist_ok=False)
    write_rows(out / "runs.csv", [r["row"] for r in records])
    write_rows(out / "summary.csv", groups)
    if plots:
        # Static curves use one marker per strategy. Never combine two release
        # rules into that marker. The HTML and tables compare both directly.
        if len({r["row"]["both_maps"] for r in records}) > 1:
            print("Different survey inputs. See the two-panel replay and separate CSV rows.")
        elif len({r["row"].get("confirm_release") for r in records}) > 1:
            print("Different release checks. See the two-panel replay and separate CSV rows.")
        else:
            figures(out, scene, records, groups)
    page = Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
    data = compact(dict(scene=scene, runs=records, groups=groups, mode=mode))
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    (out / "index.html").write_text(page.replace("/*__TRIALS__*/null", payload), encoding="utf-8")
    print(f"{mode} | {len(records)} attempts, {len(groups)} treatments | {out}")
    for r in groups:
        print(r["strategy"] + (" [two maps]" if r.get("both_maps") else ""), r["cap"], r["delay_s"], r["fault"] or "-",
              f"{r['completed']}/{r['attempts']}", r["median_s"], r["worst_gap_m"], r["responses_ok"])
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path, help="benchmarks or single trial folders")
    parser.add_argument("--out", required=True, type=Path, help="new output folder")
    parser.add_argument("--map", type=Path, help="same .yaml used during capture (required for REAL)")
    parser.add_argument("--no-plots", action="store_true", help="only the tables and HTML replay")
    args = parser.parse_args()
    report(args.folders, args.out, args.map, not args.no_plots)


if __name__ == "__main__":
    main()
