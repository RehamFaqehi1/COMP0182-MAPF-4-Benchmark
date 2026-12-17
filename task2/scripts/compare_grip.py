"""Compare ODE grip runs without mixing them with injected faults or field evidence.

Use the same audit as compare_swaps. Keep separate groups by speed, B wheel mu
and optional scan-pair angular threshold. No ROS connection is made.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import compare_swaps as audit


def aligned_b(poses, truth):
    """Use only common log ticks. Times index controller samples, not sensor capture."""
    tf = {p[0]: p[3:5] for p in poses}
    gz = {p[0]: p[3:5] for p in truth}
    common = sorted(tf.keys() & gz.keys())
    samples = []
    for t in common:
        t0 = common[0]
        samples.append(dict(t_s=t, tf_net_m=math.dist(tf[t0], tf[t]),
                            gazebo_net_m=math.dist(gz[t0], gz[t]),
                            tf_gazebo_m=math.dist(tf[t], gz[t])))
    return samples


def record(name, path, settings, scene):
    if settings["mode"] != "SIM" or settings["fault"] or settings["delay_s"]:
        raise ValueError(f"{name}: expected unmodified sensor inputs in isolated SIM")
    r = audit.read_run(name, path, settings, scene)
    data, events = r["row"], r["events"]
    if data["source"] != "gazebo":
        raise ValueError(f"{name}: need independent Gazebo observations")
    series = aligned_b(r["tf"], r["track"])
    if data["success"] and not series:
        raise ValueError(f"{name}: no time-matched evidence")
    peak = max(series, key=lambda q: q["tf_gazebo_m"], default={})
    feedback = []
    if (path / "feedback.csv").is_file():
        with (path / "feedback.csv").open(encoding="utf-8-sig", newline="") as f:
            feedback = [x for x in csv.DictReader(f) if x["agent"] == "B"]

    def values(key):
        return [float(x[key]) for x in feedback if x.get(key)]

    abort = audit.event_time(events, "abort")
    return dict(run=name, repeat=data["trial_no"], cap_mps=data["cap"],
                mu_B=data["wheel_mu"], scan_yaw_rad=data["scan_motion"],
                status=data["status"], success=data["success"], duration_s=data["duration_s"],
                abort_s=abort, stop=data["stop"], still_s=audit.event_time(events, "stop_observed"),
                pair_trigger=abort is not None and data["reason"].startswith("B: scan motion"),
                matched_ticks=len(series), peak_gap_m=peak.get("tf_gazebo_m"),
                peak_at_s=peak.get("t_s"), tf_net_at_peak_m=peak.get("tf_net_m"),
                gazebo_net_at_peak_m=peak.get("gazebo_net_m"),
                max_wheel_map_m=max(values("wheel_map_delta_m"), default=None),
                pair_samples=len(values("pair_s")), peak_pair_yaw_rad=max(values("pair_yaw_rad"), default=None),
                peak_pair_translation_m=max(values("pair_error_m"), default=None),
                min_separation_m=data["min_m"], reason=data["reason"]), series


def summaries(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["cap_mps"], row["mu_B"], row["scan_yaw_rad"])].append(row)
    results = []
    for key in sorted(groups, key=lambda t: tuple(v or 0. for v in t)):
        parts = groups[key]
        def med(column):
            values = [r[column] for r in parts if r[column] is not None]
            return statistics.median(values) if values else None
        results.append(dict(cap_mps=key[0], mu_B=key[1], scan_yaw_rad=key[2], attempts=len(parts),
                            completed=sum(p["success"] for p in parts),
                            aborted=sum(p["abort_s"] is not None for p in parts),
                            pair_triggers=sum(p["pair_trigger"] for p in parts),
                            still_observed=sum(p["still_s"] is not None for p in parts),
                            early_failure=sum(p["status"] in {"missing","startup","preflight"} for p in parts),
                            median_abort_s=med("abort_s"), median_still_s=med("still_s"),
                            median_peak_gap_m=med("peak_gap_m")))
    return results


def plot(out, traces):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for i, (row, samples) in enumerate(traces):
        a = ax[i]
        for key, label, col in [("tf_net_m", "TF estimate", "#2264BA"),
                                ("gazebo_net_m", "Gazebo model", "#00816A")]:
            a.plot([r["t_s"] for r in samples], [r[key]*100 for r in samples], ".-",
                   color=col, label=label, lw=2, markersize=6)
        if row["abort_s"] is not None:
            a.axvline(row["abort_s"], color="#D6612D", ls="--", zorder=1,
                      label=f'Cancel request at {row["abort_s"]:.1f} s')
        a.set_title(("Baseline monitors" if not row["scan_yaw_rad"] else
                     f'Also using scan pairs at {row["scan_yaw_rad"]:.2f} rad')+"\n"+row["run"], fontsize=11)
        a.set(xlim=(0, None), ylim=(0, None), xlabel="Time from dispatch (s)", ylabel="B net displacement (cm)")
        a.grid(axis="y", alpha=.2)
        a.spines[["top","right"]].set_visible(False)
        a.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1., loc="upper left", fontsize=9)
    # Do not continue the curves after the last controller sample.
    for prop in ("x", "y"):
        high = max(getattr(a, "get_"+prop+"lim")()[1] for a in ax)
        for a in ax:
            getattr(a, "set_"+prop+"lim")(0, high)
    fig.suptitle(f'SIM   /   B wheel friction {traces[0][0]["mu_B"]:g}   /   {traces[0][0]["cap_mps"]:g} m/s'
                 '   /   first repeat, common log ticks only', fontsize=13)
    for ext in ["png", "pdf"]:
        fig.savefig(out / ("displacement."+ext), dpi=165)
    plt.close(fig)


def report(roots, out, charts=True):
    scene = audit.scene_for(audit.LAB / "maps/arena.yaml", "SIM")
    rows, ticks, traces = [], [], {}
    seen = set()
    for root in roots:
        for name, path, cfg in audit.attempts(root.resolve()):
            if cfg["strategy"] != "adaptive":
                continue
            if path.resolve() in seen or name in traces:
                raise ValueError(f"{name}: duplicate trial")
            seen.add(path.resolve())
            row, series = record(name, path, cfg, scene)
            rows.append(row)
            ticks.extend(dict(run=name, **p) for p in series)
            traces[name] = (row, series)
    if not rows:
        raise ValueError("No adaptive runs in these folders")
    out.mkdir(parents=True, exist_ok=False)
    audit.write_rows(out/"runs.csv", rows)
    audit.write_rows(out/"summary.csv", summaries(rows))
    if ticks:
        audit.write_rows(out/"matched_ticks.csv", ticks)
    # First declared repeat at the lowest non-stock friction with both methods.
    candidates = defaultdict(dict)
    for r in rows:
        if r["mu_B"] and r["repeat"] == 1 and r["matched_ticks"]:
            candidates[(r["mu_B"],r["cap_mps"])].setdefault(r["scan_yaw_rad"], traces[r["run"]])
    if charts:
        for key in sorted(candidates):
            options = candidates[key]
            limits = [v for v in options if v is not None]
            if None in options and limits:
                plot(out, [options[None],options[min(limits)]])
                break
    print(f"SIM | {len(rows)} adaptive attempts | {out}")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("folders", type=Path, nargs="+")
    args = p.parse_args()
    report(args.folders, args.out)
