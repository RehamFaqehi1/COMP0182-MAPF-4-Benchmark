"""Audit Task 1 records offline. No ROS nodes, camera, credentials or robot access.

From Lab 7:
python3 scripts/compare_missions.py --out logs/summary1 logs/sim_20261214_06*
python3 scripts/compare_missions.py --out logs/slot1 logs/missions/REAL_*.json
For a hardware session supply only trials on one approved map. Physical ID, room,
standstill and video checks belong to the observer. A navigation result alone
cannot establish these.
"""
import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
ROOMS = ("room_1", "room_2", "room_3")


def load_json(file):
    return json.loads(file.read_text(encoding="utf-8"))


def records(path):
    """Keep any benchmark launch failures in the denominator."""
    path = path.resolve()
    if path.is_file():
        data = load_json(path)
        if data.get("mode") not in ("REAL", "SIM"):
            raise ValueError(f"Not a mission log: {path.name}")
        return path, data, {}
    if not (path / "test_task.yaml").is_file():
        raise ValueError(f"Not a simulated test: {path.name}")
    scenario, verification = path/"scenario.json", path/"verification.json"
    spec = load_json(scenario) if scenario.exists() else {}
    if not verification.exists():
        return path, dict(mode="SIM", reason="no complete test / check logs"), spec
    verdict = load_json(verification)
    evidence = (LAB / verdict["evidence"]).resolve()
    if not evidence.is_relative_to((LAB/"logs").resolve()):
        raise ValueError("Test evidence must stay in Lab 7 logs")
    if spec and any(spec[k] != verdict[k] for k in ("expected_ids", "expected_room")):
        raise ValueError(f"Inconsistent test declaration: {path.name}")
    data = load_json(evidence)
    if data["mode"] != "SIM":
        raise ValueError("Unexpected physical log inside a simulation")
    return evidence, data, {**spec, **verdict}


def audit(name, data, spec):
    signs, stops = data.get("signs", []), data.get("arrivals", [])
    ids = [s["marker_id"] for s in signs]
    labels = [s["label"] for s in signs]
    stamps = [t for s in signs for t in s["image_stamps_ns"]]
    target, chosen = data.get("target") or spec.get("target"), data.get("chosen")
    ordered = all(a < b for a, b in zip([0]+stamps, stamps))
    matching = [s["room"] for s in signs if s["label"] == target]
    errors = [math.dist(a["requested"][:2], a["measured"][:2]) for a in stops]
    angles = [abs(math.remainder(a["requested"][2]-a["measured"][2], 2*math.pi)) for a in stops]
    duration = data.get("duration_s")
    order = data.get("visit_order",list(ROOMS))
    if not isinstance(order,list) or sorted(order) != list(ROOMS):
        raise ValueError(f"Invalid room permutation: {name}")
    if "scout" in data and data["scout"].get("order") != ["B"+k[-1] for k in order]:
        raise ValueError(f"Reviewed and recorded visits disagree: {name}")
    fixed = data.get("scout",{}).get("ordered",False)
    if fixed and order != list(ROOMS):
        raise ValueError(f"Expected rooms 1, 2, 3 in order: {name}")
    complete = bool(data.get("success"))
    active = "ordered" if fixed else "scout" if "scout" in data else "survey"
    # Legacy test_task.yaml batches declared fixed views in their scenarios.
    # A pre-navigation failure on hardware has no such declaration.
    known = complete or "scout" in data or (data["mode"]=="SIM" and "expected_room" in spec)
    policy = data.get("requested_view_policy", active if known else "unrecorded")
    if policy not in ("survey", "ordered", "scout", "unrecorded"):
        raise ValueError(f"Unknown camera policy: {name}")
    if (complete or "scout" in data) and policy != active:
        raise ValueError(f"Requested and recorded camera policies disagree: {name}")
    if complete:
        ok = (duration and math.isfinite(duration) and duration > 0
              and [s["room"] for s in signs] == order and len(set(ids)) == 3
              and len(stops) == 4 and matching == [chosen] and ordered
              and all(len(s["image_stamps_ns"]) >= 3 and stops[i]["t_s"] <= s["t_s"] <= stops[i+1]["t_s"]
                      for i, s in enumerate(signs))
              and all(e <= .25 for e in errors) and all(a <= .35 for a in angles)
              and stops[3]["t_s"] <= duration)
        if not ok:
            raise ValueError(f"Claimed completion with inconsistent sign, pose or time evidence: {name}")
    test = spec.get("interrupted_vision") or "detector_drop_expected_stop" in spec
    declared = "expected_room" in spec
    correct = complete and (not declared or (chosen == spec["expected_room"]
               and ids == [spec["expected_ids"][ROOMS.index(k)] for k in order]
               and target == spec.get("target", target)
               and spec.get("success", True)))
    row = dict(run=name, mode=data["mode"], route=spec.get("route", "shortest" if spec else data.get("planner_route","")),
               condition="detector_off" if test else "normal",
               visit_order=" ".join("B"+k[-1] for k in order) if complete or "visit_order" in data else "",
               view_policy=policy,
               target=target, expected_ids=" ".join(map(str, spec.get("expected_ids", []))),
               observed_ids=" ".join(map(str, ids)), observed_labels=" ".join(labels),
               fresh_frames=" ".join(str(len(s["image_stamps_ns"])) for s in signs),
               expected_room=spec.get("expected_room"), selected=chosen, arrivals=len(stops),
               program_success=complete, verified_sim=correct if declared and not test else None,
               expected_abort=spec.get("detector_drop_expected_stop") if test else None,
               wall_s=duration, first_read_s=signs[0]["t_s"] if signs else None,
               third_read_s=signs[2]["t_s"] if len(signs)==3 else None,
               final_xy_error_m=errors[3] if len(errors)==4 else None,
               final_yaw_error_rad=angles[3] if len(angles)==4 else None,
               reason=data.get("reason", ""),
               cancel_acknowledged=data.get("cancel_acknowledged"),
               wheel_stop_observed=data.get("stop_observed"),
               goal_reply=data.get("goal_reply"))
    # Keep unknowns blank. A failure to hear back is not a measured stop.
    stale = data.get("last_stale_pose_ages_s", {}) if "Stale or invalid map pose" in row["reason"] else {}
    failure = data.get("feedback_failure", {}) if "Lost fresh" in row["reason"] else {}
    stale = failure.get("age_s", stale)
    silence = failure.get("silence_s", {})
    robot = data.get("robot", "")
    row.update(scan_age_s=stale.get("scan"), odom_age_s=stale.get("odom"),
               scan_silence_s=silence.get("scan"), odom_silence_s=silence.get("odom"),
               map_tf_age_s=stale.get(f"map->{robot}/odom"),
               drive_tf_age_s=stale.get(f"{robot}/odom->{robot}/base_footprint"))
    return row


def write(file, rows):
    with file.open("x", encoding="utf-8-sig", newline="") as fp:
        table = csv.DictWriter(fp, fieldnames=list(rows[0]))
        table.writeheader()
        for r in rows:
            table.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()})


def figures(out, runs, suffix=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, green, orange = "#17364b", "#008572", "#c36229"
    # Pick the median-duration success for each parking room.
    eligible = [(r, d) for r, d in runs if r["program_success"] and
                r["verified_sim"] is not False and d.get("track")]
    examples = []
    for key in ROOMS:
        pool = sorted(((r,d) for r,d in eligible if r["selected"] == key),
                      key=lambda e: (e[0]["wall_s"], e[0]["run"]))
        if pool:
            examples.append(pool[(len(pool)-1)//2])
    if not examples:
        return
    fig, axes = plt.subplots(1, len(examples), figsize=(4.1*len(examples), 4.3),
                             sharex=True, sharey=True, squeeze=False)
    for ax, (r, d) in zip(axes.flat, examples):
        ax.set_facecolor("#f6f9f9")
        ax.set_axisbelow(True)
        ax.grid(color="#dce6e9", lw=.65)
        x = [p[1] for p in d["track"]]
        y = [p[2] for p in d["track"]]
        t = [p[0] for p in d["track"]]
        # Break long gaps instead of interpolating lost poses.
        cut = [0]+[i+1 for i in range(len(t)-1) if t[i+1]-t[i] > 1]+[len(t)]
        for i,j in zip(cut,cut[1:]):
            ax.plot(x[i:j], y[i:j], color=green, lw=2, zorder=2)
        ax.scatter([x[0]], [y[0]], color=ink, marker="s", s=45, zorder=4)
        for j, stop in enumerate(d["arrivals"]):
            tx,ty,_=stop["requested"]
            a,b,_=stop["measured"]
            ax.scatter([tx], [ty], edgecolor=orange, facecolor="none", s=70, lw=1.3, zorder=3)
            ax.scatter([a], [b], color=orange if j == 3 else green, edgecolor="white", s=55, zorder=4)
            ax.annotate("P" if j==3 else "B"+d.get("visit_order",ROOMS)[j][-1], (a,b), xytext=(4,7), textcoords="offset points",
                        color=ink, fontsize=9, weight="bold", zorder=5)
        ax.set_title(f'{r["target"].capitalize()}   /   Room {r["selected"][-1]}   /   {r["wall_s"]:.1f} s',
                     loc="left", fontsize=11, weight="bold", color=ink)
        ax.set_xlabel("map x (m)", color=ink)
        ax.tick_params(length=0, colors=ink, labelsize=8)
        ax.set_aspect("equal", adjustable="box")
        ax.margins(.17)
        for edge in ax.spines.values():
            edge.set_color("#dde6e9")
    axes[0][0].set_ylabel("map y (m)", color=ink)
    key = "Square = start    •    B1–B3 = readings    •    P = parking"
    note = "Ring = requested pose    •    Line = localisation (TF)"
    fig.text(.5, .035, key+("\n" if len(examples)<3 else "    •    ")+note,
             ha="center", va="bottom", color=ink, fontsize=8)
    fig.tight_layout(rect=(0,.12 if len(examples)<3 else .09,1,1))
    for ext in ("pdf","png"):
        fig.savefig(out / f"search{suffix}.{ext}", dpi=190, bbox_inches="tight")
    plt.close(fig)
    (out/f"examples{suffix}.txt").write_text("".join(r["run"]+"\n" for r,_ in examples), encoding="utf-8")


def report(inputs, out, plots=True):
    seen, runs, stops = set(), [], []
    if len({p.stem for p in inputs}) != len(inputs):
        raise ValueError("Input run names must be unique")
    for p in inputs:
        key, data, spec = records(p)
        if key in seen:
            raise ValueError("Duplicate mission evidence")
        seen.add(key)
        row = audit(p.stem, data, spec)
        row["evidence"] = str(key.relative_to(LAB/"logs")) if key.is_file() and key.is_relative_to(LAB/"logs") else (key.name if key.is_file() else "")
        runs.append((row, data))
        for i, stop in enumerate(data.get("arrivals", [])):
            sign = data["signs"][i] if i < len(data["signs"]) else {}
            a,b = stop["requested"], stop["measured"]
            stamps = sign.get("image_stamps_ns", [])
            stops.append(dict(run=p.stem, station="B"+data.get("visit_order",ROOMS)[i][-1] if i<3 else "P", arrival_s=stop["t_s"],
                              goal_x=a[0], goal_y=a[1], goal_yaw=a[2], tf_x=b[0], tf_y=b[1], tf_yaw=b[2],
                              xy_error_m=math.dist(a[:2], b[:2]),
                              heading_error_rad=abs(math.remainder(a[2]-b[2], 2*math.pi)),
                              read_s=sign.get("t_s"), marker=sign.get("marker_id"), label=sign.get("label"),
                              image_count=len(stamps), stamps_ns=" ".join(map(str,stamps))))
    modes = {r["mode"] for r,_ in runs}
    if len(modes) != 1:
        raise ValueError("Do not mix SIM and REAL")
    rows = [r for r,_ in runs]
    # Retain failed discovery attempts as unverified rows, not as a new
    # competing algorithm. Never assign a successful run to another route.
    planners = {r["route"] for r in rows if r["route"] and
                (r["route"]!="unverified" or r["program_success"] or r["mode"]!="REAL")}
    if modes == {"REAL"}:
        surveys = [d.get("survey") or {} for _, d in runs]
        if len({s.get("map_sha256") for s in surveys}) > 1:
            raise ValueError("Review each physical map separately")
    if len(planners) > 1:
        raise ValueError("Keep shortest and clearance experiments in separate summaries")
    out.mkdir(exist_ok=False, parents=True)
    write(out/"runs.csv", rows)
    if stops:
        write(out/"stops.csv", stops)
    simulation = "SIM" in modes
    if not simulation:
        write(out/"field_review.csv", [dict(run=r["run"], view_policy=r["view_policy"],
               observed_ids="", physical_target_room="",
               parked_in_correct_room="", confirmed_still="", success="", video_file="", notes="") for r in rows])
    totals = []
    policies = sorted({r["view_policy"] for r in rows})
    for policy in policies:
        for condition in ("normal","detector_off"):
            group = [r for r in rows if r["condition"] == condition and r["view_policy"] == policy]
            if not group:
                continue
            successful = [r for r in group if r["program_success"] and r["verified_sim"] is not False]
            times = [r["wall_s"] for r in successful]
            totals.append(dict(mode=rows[0]["mode"], route=next(iter(planners), ""), view_policy=policy,
                      condition=condition, attempts=len(group),
                      started=sum(r["wall_s"] is not None for r in group),
                      program_successes=sum(r["program_success"] for r in group),
                      verified_sim_successes=sum(r["verified_sim"] is True for r in group)
                      if simulation and condition=="normal" else None,
                      expected_aborts=sum(r["expected_abort"] is True for r in group)
                      if condition=="detector_off" else None,
                      successful_median_wall_s=statistics.median(times) if times else None,
                      fastest_wall_s=min(times,default=None), slowest_wall_s=max(times,default=None)))
    write(out/"summary.csv", totals)
    if plots:
        for policy in policies:
            figures(out, [(r,d) for r,d in runs if r["view_policy"]==policy],
                    "" if len(policies)==1 else "_"+policy)
    return totals



def location_rows(logs, profile, day=None):
    """One row per localisation call, even when two robots are verified together."""
    session=profile["session"]
    expected=list(profile["robots"]) if "robots" in profile else [profile["robot"]]
    folder=logs/"locate"/("REAL_"+session)
    rows=[]
    for path in sorted(folder.glob((day or "")+"*/result.json")):
        stamp=path.parent.name
        if not re.fullmatch(r"[0-9]{8}_[0-9]{6}_[0-9]{6}",stamp):
            continue
        try:
            data=load_json(path)
        except (ValueError,OSError):
            print("定位记录不完整，保留原文件",path.relative_to(logs))
            continue
        if (not isinstance(data,dict) or data.get("mode","REAL")!="REAL"
                or data.get("utc")!=stamp or data.get("session")!=session
                or data.get("map_sha256")!=profile["map_sha256"]
                or str(data.get("domain"))!=str(profile["domain"])):
            continue
        reports=data.get("robots")
        if (not isinstance(reports,dict) or not reports or
                [k for k in expected if k in reports]!=list(reports) or
                not all(isinstance(r,dict) for r in reports.values()) or
                type(data.get("apply")) is not bool or type(data.get("passed")) is not bool):
            continue
        joint=len(reports)==2
        scope="both" if joint else "one_of_pair" if len(expected)>1 else "single"
        primary=next(iter(reports.values()))
        view=primary.get("view") or {}
        if not isinstance(view,dict):
            view={}
        angle=view.get("measured_yaw")
        applied=data["apply"]
        verified=data["passed"] and all(r.get("write")=="verified" for r in reports.values())
        rows.append(dict(utc=stamp,session=session,robots=" / ".join(reports),scope=scope,
                         command="seek" if data.get("seek") else "locate",dry_run=not applied,
                         start_bay=data.get("bay"),rescan_after=primary.get("rescan_after"),
                         diagonal=data.get("diagonal"),signs_requested=data.get("signs"),
                         observed_method=" / ".join(str(r.get("method") or "?") for r in reports.values()),
                         turn_commanded=bool(view.get("commanded")),
                         zero_requests=view.get("zero_requests"),
                         settled_turn_deg=math.degrees(angle) if type(angle) in (float,int) else None,
                         elapsed_s=data.get("elapsed_s"),passed=data["passed"],
                         amcl_verified=verified if applied else None,reason=data.get("reason"),
                         evidence=str(path.relative_to(logs)),video_file="",physical_pose_checked="",notes=""))
    return rows


def preview_row(logs,path,r):
    """Don't count stopped previews, repeated scans or preflight rechecks as drives."""
    start=r.get("start_error") or {}
    blocked=[l["start"]+"->"+l["end"] for l in r.get("legs",[]) if not l.get("path")]
    watch=r.get("watch") or {}
    samples=watch.get("samples",[])
    recovered=bool(watch.get("accepted") and any(s.get("solved") is False for s in samples[:-2]))
    rechecks=sorted(path.parent.glob("recheck_*/routes.json"))
    return dict(preview=path.parent.name,target=r.get("target"),connected=r.get("reachable"),
                start_ok=start.get("ok"),start_error_m=start.get("distance_m"),
                ready=r.get("ready"),blocked=" ".join(blocked),
                evidence=str(path.relative_to(logs)),watch_count=len(samples) if watch else None,
                sequence=" | ".join(s.get("state","") for s in samples),
                recovered=recovered if watch else None,stop=watch.get("stop"),
                failed_recheck=str(rechecks[-1].relative_to(logs)) if rechecks else "")


def field_recap(logs, survey, day=None):
    """Group saved evidence for one survey. No ROS or robot connection."""
    from datetime import datetime, timezone
    if day is not None:
        datetime.strptime(day,"%Y%m%d")
    prefix="REAL_"+(day or "")
    def selected(paths, short=False):
        for path in sorted(paths):
            try:
                data=load_json(path)
            except (ValueError,OSError):
                print("未读到完整记录，请保留并核对",path.relative_to(logs))
                continue
            if not isinstance(data,dict) or data.get("mode")!="REAL" or data.get("robot")!=survey["robot"]:
                continue
            if short:
                if not all(data.get(k)==survey[k] for k in ("session","map_sha256")):
                    continue
                if data.get("domain") is not None and str(data["domain"])!=str(survey["domain"]):
                    continue
            elif data.get("survey")!=survey:
                continue
            yield path,data

    locations=location_rows(logs,survey,day)
    reviews=list(selected((logs/"previews").glob(prefix+"*/routes.json")))
    first=logs/"first_leg"/("REAL_"+survey["session"])
    short_reviews=list(selected(first.glob((day or "")+"*/routes.json"),True))
    legs=list(selected(first.glob((day or "")+"*/attempt.json"),True))
    runs=list(selected((logs/"missions").glob(prefix+"*.json")))
    good=sum(bool(r.get("ready",r.get("reachable"))) for _,r in reviews)
    print(f"{survey['session']} · {survey['robot']} · {day or '所有日期'} UTC · 离线回看")
    if locations:
        applied=[r for r in locations if not r["dry_run"]]
        print(f'写入并复核通过 {sum(r["amcl_verified"] for r in applied)}/{len(applied)}，'
              f'另有 {len(locations)-len(applied)} 次只读估算。定位精度要对照现场。')
        repeated=[r for r in applied if r["rescan_after"]]
        if repeated:
            print(f'其中 {len(repeated)} 次原地重测，{sum(r["amcl_verified"] for r in repeated)} 次通过。'
                  '每次启动只算一轮。')
    if short_reviews:
        print(f'短程预览通过 {sum(bool(r.get("ready")) for _,r in short_reviews)}/{len(short_reviews)}。')
    print(f"完整预览通过 {good}/{len(reviews)}，单段尝试 {len(legs)}，完整任务尝试 {len(runs)}。分开统计。")
    for path,r in reviews[-3:]:
        blocked=[l["start"]+"→"+l["end"] for l in r.get("legs",[]) if not l.get("path")]
        if not r.get("start_error",{}).get("ok",True):
            blocked.insert(0,"A 偏差")
        ok=r.get("ready",r.get("reachable"))
        reason=(r.get("watch") or {}).get("stop") or "、".join(blocked)
        print(path.parent.name, "通过" if ok else "受阻 "+(reason or "请看该轮记录"))
    for kind,entries in (("B1",legs),("完整",runs)):
        for path,r in entries[-4:]:
            result="程序完成，待核对录像" if r.get("success") else "未完成 "+str(r.get("reason",""))
            if "Start A mismatch" in result and r.get("track") and r.get("start_pose"):
                distance=math.dist(r["track"][0][1:3],r["start_pose"][:2])
                result=f"起点核对未过，首条记录离 A 约 {distance*100:.1f} cm"
            print(kind, path.parent.name if kind=="B1" else path.stem,
                  r.get("target",""),f"到点 {len(r.get('arrivals',[]))}，读牌 {len(r.get('signs',[]))}",result)
    if day and (runs or legs or reviews or short_reviews or locations):
        stamp=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        out=logs/"recaps"/("REAL_"+survey["session"])/(day+"_"+stamp)
        if runs:
            totals=report([p for p,_ in runs],out)
            labels=dict(survey="原采点", ordered="按序选点", scout="自由选序", unrecorded="旧记录未标策略")
            for r in totals:
                print(f'{labels[r["view_policy"]]} · 程序完成 {r["program_successes"]}/{r["attempts"]}')
            print("导出完整任务尝试（含启动拦截），请看录像填写 field_review.csv。")
        else:
            out.mkdir(exist_ok=False,parents=True)
        if locations:
            write(out/"localisation.csv",locations)
            print("定位尝试另存 localisation.csv。只读、实际写入和复核结果分列。")
        if short_reviews:
            write(out/"first_previews.csv",[preview_row(logs,p,r) for p,r in short_reviews])
            print("短程预览另存 first_previews.csv，不计作发车。")
        if legs:
            rows=[]
            for path,r in legs:
                sign=(r.get("signs") or [{}])[0]
                rows.append(dict(run=path.parent.name,program_success=r.get("success"),
                                 wall_s=r.get("duration_s"),goal_reply=r.get("goal_reply"),
                                 arrivals=len(r.get("arrivals",[])),marker=sign.get("marker_id"),
                                 label=sign.get("label"),frames=len(sign.get("image_stamps_ns",[])),
                                 reason=r.get("reason"),cancel_acknowledged=r.get("cancel_acknowledged"),
                                 wheel_stop_observed=r.get("stop_observed"),evidence=str(path.relative_to(logs)),
                                 video_file="",confirmed_still="",matches_sign="",notes=""))
            write(out/"first_leg.csv",rows)
            print("单段记录另存 first_leg.csv，录像、实际牌号核对和停稳情况待填。")
        if reviews:
            write(out/"previews.csv",[preview_row(logs,p,r) for p,r in reviews])
            print("完整预览另存 previews.csv。早期未核对起点的栏位留空。")
        print("本次复盘目录",out)
        return out
    if day:
        print("未找到当日匹配的记录，不导出。")


def pairs(inputs, out):
    """One or more (shortest, clearance) pairs of complete 6 x 3 SIM reviews."""
    if len(inputs) == 0 or len(inputs) % 2 or len(set(p.resolve() for p in inputs)) != len(inputs):
        raise ValueError("Pass distinct shortest / clearance review directories in pairs")
    comparisons, totals, used = [], [], set()
    baseline = None
    for i in range(0, len(inputs), 2):
        reviewed = []
        for path, route in zip(inputs[i:i+2], ["shortest", "clearance"]):
            table = {}
            with (path / "runs.csv").open(encoding="utf-8-sig", newline="") as fp:
                for row in csv.DictReader(fp):
                    if row["mode"] != "SIM" or row["route"] != route:
                        raise ValueError("Expected shortest then clearance SIM reports")
                    if row["condition"] == "detector_off":
                        continue
                    key = (row["expected_ids"], row["target"])
                    if row["condition"] != "normal" or key in table or row["verified_sim"] not in ("True", "False"):
                        raise ValueError("Duplicated or undeclared layout / target")
                    if row["evidence"]:
                        if row["evidence"] in used:
                            raise ValueError("Duplicate evidence across reports")
                        used.add(row["evidence"])
                    table[key] = row
            layouts, targets = map(set, zip(*table.keys())) if table else (set(), set())
            tokens = {tuple(sorted(x.split())) for x in layouts}
            if (len(table) != 18 or len(layouts) != 6 or len(targets) != 3 or "" in targets
                    or len(tokens) != 1 or any(len(t) != 3 or len(set(t)) != 3 for t in tokens)):
                raise ValueError("Expected all six orders of three IDs, each with the same three targets")
            if baseline is None:
                baseline = {k: row["expected_room"] for k,row in table.items()}
            if {k:row["expected_room"] for k,row in table.items()} != baseline:
                raise ValueError("Target / sign / expected room differs between matrices")
            reviewed.append(table)
        block = []
        for layout, target in baseline:
            a, b = [t[layout,target] for t in reviewed]
            x, y = [r["verified_sim"]=="True" for r in (a,b)]
            delta = float(b["wall_s"])-float(a["wall_s"]) if x and y else None
            if delta is not None and not math.isfinite(delta):
                raise ValueError("Non-finite paired time")
            block.append(dict(batch=i//2+1, expected_ids=layout, target=target, room=a["expected_room"],
                         shortest_id=inputs[i].name+"/"+a["run"], clearance_id=inputs[i+1].name+"/"+b["run"],
                         shortest_ok=x, clearance_ok=y, shortest_wall_s=a["wall_s"], clearance_wall_s=b["wall_s"],
                         delta_if_both_s=delta, shortest_reason=a["reason"], clearance_reason=b["reason"]))
        diffs = [r["delta_if_both_s"] for r in block if r["delta_if_both_s"] is not None]
        totals.append(dict(batch=i//2+1, paired_layouts=len(block), both_ok=len(diffs),
                     only_shortest=sum(r["shortest_ok"] and not r["clearance_ok"] for r in block),
                     only_clearance=sum(r["clearance_ok"] and not r["shortest_ok"] for r in block),
                     neither=sum(not (r["shortest_ok"] or r["clearance_ok"]) for r in block),
                     clearance_faster_if_both=sum(v<0 for v in diffs),
                     median_clearance_minus_shortest_s=statistics.median(diffs) if diffs else None))
        comparisons.extend(block)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"pairs.csv", comparisons)
    write(out/"summary.csv", totals)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="a new report directory")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--pairs", action="store_true", help="compare 18-case SIM review folders, shortest then clearance")
    parser.add_argument("inputs", type=Path, nargs="+", help="test directories or individual mission JSON files")
    args = parser.parse_args()
    try:
        if args.pairs:
            for summary in pairs(args.inputs, args.out):
                print(summary)
            print("Paired wall times use only identical cases completed by both methods.")
            raise SystemExit(0)
        for group in report(args.inputs, args.out, not args.no_plots):
            print(group)
        print("Times are wall seconds since mission preflight. TF is a pose estimate.")
        print("For REAL, verify ID, room and standstill against the original video in field_review.csv.")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
