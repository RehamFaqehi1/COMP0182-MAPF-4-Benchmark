"""Offline, self-contained replay of recorded field or isolated Gazebo trials.

Sparse TF is an estimate. It is never substituted for simulated truth or used
to certify completion. The HTML does not include camera pictures or addresses.
"""

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re

import numpy as np

from compare_missions import ROOMS, audit, load_json
from field_map import occupancy, read_map


def millimetres(p):
    return [round(1000 * x) for x in p]


def trajectory(samples):
    out = []
    for sample in samples:
        if len(sample) not in (3, 4) or not all(map(math.isfinite, sample)) or sample[0] < 0:
            raise ValueError("轨迹坐标或时间不完整")
        row = millimetres(sample)
        if out and row[0] < out[-1][0]:
            raise ValueError("回放时间戳倒退")
        if out and row[0] == out[-1][0]:
            out[-1] = row
        elif len(out) > 1 and row[1:] == out[-1][1:] == out[-2][1:] and row[0] - out[-2][0] <= 450:
            # Preserve gaps and the start/end of a stationary interval.
            out[-1] = row
        else:
            out.append(row)
    return out


def region(info, pixels):
    """Run lengths on the approved grid. No smoothing, free-space inference or ROS."""
    cells = occupancy(info, pixels)
    if cells.size > 4_000_000:
        raise ValueError("地图过大，不生成回放")
    h, w = cells.shape
    lines = []
    for y, row in enumerate(cells):
        cuts = [0, *(np.flatnonzero(np.diff(row)) + 1).tolist(), w]
        for a, b in zip(cuts, cuts[1:]):
            if row[a] >= 0:
                lines.append([a, y, b - a, int(row[a])])
    x, y, _ = info["origin"]
    r = info["resolution"]
    return dict(bounds=[x, y, x + w * r, y + h * r], cell=r, rows=lines)


def check_first_leg(data, judge):
    """The short acceptance run can never stand in for the three-room task."""
    goals, signs = data["arrivals"], data["signs"]
    dest = data["requested_B1"]
    if (
        len(goals) > 1
        or len(signs) > 1
        or (goals and goals[0]["requested"] != dest)
        or (signs and (not goals or signs[0]["room"] != "B1"))
        or (judge and (judge["map_sha256"] != data["map_sha256"] or judge["expected_room"] != "B1"))
    ):
        raise ValueError("短程记录的 B1 目标、到达或读牌不一致")
    if data["success"] or (judge and judge["success"]):
        stamps = signs[0]["image_stamps_ns"] if signs else []
        if (
            not data["success"]
            or data.get("chosen") != "B1"
            or len(stamps) < 3
            or not all(b > a for a, b in zip([0] + stamps, stamps))
            or not 0 <= goals[0]["t_s"] <= signs[0]["t_s"] <= data["duration_s"]
            or (judge and judge["success"] and signs[0]["marker_id"] != judge["expected_ids"][0])
        ):
            raise ValueError("短程记录缺少到达后连续读牌的证据")


def single(data, label, *, truth=None, judge=None, short=False):
    """Render only the observed order and actual readings. Never expose hidden labels."""
    sim = truth is not None
    if data.get("mode") != ("SIM" if sim else "REAL") or sim != (judge is not None):
        raise ValueError("模拟与现场记录不能混用")
    if short:
        check_first_leg(data, judge)
    else:
        audit(label, data, judge or {})
    path = trajectory(truth if sim else data["track"])
    if not path:
        raise ValueError("没有轨迹，不生成虚构动画")
    zero = path[0][0] if sim else 0
    for row in path:
        row[0] -= zero
    signs = []
    for sign in data["signs"]:
        room = sign["room"]
        if room not in (("B1",) if short else ROOMS):
            raise ValueError("读牌记录房间有误")
        stamps = sign["image_stamps_ns"]
        t = round(stamps[-1] / 1e6) - zero if sim else round(sign["t_s"] * 1000)
        signs.append([t, int(room[-1]), sign["label"], sign["marker_id"], len(stamps)])
    scout = data.get("scout") or {}
    order = [int(k[-1]) for k in data.get("visit_order", ROOMS)]
    views = data.get("view_poses", {})
    if short:
        order, views = [1], {"B1": data["requested_B1"]}
    if not views:
        views = dict(zip(data.get("visit_order", ROOMS), (a["requested"] for a in data["arrivals"][:3])))
    result = judge if sim else data
    end = path[-1][0] if sim else max(path[-1][0], round((data.get("duration_s") or 0) * 1000))
    if any(t < 0 or t > end for t, *_ in signs):
        raise ValueError("读牌时刻超出记录区间")
    return dict(
        kind="one",
        label=label,
        tracks=[path],
        end=end,
        order=order,
        target=data.get("target"),
        signs=signs,
        ok=bool(result["success"]),
        reason=result.get("reason", ""),
        chosen=data.get("chosen"),
        views={k[-1]: millimetres(v) for k, v in views.items()},
        original={k[-1]: millimetres(v) for k, v in scout.get("original", {}).items()},
        offsets=scout.get("setback_cm", {}),
        options=scout.get("candidates", {}),
        policy="b1" if short else "fixed" if not scout else "ordered" if scout["ordered"] else "scout",
        sim=sim,
    )


EXTENSION_LABELS = {
    "reservation": "Reservation-based planning",
    "parking": "Parking-and-Wait",
    "doors_cbs": "CBS with time-expanded A*",
}


def dual(directory, label, *, truth=None, judge=None):
    summary = load_json(directory / "summary.json")
    sim = truth is not None
    if summary.get("mode") != ("SIM" if sim else "REAL") or sim != (judge is not None):
        raise ValueError("模拟与现场记录不能混用")
    with (directory / "tf.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("没有双车 TF 轨迹")
    with (directory / "events.csv").open(newline="") as stream:
        events = [
            [round(1000 * float(r["t_s"])), r["agent"], r["event"], r["detail"]]
            for r in csv.DictReader(stream)
        ]
    tf = [
        trajectory([[float(r["t_s"]), float(r[k + "x"]), float(r[k + "y"])] for r in rows])
        for k in ("a", "b")
    ]
    tracks = [trajectory(truth[k]) for k in ("A", "B")] if sim else tf
    if not all(tracks):
        raise ValueError("缺少其中一辆车的轨迹")
    plan = load_json(directory / "plan.json")
    if sim:
        observed = {r[0]: r[1:] for r in truth["A"]}
        distances = [(math.dist(observed[t][:2], pt[:2]), t) for t, *pt in truth["B"] if t in observed]
    else:
        distances = [
            (math.hypot(float(r["ax"]) - float(r["bx"]), float(r["ay"]) - float(r["by"])), float(r["t_s"]))
            for r in rows
        ]
    if not distances:
        raise ValueError("没有同时采样的双车距离")
    gap, when = min(distances)
    verdict = judge if sim else summary
    both_maps = bool(verdict.get("both_maps", summary["details"].get("both_maps")))
    return dict(
        kind="pair",
        label=label + (" · 双图" if both_maps else ""),
        algorithmLabel=EXTENSION_LABELS.get(summary["strategy"]),
        bothMaps=both_maps,
        tracks=tracks,
        tf=tf if sim else None,
        sim=sim,
        policy=("detour" if verdict.get("detour") or summary["details"].get("detour")
                or summary["details"].get("choice") else summary["strategy"]),
        choice=summary["details"].get("choice"),
        delay=summary["details"].get("delay_s", 0.0),
        plan=[[millimetres(p) for p in plan[k]] for k in ("A", "B")],
        minMm=round(1000 * gap),
        minAt=round(1000 * when),
        events=events,
        end=max(
            tracks[0][-1][0],
            tracks[1][-1][0],
            max((q[0] for q in events), default=0),
            round((summary.get("duration_s") or 0) * 1000),
        ),
        ok=bool(verdict["success"]),
        reason=verdict.get("reason", ""),
    )


def render(arena, clips, key, *, sim=False, paired=False):
    if not clips or any(c["sim"] != sim or c["end"] <= 0 for c in clips):
        raise ValueError("没有可回看的同类完整轨迹")
    if paired and (
        not sim
        or len(clips) != 2
        or clips[0].get("case") is None
        or clips[0]["case"] != clips[1].get("case")
        or clips[0].get("bothMaps", False) != clips[1].get("bothMaps", False)
        or clips[0]["policy"] == clips[1]["policy"]
    ):
        raise ValueError("只能对照同一场景中两种不同方案")
    data = json.dumps(
        dict(arena=arena, clips=clips, sim=sim, paired=paired, map=key[:12]),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    # JSON is parsed as text. Never splice a message into executable JavaScript.
    data = data.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    return template.replace("@@RECORDS@@", data)


def field_page(p, folder, lab7, lab8, trial=None):
    """Select runs by complete session identity. Keep the original files read-only."""
    info, pixels, key = read_map(folder / "arena/map.yaml")
    if p["map_sha256"] != key:
        raise ValueError("该场次的地图与回放不相符")
    if p["mode"] == "pair":
        if not trial or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,31}", trial):
            raise ValueError("需要指定双车轮次")
        d = lab8 / "results/runs" / ("REAL_" + p["session"] + "_" + trial)
        s = load_json(d / "summary.json")
        if (
            s.get("robots") != dict(zip(("A", "B"), p["robots"]))
            or s["details"].get("session", p["session"]) != p["session"]
            or s["details"].get("map_sha256") != key
            or str(s["details"].get("domain")) != str(p["domain"])
        ):
            raise ValueError("双车、域或地图与该轮不符")
        clips = [dual(d, trial)]
    else:
        survey = dict(session=p["session"], map_sha256=key, robot=p["robots"][0], domain=p["domain"])
        clips = []
        logs = lab7 / "logs"
        first = logs / "first_leg" / ("REAL_" + p["session"])
        entries = [
            (f.stem.removeprefix("REAL_"), False, f) for f in (logs / "missions").glob("REAL_*.json")
        ]
        entries.extend((f.parent.name, True, f) for f in first.glob("*/attempt.json"))
        for name, short, file in sorted(entries, reverse=True):
            data = load_json(file)
            identity = {k: data.get(k) for k in survey} if short else data.get("survey")
            if (
                identity != survey
                or data.get("mode") != "REAL"
                or data.get("robot") != survey["robot"]
                or not data.get("track")
            ):
                continue
            clips.append(single(data, ("B1 短程 · " if short else "") + name, short=short))
            if len(clips) == 12:
                break
    page = render(region(info, pixels), clips, key)
    dest = folder / "replays"
    dest.mkdir(exist_ok=True)
    out = dest / (datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f") + ".html")
    with out.open("x", encoding="utf-8") as stream:
        stream.write(page)
    return out


def slip_events(clip, trial, states, mission, recovery):
    """Keep a cancelled leg distinct from a successful recovery exercise."""
    from benchmark_scout import check_interruption
    from global_localisation import delta

    slip = trial["slip"]
    if trial.get("success") or not recovery.get("accepted") or not slip.get("verified"):
        raise ValueError("不能将故障恢复记为 B1 通过")
    check_interruption(mission, trial, states)
    error, yaw = delta(recovery["checked"]["pose"], states[-1][1:])
    zero = round(states[0][0] * 1000)
    times = [
        round(1000 * slip[k]) - zero
        for k in ("observed_s", "alarm_s", "stop_confirmed_by_s", "recovery_checked_s")
    ]
    if (
        times != sorted(times)
        or not 0 < times[0] <= times[-1] <= clip["end"]
        or error > 0.05
        or yaw > math.radians(5)
    ):
        raise ValueError("位移演练的时间或重新定位结果与真值不符")
    return dict(
        jump=times[0],
        alarm=times[1],
        stop=times[2],
        recovered=times[3],
        mm=round(1000 * error),
        deg=round(math.degrees(yaw), 2),
    )


def localisation_quiz(report, rays, truth, *, allow_refusal=False):
    """Offer the saved hypotheses from a recorded stationary Gazebo placement.

    The front-end gets two projections of the same median scan. Never infer
    a new rival, ray, or outcome from the later navigation track.
    """
    from global_localisation import delta, in_map

    estimates = report.get("estimates", [])
    verified = report.get("write") == "verified" and report.get("accepted")
    refusal = allow_refusal and report.get("write") == "none" and not report.get("accepted")
    if not rays.is_file() or not estimates or not (verified or refusal) or not truth:
        return None
    key = f"batch_{len(estimates)}"
    fit = estimates[-1]
    first = report.get("rescan_after", 0)
    if (verified and (first not in (0,1,2) or len(estimates) != first+2 or
                      not all(f.get("accepted") for f in estimates[first:]))) or not fit.get("alternatives"):
        return None
    best, other = fit["best"], fit["alternatives"][0]
    with np.load(rays, allow_pickle=False) as saved:
        if key not in saved or "laser" not in saved:
            return None
        points = saved[key]
        if not np.allclose(fit["laser_xy"], saved["laser"], atol=1e-6):
            return None
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or not 1 <= len(points) <= 360
        or not np.isfinite(points).all()
    ):
        return None
    options = []
    for candidate in (best, other):
        pose = candidate["pose"]
        if (
            len(pose) != 3
            or not all(map(math.isfinite, pose))
            or candidate["rays"] != len(points)
            or not 0 <= candidate["wall_fraction"] <= 1
        ):
            return None
        distance, turn = delta(pose, truth)
        options.append(
            dict(
                pose=millimetres(pose),
                points=np.rint(in_map(points, pose) * 1000).astype(int).tolist(),
                fit=round(candidate["wall_fraction"] * 100, 1),
                distance=round(distance * 1000),
                angle=round(math.degrees(turn), 1),
            )
        )
    if (
        options[0]["distance"] > 50
        or options[0]["angle"] > 5
        or options[1]["distance"] <= 50
        and options[1]["angle"] <= 5
    ):
        return None
    return dict(
        options=options, excluded=int((fit.get("sign") or {}).get("excluded", 0)), verified=bool(verified)
    )


def example_scans(directory, key):
    """Select distinct poses from the optional Gazebo localisation benchmark."""
    from global_localisation import delta

    folder = Path(directory)
    result = load_json(folder / "results.json")
    if (
        result.get("map_sha256") != key
        or result.get("source") != "Gazebo Classic"
        or result.get("scene") != "arena"
    ):
        raise ValueError("定位练习需要同一张地图的 Gazebo 单车结果")
    seen, samples = [], []
    for i, trial in enumerate(result["trials"]):
        after = trial.get("truth_after")
        if not after or not trial.get("amcl") or any(math.dist(q[:2], after[:2]) < 0.30 for q in seen):
            continue
        distance, angle = delta(after, trial["truth"])
        if distance > 0.005 or angle > math.radians(1):
            continue
        rays = folder / f"estimate_{i}/tb_exam.npz"
        sample = localisation_quiz(trial["amcl"], rays, after, allow_refusal=True)
        if not sample:
            continue
        seen.append(after)
        samples.append(dict(sample, index=i + 1))
        if len(samples) == 12:
            break
    if not samples:
        raise ValueError("没有可用的双候选记录。请提供带 --amcl 的 Gazebo 摆位目录")
    return samples


def sim_page(directories, *, paired=False, quiz_from=None):
    """Replay isolated team-arena exercises only. Never blend maps or clocks."""
    from benchmark_localisation import BOXES, CENTRE, ROTATION
    from sign_wall import team_grid

    arena = key = None
    comparisons = {}
    clips = []
    for directory in directories:
        d = Path(directory).resolve()
        info, pixels, checksum = read_map(d / "arena/map.yaml")
        if key is None:
            if not team_grid(info, occupancy(info, pixels)):
                raise ValueError("该地图与隔离演练地图不符")
            key = checksum
            arena = region(info, pixels)
            arena.update(
                boxes=BOXES.tolist(), origin=CENTRE.tolist(), rotation=ROTATION, cards=[-0.62, -0.05, 0.59]
            )
        if checksum != key:
            raise ValueError("不能混用不同仿真地图")
        v = load_json(d / "verification.json")
        truth = load_json(d / "truth.json")
        if v.get("engine") == "Gazebo Classic":
            if v["map_sha256"] != key or v["world"] != "team-wall approximation":
                raise ValueError("轨迹与地图不符")
            evidence = (d / v["evidence"]).resolve()
            short = v["policy"] == "b1"
            base = d / ("short/logs/first_leg/SIM_arena" if short else "logs/missions")
            if not evidence.is_relative_to(base.resolve()) or not evidence.is_relative_to(d):
                raise ValueError("不是本轮内的仿真任务记录")
            mission = load_json(evidence)
            side = "左" if v["side"] == "left" else "右"
            if short:
                label = f"{side}侧起点 · B1 短程验收"
            else:
                target = {"banana": "香蕉", "apple": "苹果", "strawberry": "草莓"}[v["target"]]
                method = {"scout": "自动选点及顺序", "ordered": "按序选点", "survey": "原采点"}[v["policy"]]
                label = f"{side}侧起点 · {target} · {method}"
            clip = single(mission, label, truth=truth, judge=v, short=short)
            # Compare only alternate policies from the same challenge. Do
            # not put the card arrangement in the browser data before reading.
            case = ("one", v["side"], v["target"], tuple(v["expected_ids"]), v.get("turns"),
                    tuple(v.get("place_cm") or ()), v.get("shift_cm", 0), v.get("jitter"), v.get("bay"))
            report = d / "locate.json"
            challenge = None
            if report.is_file():
                challenge = localisation_quiz(load_json(report), d / "estimate_0/tb_exam.npz", truth[0][1:])
            if challenge is not None:
                clip["quiz"] = challenge
            clip["distance"] = round(v["path_length_m"], 3)
            clip["duration"] = round(1000 * v["elapsed_sim_s"])
            if short and v.get("slip", {}).get("verified") and "recovery_checked_s" in v["slip"]:
                clip["drill"] = slip_events(clip, v, truth, mission, load_json(d / "recovery.json"))
                clip["label"] = "偏移 12 cm · 取消和重新定位"
                clip["duration"] = clip["end"]
                case = ("interruption", v["side"])
        else:
            summary = load_json(d / "trial/summary.json")
            if (
                summary["details"]["map_sha256"] != key
                or v.get("scene") != "team wall approximation, example starts only"
                or summary["strategy"] != v["strategy"]
                or not v.get("diagonal")
            ):
                raise ValueError("只支持组内地图的对角换位仿真")
            offset = v.get("inset_cm", 0)
            place = f"向内 {offset} cm" if offset > 0 else f"向外 {-offset} cm" if offset else "标准摆位"
            method = "出口选路" if v.get("detour") else EXTENSION_LABELS.get(
                v["strategy"], "按进度" if v["strategy"] == "relay" else "同步"
            )
            delay = f"B 延迟 {v['delay_s']:g} s" if v["delay_s"] else "无延迟"
            clip = dual(d / "trial", f"{place} · {delay} · {method}", truth=truth, judge=v)
            case = (
                "pair",
                offset,
                v["delay_s"],
                v.get("placement_hint", False),
                v.get("both_maps", False),
                v.get("local_grid_m", 0.025),
                v.get("bay_stop_xy_m"),
                tuple(tuple(v["starts"][name]) for name in sorted(v["starts"])),
            )
            clip["duration"] = round(1000 * v["duration_s"])
        clip["case"] = comparisons.setdefault(case, len(comparisons))
        clip["record"] = d.name
        clips.append(clip)
    if quiz_from is not None and arena:
        arena["exercises"] = example_scans(quiz_from, key)
    return render(arena, clips, key, sim=True, paired=paired)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="回放 sim-b1、sim-search 或 sim-swap --diagonal 有轨迹的轮次"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quiz-from", type=Path, help="可选，同一测绘图的 Gazebo 定位批次目录")
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".html":
        parser.error("请指定新的 HTML 文件")
    page = sim_page(args.folders, quiz_from=args.quiz_from)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(page)
    print(args.out)
