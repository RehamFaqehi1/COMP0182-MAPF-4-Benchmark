#!/usr/bin/env python3
"""Deterministic stationary scan trials. Pure numerical code, no ROS or AMCL.

The map supplied here can be the *original* team map or a session copy.
A simulated optical origin, independent forward ray marcher and its hidden truth
are used by the evaluator, not exposed to the solver as a pose prior.
"""
import argparse
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from field_map import occupancy, read_map, square_margin, footprint_halves
from global_localisation import Atlas, delta, merge_scans

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT/"task2/maps/team/arena_real.yaml"
LASER = np.array([-.032, 0.])
ANGLES = np.deg2rad(np.arange(360))
CASES = ("ordinary", "smooth", "clutter", "heavy", "alias", "blind",
         "boxes", "boxes-shift", "boxes-clutter", "boxes-heavy",
         "boxes-peer", "boxes-pair", "boxes-screen", "boxes-drop")

# A straight-wall approximation of the 14 Dec arena for *testing*. Geometry
# digitised from the measured map. It does not replace any navigation map.
# Coordinates in this fixture are local to the centre of the enclosure.
CENTRE = np.array([-.637966, .067646])
ROTATION = -.531
FRAME = np.array([[math.cos(ROTATION), -math.sin(ROTATION)],
                  [math.sin(ROTATION),  math.cos(ROTATION)]])
BOXES = np.array([
    [-1.4075, -1.300,  1.4075,  1.300],  # inner perimeter
    [-.3975,  -1.420, -.2325,  -.470], [ .2825, -1.420,  .4475, -.470],
    [-.4325,    .467, -.2675,  1.390], [ .2375,   .467,  .4025, 1.390],
    [-1.5275,  -.825, -.9125,  -.660], [-1.0745, -.660, -.9125, -.120],
    [-1.5275,   .405, -.8855,   .570], [ .9125,   .405, 1.5925,  .570],
    [ .9505,   -.625, 1.5925,  -.460]])

PADDED_HALF = footprint_halves()[1]


def box_ranges(pose, rng, jitter, laser=LASER):
    """Analytic ray/rectangle intersections, never reading the estimator's grid."""
    a = pose[2]
    c, s = math.cos(a), math.sin(a)
    centre = pose[:2] + np.array([[c, -s], [s, c]]) @ laser
    local = (centre - CENTRE) @ FRAME
    rays = np.column_stack((np.cos(ANGLES+a-ROTATION), np.sin(ANGLES+a-ROTATION)))
    bounds = BOXES + rng.uniform(-jitter, jitter, BOXES.shape)
    a0 = (bounds[:, None, :2] - local) / (rays + 1e-12)
    a1 = (bounds[:, None, 2:] - local) / (rays + 1e-12)
    near = np.minimum(a0, a1).max(axis=-1)
    far = np.maximum(a0, a1).min(axis=-1)
    hits = np.where((near < far) & (far > 0), np.where(near < 0, far, near), np.inf)
    d = np.min(hits, axis=0)
    return np.where(d < 3.5, d, np.inf)


def block_circle(dist, pose, rng, radius=.115):
    """Stationary circular occluder in front of the first wall, at laser height."""
    bearing = rng.uniform(0, math.tau)
    centre = rng.uniform(max(.21, .125+radius), .85)
    angle = ANGLES+pose[2]-bearing
    disc = radius**2-(np.sin(angle)*centre)**2
    d = centre*np.cos(angle)-np.sqrt(np.maximum(disc, 0.))
    return np.where((disc>0) & (np.cos(angle)>0), np.minimum(dist,d), dist)


def straight_ranges(pose, rng, case):
    """Independent straight-wall sensor with selected visibility faults."""
    jitter = {"boxes-shift":.025, "boxes-peer":.020, "boxes-pair":.030,
              "boxes-screen":.025, "boxes-drop":.025}.get(case, .010)
    dist = box_ranges(pose, rng, jitter)
    if case=="boxes-peer":
        return block_circle(dist, pose, rng)
    if case=="boxes-pair":
        for _ in range(2):
            dist = block_circle(dist, pose, rng, .108)
    if case=="boxes-screen":
        angle = ANGLES+pose[2]-ROTATION-rng.integers(4)*math.pi/2
        d = rng.uniform(.18,.52)/(np.cos(angle)+1e-12)
        mask = np.abs(d*np.sin(angle)-rng.uniform(-.12,.12)) < rng.uniform(.1,.33)
        dist = np.where(mask & (d>.1), np.minimum(d,dist), dist)
    if case=="boxes-drop":
        dist[rng.random(len(dist))<.32] = np.inf
    return dist


def placement(rng, info, pixels, cells):
    """Uniform, full-circle poses conditioned on the configured padded square."""
    rows, cols = np.nonzero(cells == 0)
    for _ in range(400):
        k = rng.integers(len(rows))
        xy = info["origin"][:2] + (np.array([cols[k], rows[k]])+rng.random(2))*info["resolution"]
        p = np.r_[xy, rng.uniform(-math.pi, math.pi)]
        if square_margin(info, pixels, p, PADDED_HALF) > 0:
            return p
    raise RuntimeError("Unable to sample a feasible base pose")


def symmetric():
    # A rectangular box has at least a 180-degree ambiguity, even off centre.
    cells = np.full((130, 160), 100, np.int8)
    cells[5:-5, 5:-5] = 0
    return dict(resolution=.02, origin=[-1.6,-1.3,0.], negate=0,
                occupied_thresh=.65, free_thresh=.196), np.uint8(cells == 0)[::-1]*254, cells


class Simulator:
    def __init__(self, info, cells, smooth):
        self.origin = np.asarray(info["origin"][:2])
        self.r = info["resolution"]
        # Ray tracing at 1 cm, independent of the matcher's distance field.
        up = max(1, round(self.r/.01))
        self.step = self.r/up
        raw = np.repeat(np.repeat(np.float32(cells == 0), up, 0), up, 1)
        self.grid = cv2.GaussianBlur(raw, (0,0), .042/self.step) if smooth else raw
        self.smooth = smooth

    def lengths(self, pose, rng):
        x, y, a = pose
        start = np.array([x+LASER[0]*math.cos(a), y+LASER[0]*math.sin(a)]) - self.origin
        angles = ANGLES + a
        d = np.arange(.055, 3.5, .006)
        i = (start[0]+np.cos(angles[:,None])*d)/self.step - .5
        j = (start[1]+np.sin(angles[:,None])*d)/self.step - .5
        view = cv2.remap(self.grid, i.astype("f"), j.astype("f"), cv2.INTER_LINEAR)
        # Smooth scenes vary wall shape AND the apparent thickness of the raster.
        hit = view < (rng.uniform(.26, .64) if self.smooth else .5)
        dist = np.where(hit.any(axis=1), d[hit.argmax(axis=1)], np.inf)
        return dist

    def batch(self, pose, rng, case):
        obstacle = {"clutter": 44, "heavy": 80}.get(case.removeprefix("boxes-"), 0)
        if case.startswith("boxes"):
            dist = straight_ranges(pose, rng, case)
        else:
            dist = self.lengths(pose, rng)
        if obstacle:
            width = np.arange(obstacle)
            bins = (rng.integers(360)+width) % 360
            near = rng.uniform(.19,.45) / np.cos(np.deg2rad(width-obstacle/2))
            dist[bins] = np.minimum(dist[bins], near)
        if case == "blind":
            dist[:225] = np.inf
        samples = []
        peer_scene = case in ("boxes-peer", "boxes-pair", "boxes-screen", "boxes-drop")
        noise, dropout, near = (.018,.16,.08) if obstacle else (.012,.09,.08)
        if peer_scene:
            noise, dropout, near = .016, .10, .10
        for _ in range(5):
            lengths = dist + rng.normal(0., noise, len(dist))
            keep = np.isfinite(lengths) & (lengths > near) & (rng.random(len(dist)) > dropout)
            samples.append(np.column_stack((np.cos(ANGLES[keep]), np.sin(ANGLES[keep]))) *
                           lengths[keep,None] + LASER)
        return samples


def describe(rows):
    passed = [r for r in rows if r["accepted"]]
    solved = [r for r in rows if "search_ms" in r]
    good = [r for r in passed if r["error_cm"] <= 5 and r["error_deg"] <= 5]
    stats = dict(n=len(rows), accepted=len(passed), rejected=len(rows)-len(passed),
                 within_5cm_5deg=len(good), wrong_accepted=len(passed)-len(good))
    for key, values in (("error_cm", passed), ("error_deg", passed), ("search_ms", solved)):
        if values:
            stats[key] = dict(zip(("p50","p95","max"),
                                  np.percentile([v[key] for v in values], [50,95,100]).round(4).tolist()))
    return stats


def evaluate(map_path, case, n, seed):
    info, pixels, _ = read_map(map_path)
    cells = occupancy(info, pixels)
    if case == "alias":
        info, pixels, cells = symmetric()
    if case.startswith("boxes"):
        from sign_wall import team_grid
        if not team_grid(info, cells):
            raise ValueError("直墙模型只对应组内实测地图 arena_real.yaml 和它的等比例子格副本")
    atlas = Atlas(info, cells)
    sim = Simulator(info, cells, case in ("smooth", "clutter", "heavy"))
    for i in range(n):
        rng = np.random.default_rng([seed, CASES.index(case), i])
        pose = placement(rng, info, pixels, cells)
        samples = sim.batch(pose, rng, case)
        start = time.perf_counter()
        try:
            beams = merge_scans(samples, LASER)
            fit = atlas.solve(beams, LASER)
        except ValueError as e:
            if case != "blind":
                raise
            yield dict(case=case, index=i, truth=pose.tolist(), accepted=False, reason=str(e))
            continue
        elapsed = time.perf_counter()-start
        error, turn = delta(pose, fit["best"]["pose"])
        yield dict(case=case, index=i, truth=pose.tolist(), search_ms=elapsed*1000,
                   error_cm=100*error, error_deg=math.degrees(turn), **fit)


PAIR_CASES = ("boxes", "boxes-shift", "boxes-peer", "boxes-heavy", "boxes-screen", "boxes-drop")
MIXED = "boxes-combined"


def start_lidar(case, index, seed, bay, *, frames=8):
    """Keep calibration, walls and obstructions fixed across all scans.

    The optional mixed case adds correlated errors that taking more frames
    cannot remove. Bounds are stress assumptions, not measured tolerances.
    Preserve the original six streams so earlier comparisons stay paired.
    """
    mixed = case == MIXED
    if mixed:
        rng = np.random.default_rng([seed, index])
        x = (.70 if bay == "a1" else -.66) + rng.uniform(-.065, .065)
        y = rng.uniform(-.66, -.255) if index % 4 < 2 else rng.uniform(-1.035, -.69)
        yaw = math.radians(rng.uniform(-25, 25))
    else:
        rng = np.random.default_rng([seed, PAIR_CASES.index(case), index])
        x = (.68 if bay == "a1" else -.64) + rng.uniform(-.05, .05)
        y = rng.uniform(-1.03, -.69) if index % 4 < 2 else rng.uniform(-.65, -.25)
        yaw = rng.uniform(-.28, .28)
    pose = np.r_[CENTRE+FRAME@[x, y], ROTATION+math.pi/2+yaw]
    if mixed:
        bias = rng.uniform(-.015, .015)
        origin = LASER + rng.uniform(-.008, .008, 2)
        axis = math.radians(rng.uniform(-1., 1.))
        dist = box_ranges(pose, rng, .025, laser=origin)
        kind = (index // 4) % 4
        if kind in (1, 3):
            dist = block_circle(dist, pose, rng)
        if kind >= 2:
            start = rng.integers(0, 360)
            dist[(np.arange(360) - start) % 360 < rng.integers(16, 46)] = np.inf
        n = rng.integers(202, 231)
        rays = np.rint((np.arange(n) + rng.random()) * 360/n).astype(int) % 360
        sigma, near, dropout = .017, .11, .10
    else:
        bias, axis = 0., 0.
        dist = straight_ranges(pose, rng, case)
        if case == "boxes-heavy":
            for _ in range(2):
                dist = block_circle(dist, pose, rng, .14)
        rays = np.linspace(0, 359, rng.integers(211, 233)).round().astype(int)
        sigma, near, dropout = .015, .10, .09
    direction = np.column_stack((np.cos(ANGLES-axis), np.sin(ANGLES-axis)))
    samples = []
    for _ in range(frames):
        d = dist[rays] + bias + rng.normal(0., sigma, len(rays))
        ok = np.isfinite(d) & (d > near) & (rng.random(len(d)) > dropout)
        samples.append(direction[rays[ok]] * d[ok, None] + LASER)
    return pose, samples, dist, (x, y, yaw), rng


def start_trials(path, case, n, seed):
    """Matched Task 1 trials. Same two stationary batches and hidden truth per mode.

    Simulate about 215 useful beams as on the field lidar. This isolates
    the effect of start side, including when no card is in sight. The cue
    is a noisy bearing and apparent size, not a camera detection test.
    """
    from locate import consistent_bay, fresh_solution
    from sign_wall import team_grid
    info, pixels, _ = read_map(path)
    cells = occupancy(info, pixels)
    if not team_grid(info, cells):
        raise ValueError("单车起点实验需要组内实测图")
    atlas = Atlas(info, cells, signed_recheck=True)
    for index in range(n):
        bay = "a1" if index % 2 else "a2"
        pose, samples, dist, (x, y, yaw), rng = start_lidar(case, index, seed, bay)
        scans = [merge_scans(batch,LASER) for batch in (samples[:5],samples[5:])]
        dx = (.75 if bay=="a1" else -.75) - x
        bearing = math.atan2(-dx,1.30-y) - yaw
        far = math.hypot(1.30-y,dx)
        visible = abs(bearing)<.44 and abs(dist[round(math.degrees(bearing))%360]-far)<.10
        cues = [dict(bearing=bearing+rng.uniform(-.015,.015), side_fraction=.15/far,
                     stamps_ns=[3*i+j for j in (1,2,3)]) if visible else None for i in range(2)]

        def estimate(with_hint, with_sign, batches=scans, previous=()):
            start = time.perf_counter()
            fits = []
            try:
                for scan,cue in zip(batches,cues):
                    fit = atlas.solve(scan,LASER,bay=bay if with_hint else None,
                                      sign=cue if with_sign else None)
                    fits.append(fit)
                    if not fit["accepted"]:
                        break
                fresh_solution(fits[0],fits[-1],previous=previous)
                reason = ""
            except (ValueError,RuntimeError) as exc:
                reason = str(exc)
            row = dict(accepted=not reason, reason=reason, search_ms=(time.perf_counter()-start)*1e3)
            if fits:
                errors = [delta(pose,f["best"]["pose"]) for f in fits]
                row.update(error_cm=max(e[0] for e in errors)*100,
                           error_deg=math.degrees(max(e[1] for e in errors)))
            return row, fits

        baseline, _ = estimate(False,True)
        aided, fits = estimate(True,True)
        laser_only = estimate(False,False)[0] if visible else baseline
        hinted, first = estimate(True,False) if visible else (aided, fits)
        # Keep the original two-batch comparison. Remeasure only the weak
        # placements that would trigger it in the stationary field workflow.
        rescanned = dict(hinted, rescan_after=0)
        if first and not first[-1]["accepted"] and consistent_bay(first):
            used = 5 if len(first)==1 else 8
            more = start_lidar(case,index,seed,bay,frames=used+8)[1][used:]
            batches = [merge_scans(x,LASER) for x in (more[:3],more[3:])]
            rescanned, _ = estimate(True,False,batches,first)
            rescanned.update(rescan_after=len(first),search_ms=rescanned["search_ms"]+hinted["search_ms"])
        yield dict(case=case,index=index,truth=pose.tolist(),bay=bay,visible=bool(visible),
                   without_hint=baseline, laser_only=laser_only, laser_hint=hinted,
                   laser_rescan=rescanned, **aided)


def diagonal_trials(path, case, n, seed, *, independent=False):
    """Two stationary laser batches and a synthetic wall bearing on A only.

    Exercise symmetry, not camera detection, AMCL, motion, or bay clearance.
    The evaluator alone knows the true poses. One trial has two cars and
    two independent batches per car. A wrong batch counts against the pair.
    """
    from global_localisation import diagonal_geometry, paired_anchor
    from locate import fresh_solution, separate
    from sign_wall import team_grid

    info, pixels, _ = read_map(path)
    cells = occupancy(info, pixels)
    if not team_grid(info, cells):
        raise ValueError("对角鲁棒性实验只适用组内实测图和等比例子格")
    atlas, sim = Atlas(info, cells), Simulator(info, cells, False)
    for index in range(n):
        rng = np.random.default_rng([seed, index, PAIR_CASES.index(case)])
        depth = rng.uniform(.69, .99)
        depths = (depth, rng.uniform(.69,.99) if independent else depth)
        offset = .016 if case == "boxes" else .045
        poses = [np.r_[CENTRE + FRAME @ [x+rng.uniform(-offset, offset),s*y+rng.uniform(-offset, offset)],
                       ROTATION-s*math.pi/2+rng.uniform(-.075,.075)]
                 for x,s,y in ((.685,-1,depths[0]),(-.675,1,depths[1]))]
        bearing = .054-(poses[0][2]-ROTATION-math.pi/2)
        raw, aided, hinted, errors = [], [], [], []
        t = time.perf_counter()
        for j, size in enumerate((5,3)):
            scans = [merge_scans(sim.batch(p,rng,case)[:size], LASER) for p in poses]
            cue = dict(bearing=bearing+rng.uniform(-.016,.016),side_fraction=.077,
                       stamps_ns=[j*3+k for k in (1,2,3)])
            a = atlas.solve(scans[0], LASER, sign=cue)
            b = atlas.solve(scans[1], LASER)
            raw.append((a,b))
            for flag, results in ((False,aided),(True,hinted)):
                xy = paired_anchor(b,a,diagonal=flag)
                checked=b
                if xy:
                    try:
                        checked = atlas.solve(scans[1], LASER, peer_xy=xy,diagonal=flag)
                    except ValueError:
                        pass
                    assert checked["best"] == b["best"]
                results.append((a,checked))
            errors.extend(delta(p,fit["best"]["pose"]) for p,fit in zip(poses,(a,b)))

        def rejection(fits):
            try:
                for observations in zip(*fits):
                    fresh_solution(*observations)
                separate([fit["best"]["pose"] for fit in fits[0]])
                return ""
            except RuntimeError as exc:
                return str(exc)

        reason = rejection(aided)
        placed = not rejection(hinted) and all(
            (a.get("sign") or {}).get("laser_support") and
            diagonal_geometry(a["best"]["pose"],b["best"]["pose"]) for a,b in hinted)
        yield dict(case=case, index=index, depths=depths, independent_depths=independent,
                   individual=not rejection(raw), accepted=not reason, reason=reason,
                   with_placement=bool(placed),
                   used_peer=any(b.get("peer") for _,b in aided),
                   wall_fan=any((b.get("peer") or {}).get("solid_wall") for _,b in aided),
                   error_cm=100*max(r[0] for r in errors),
                   error_deg=math.degrees(max(r[1] for r in errors)),
                   search_ms=1000*(time.perf_counter()-t))


def probe_tracking(folder):
    """Shift TF on two *different* recorded stationary scans per placement.

    Two disagreeing observations are warning candidates, not cancellations.
    The controller needs four consecutive bad frames. Never repeat a frame
    to reach that threshold or publish synthetic data to a ROS graph.
    """
    from global_localisation import TrackingGuard, in_map
    from sign_wall import team_grid

    log = json.loads((folder / "results.json").read_text())
    info, pixels, key = read_map(folder / "arena/map.yaml")
    if (log.get("source") != "Gazebo Classic" or log.get("scene") != "arena"
            or not log.get("trials") or log.get("map_sha256") != key
            or not team_grid(info, occupancy(info, pixels))):
        raise ValueError("Expected an intact single-robot Gazebo arena study")
    atlas = Atlas(info, occupancy(info, pixels))
    # Eight signed translation directions, two signed yaw directions.
    settings = [(d, 0, range(8)) for d in (2.5, 5, 7.5, 10, 12, 15, 20, 30)]
    settings += [(0, a, (-1, 1)) for a in (5, 8, 12, 16, 24, 45, 90, 180)]
    cached = []
    for i, trial in enumerate(log["trials"]):
        with np.load(folder / f"scan{i}.npz", allow_pickle=False) as f:
            pair = (f["batch_1"], f["batch_2"])
            if any(p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all() for p in pair):
                raise ValueError(f"Bad scan {i}")
            cached.append((trial["truth"], f["laser"], pair))

    rows = []
    for d, a, axes in [(0, 0, [0]), *settings]:
        n = old = first = both = 0
        for (x, y, angle), laser, scans in cached:
            for i in axes:
                th = ROTATION + i * math.pi / 4
                pose = [x + .01*d*math.cos(th), y + .01*d*math.sin(th), angle + i*math.radians(a)]
                centre = in_map([laser], pose)[0]
                guard = TrackingGuard(atlas)
                guard.observe(100_000_000, in_map(scans[0], pose), centre)
                n += 1
                old += int(guard.bad > 0)
                first += int(bool(guard.bad or guard.streak))
                guard.observe(200_000_000, in_map(scans[1], pose), centre)
                both += int(guard.bad == 2 or guard.streak == 2)
        row = dict(shift_cm=d, yaw_deg=a, probes=n, mismatch_only_first=old,
                   with_drift_first=first, consistent_two=both)
        print(json.dumps(row), flush=True)
        rows.append(row)
    return dict(source="shifted TF over Gazebo scan pairs; not stops", map_sha256=key,
                placements=len(cached), summary=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", type=Path, default=DEFAULT)
    p.add_argument("--case", choices=(*CASES, MIXED), nargs="+",
                   help="boxes-combined adds fixed sensor errors and lost sectors with --task1")
    p.add_argument("--replay-drift", type=Path, metavar="GAZEBO_ARENA_DIR",
                   help="offline tracking probe using this recorded study's own map and paired scans")
    p.add_argument("--diagonal",action="store_true",help="laser pairs + synthetic wall bearing")
    p.add_argument("--task1",action="store_true",help="paired comparison of single-robot starts with and without declared bay")
    p.add_argument("--independent-depths",action="store_true",help="vary both bay depths separately")
    p.add_argument("--n", type=int, default=30, help="samples per group")
    p.add_argument("--seed", type=int, default=18215)
    p.add_argument("--out", type=Path, help="save replayable per-case details to a NEW file")
    args = p.parse_args()
    if args.n < 1 or args.seed < 0:
        p.error("Use a positive sample count and a non-negative seed")
    cv2.setNumThreads(1)
    if args.replay_drift:
        if args.case or args.diagonal or args.task1 or args.independent_depths or args.map != DEFAULT:
            p.error("Drift replay uses only the recorded scans and their matching arena map")
        result = probe_tracking(args.replay_drift)
        if args.out:
            with args.out.open("x", encoding="utf-8") as out:
                json.dump(result, out, indent=2, allow_nan=False)
        return
    stats = {}
    examples = []
    groups = args.case or (PAIR_CASES if args.diagonal or args.task1 else CASES)
    if MIXED in groups and not args.task1:
        p.error("boxes-combined requires --task1")
    if args.task1 and (args.diagonal or not set(groups).issubset((*PAIR_CASES, MIXED))):
        p.error("Task 1 uses only these single-robot groups: "+", ".join((*PAIR_CASES, MIXED)))
    if args.independent_depths and not args.diagonal:
        p.error("--independent-depths requires --diagonal")
    if args.diagonal and not set(groups).issubset(PAIR_CASES):
        p.error("Diagonal groups are "+", ".join(PAIR_CASES))
    for case in groups:
        if args.task1:
            rows = list(start_trials(args.map,case,args.n,args.seed))
        elif args.diagonal:
            rows = list(diagonal_trials(args.map,case,args.n,args.seed,independent=args.independent_depths))
        else:
            rows = list(evaluate(args.map, case, args.n, args.seed))
        stats[case] = describe(rows)
        if args.task1:
            for mode in ("without_hint","laser_only","laser_hint","laser_rescan"):
                stats[case][mode] = describe([r[mode] for r in rows])
            stats[case]["remeasured"] = sum(bool(r["laser_rescan"]["rescan_after"]) for r in rows)
        if args.diagonal:
            stats[case].update(individual=sum(r["individual"] for r in rows),
                               wall_fan=sum(r["wall_fan"] for r in rows))
            stats[case]["with_placement"]=describe([dict(r,accepted=r["with_placement"]) for r in rows])
        examples.extend(rows)
        print(case, json.dumps(stats[case]), flush=True)
    if args.out:
        with args.out.open("x", encoding="utf-8") as out:
            json.dump(dict(source="synthetic", seed=args.seed, map_sha256=read_map(args.map)[2],
                           summary=stats, trials=examples), out, ensure_ascii=False, allow_nan=False)
    if (any(r["wrong_accepted"] or r.get("with_placement",{}).get("wrong_accepted")
            or r.get("laser_hint",{}).get("wrong_accepted")
            or r.get("laser_rescan",{}).get("wrong_accepted") for r in stats.values()) or
            any(stats[k]["accepted"] for k in ("alias", "blind") if k in stats) or
            any(stats[k]["within_5cm_5deg"] < .95*args.n or stats[k]["search_ms"]["p95"] > 2000
                for k in ("ordinary", "smooth") if k in stats)):
        raise SystemExit("Review rejected, inaccurate or slow trials in the report.")


if __name__ == "__main__":
    main()
