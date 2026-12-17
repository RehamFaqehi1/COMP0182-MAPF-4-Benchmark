"""Stationary global laser localisation in the saved arena, independent of ROS.

All distances are metres. Grid row 0 is south. Points are XY returns expressed in
base_footprint, *including* laser extrinsics. No prior pose, fruit ID or waypoint
is an input. A declared start side can rule out opposite hypotheses.
Scores rank competing hypotheses; they are not probabilities.
"""
import math

import cv2
import numpy as np


AMBIGUOUS = "多个位置或朝向都能解释这次雷达。请先排除遮挡，仍有歧义时停车换一个视野更宽的位置"
# Smaller than either car. This only rules out two centres occupying
# essentially the very same spot. It is not the driving separation limit.
COINCIDENT = .075


def diagonal_geometry(a, b):
    """Optional Task 2 placement information. Never used for free placement.

    The operator explicitly placed A in the right bay facing towards the
    sign wall and B in the diagonally opposite bay facing away. No nominal
    coordinates are given to scan matching. A final pose outside this geometry is a stop.
    """
    from sign_wall import WALL_YAW, WALL_NORMAL
    if not np.isfinite([*a,*b]).all():
        return False
    delta_xy = np.array(b[:2]) - a[:2]
    return bool(delta_xy @ WALL_NORMAL > 1.10 and
                delta_xy @ [-WALL_NORMAL[1],WALL_NORMAL[0]] > .70 and
                math.cos(a[2]-WALL_YAW) > math.cos(math.radians(12)) and
                math.cos(b[2]-WALL_YAW) < -math.cos(math.radians(12)))


def same_bay_alias(pose, best, peer_xy):
    # Extra exclusion ONLY for the explicitly declared opposing starts.
    # A runner-up in the same bay, facing the same way as the anchored
    # car, contradicts two parts of that declaration.
    return (math.dist(pose[:2], peer_xy) <= .42 and
            math.cos(pose[2]-best[2]) < -math.cos(math.radians(15)))


def opposed_pair(centre, anchor, choices):
    """Only an almost tied 180-degree twin at the opposite end of this map.

    This is a placement constraint, not a guess from the fruit identity.
    Keep an ambiguous scan ambiguous unless its two strongest fits independently
    support the same geometry, and only one fits the declared orientation.
    """
    from sign_wall import WALL_NORMAL
    if centre is None or len(choices) < 2:
        return False
    x, y = choices[:2]
    if (abs(x["score"] - y["score"]) > .045 or
            any(not (q["score"] >= .78 and q["wall_fraction"] >= .86 and
                     q["crossed_fraction"] <= .08) for q in (x, y))):
        return False
    u, v = x["pose"], y["pose"]
    if not np.isfinite([*u, *v, *anchor, *centre]).all():
        return False
    if (np.linalg.norm(np.asarray(u[:2])+v[:2]-2*np.asarray(centre)) > .10 or
            angle_diff(u[2]+math.pi, v[2]) > math.radians(5)):
        return False
    left = np.array([-WALL_NORMAL[1], WALL_NORMAL[0]])
    def allowed(p):
        rel = np.array(p[:2]) - centre
        return diagonal_geometry(anchor, p) and rel @ left >= .43 and rel @ WALL_NORMAL >= .18
    return allowed(u) != allowed(v)


def paired_anchor(fit, peer, *, diagonal=False):
    """An independently visible team sign can eliminate a co-located alias.

    Do not substitute a runner-up, use absence of a detection as evidence,
    or let two uncertain robots vouch for one another.
    """
    if (fit["accepted"] or fit["reason"] != AMBIGUOUS or fit.get("sign")
            or not peer["accepted"] or not (peer.get("sign") or {}).get("laser_support")
            or peer.get("peer") or min(peer["best"]["score"], fit["best"]["score"]) < .86
            or min(peer["best"]["wall_fraction"],fit["best"]["wall_fraction"]) < .90):
        return None
    xy = peer["best"]["pose"][:2]
    if math.dist(xy,fit["best"]["pose"][:2]) < .55 or not fit["alternatives"]:
        return None
    rival = fit["alternatives"][0]["pose"]
    if diagonal:
        if (not diagonal_geometry(peer["best"]["pose"], fit["best"]["pose"])
                or not same_bay_alias(rival, fit["best"]["pose"], xy)):
            return None
    elif math.dist(xy,rival[:2]) > COINCIDENT:
        return None
    return list(xy)


def reciprocal_check(atlas, fits, scans):
    """Two front-facing scanners can see one another even when cards are occluded.

    Only retain BOTH original leaders, never select a room from a missing sign.
    A single mirror flip is inconsistent with reciprocal range and bearing.
    For a simultaneous flip challenge the combined margin after removing a
    quadrant from either scan. A symmetric tie must still abstain.
    """
    if (len(fits)!=2 or atlas.centre is None or
            not any(f["reason"]==AMBIGUOUS for f in fits) or
            any(f["reason"] not in ("", AMBIGUOUS) or f.get("peer") or f.get("mirror")
                or f.get("sign") or len(f["alternatives"])<3 for f in fits) or
            abs(fits[0]["stamps_ns"][-1]-fits[1]["stamps_ns"][-1])>250_000_000):
        return
    from sign_wall import team_grid
    if not team_grid(dict(origin=[*atlas.origin,0.],resolution=atlas.r),atlas.cells):
        return
    pair = [f["best"]["pose"] for f in fits]
    distance = math.dist(pair[0][:2],pair[1][:2])
    if not .70 < distance < 2.30:
        return
    checks = []
    for i, (f, pts) in enumerate(zip(fits,scans)):
        pose, other = pair[i], pair[1-i]
        lead = f["best"]
        rival = f["alternatives"][0]["pose"]
        if (lead["score"]<.87 or lead["wall_fraction"]<.94 or lead["crossed_fraction"]>.025
                or f["gap"]<.02 or
                np.linalg.norm(np.array(pose[:2])+rival[:2]-2*atlas.centre)>.13 or
                angle_diff(pose[2]+math.pi,rival[2])>math.radians(6) or
                lead["score"]-f["alternatives"][1]["score"]<.13):
            return
        # At least two distinct rays end on the expected peer, with clear
        # space either side. Reject a continuous wall or a single glint.
        bearing = math.atan2(other[1]-pose[1],other[0]-pose[0])
        if angle_diff(bearing,pose[2])>math.radians(20):
            return
        along = np.array([math.cos(bearing),math.sin(bearing)])
        rel = in_map(pts,pose)-other[:2]
        side = rel @ [-along[1],along[0]]
        ahead = rel @ along
        hits = (abs(side)<.095)&(abs(ahead)<.115)
        if (hits.sum()<2 or np.ptp(side[hits])<.012 or
                any(not np.any((s*side>.045)&(s*side<.20)&(ahead>.16)) for s in (-1,1))):
            return
        laser = np.array(f["laser_xy"])
        angles = np.arctan2(*(pts-laser).T[::-1])
        rest = [pose]+[r["pose"] for r in f["alternatives"][1:]]
        stability = atlas.stability(rest,angles,pts,laser,f["axis_mod_quarter_turn"],declared=True)
        if (stability.get("wall_axes",0)<6 or stability["max_shift_m"]>.03 or
                stability["max_yaw_rad"]>math.radians(1.75) or
                stability["refit_gap"]<f["required_independent"]):
            return
        mirror = atlas.stability([pose,rival],angles,pts,laser,f["axis_mod_quarter_turn"])
        checks.append(dict(rays=int(hits.sum()),distance_m=distance,stability=stability,
                           worst=min(f["independent_gap"],mirror["refit_gap"])))
    gap=sum(f["gap"] for f in fits)
    # The challenged view now covers only three quadrants, the other
    # still covers four. Do not give the remaining arc extra weight.
    robust=min(.75*c["worst"]+fits[1-i]["gap"] for i,c in enumerate(checks))
    if gap < .13 or robust < .015:
        return
    return [dict(c, joint_gap=gap, joint_min=robust) for c in checks]


def angle_diff(a, b):
    return abs(math.remainder(a - b, math.tau))


def delta(p, q):
    return math.dist(p[:2], q[:2]), angle_diff(p[2], q[2])


def in_map(points, pose):
    x, y, a = pose
    c, s = math.cos(a), math.sin(a)
    return np.asarray(points) @ np.array([[c, s], [-s, c]]) + [x, y]


def merge_scans(samples, laser):
    """One vote per angle and frame, then a temporal median; never fill a blind arc."""
    if len(samples) < 3:
        raise ValueError("停稳后至少需要 3 帧新雷达")
    buckets = np.full((len(samples), 360), np.nan)
    offsets = np.full_like(buckets, np.nan)
    for row, offset, points in zip(buckets, offsets, samples):
        vectors = np.asarray(points, dtype=float) - laser
        if vectors.ndim != 2 or vectors.shape[1] != 2 or not np.isfinite(vectors).all():
            raise ValueError("雷达坐标无效")
        radii = np.hypot(*vectors.T)
        angles = np.arctan2(vectors[:, 1], vectors[:, 0])
        # A 1° bin identifies the beam across frames, not its bearing. A
        # nonzero mounting offset, a 359-interval scan or a fractional first
        # ray would otherwise turn into a systematic heading error.
        degrees = np.rad2deg(angles)
        rounded = np.floor(degrees+.5+1e-9)
        bins = rounded.astype(int) % 360
        valid = (radii > .06) & (radii < 5.)
        indices = np.flatnonzero(valid)
        if len(np.unique(bins[indices])) < len(indices):
            # Higher-resolution scans can contain several rays per bin.
            # Choose the nearest to the centre, independent of scan direction.
            by_angle = indices[np.lexsort((degrees[indices], np.abs(degrees-rounded)[indices]))]
            _, first = np.unique(bins[by_angle], return_index=True)
            indices = by_angle[first]
        row[bins[indices]] = radii[indices]
        offset[bins[indices]] = (degrees-rounded)[indices]
    count = np.isfinite(buckets).sum(axis=0)
    valid = count >= len(samples)//2 + 1
    if np.count_nonzero(valid) < 72:
        raise ValueError("稳定回波不足。检查雷达是否被挡住、车名和雷达话题")
    d = buckets[:, valid]
    lengths = np.nanmedian(d, axis=0)
    stable = np.sum(np.abs(d-lengths) <= .045, axis=0) >= len(samples)//2 + 1
    if np.count_nonzero(stable) < 72:
        raise ValueError("多帧雷达变化过大，请保持静止，清除移动遮挡后重试")
    bearing = np.flatnonzero(valid) + np.nanmedian(offsets[:, valid], axis=0)
    a = np.deg2rad(bearing[stable])
    return np.column_stack((np.cos(a), np.sin(a))) * lengths[stable, None] + laser


def _sample(grid, x, y, outside=0.):
    return cv2.remap(grid, x.astype(np.float32), y.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=outside)


def _rotated(poses, points):
    u, v = points.T
    a = poses[:, 2:3]
    c, s = np.cos(a), np.sin(a)
    return c*u - s*v, s*u + c*v


def _sector_count(indices, mask):
    return int(np.count_nonzero(np.bincount(indices[mask], minlength=12) >= 3))


def _independent_gap(angles, votes):
    """Smallest lead if any quarter-turn of returns came from a single obstruction.

    A nearby robot or a board can imitate a partition. A strong total score
    is not useful if deleting that one object reverses the room assignment.
    """
    if len(votes) < 2:
        return 0.
    bins = np.floor(angles * 36 / math.pi).astype(int) % 72
    def retained(values):
        sums = np.bincount(bins, weights=values, minlength=72)
        total = np.cumsum(np.r_[0., sums, sums[:17]])
        return sums.sum() - (total[18:] - total[:-18])
    count = retained(np.ones(len(angles)))
    return float(min(np.min(retained(votes[0] - other) / np.maximum(1., count))
                     for other in votes[1:]))


def _room_box(space):
    """Stable minimum-area rectangles of the interior, ignoring fringe pixels."""
    angles, centres = [], []
    for depth in (.085, .13, .175):
        xy = np.argwhere(space > depth)[:, ::-1]
        if not 24 < len(xy) <= 300_000:
            return None, None
        centre, _, angle = cv2.minAreaRect(np.float32(xy))
        angles.append(math.radians(angle))
        centres.append(centre)
    unit = np.mean(np.exp(4j*np.array(angles)))
    if abs(unit) < .999:
        return None, None
    return float(np.angle(unit)/4), np.median(centres,axis=0)


def _orthogonal_axis(phi, weights, *, fraction, spread, minimum):
    """Mean line direction modulo a quarter turn, supported on both axes."""
    units = np.exp(4j*phi)
    mean = np.average(units, weights=weights)
    if abs(mean) < .85:
        return None
    diff = (phi-np.angle(mean)/4+math.pi/4) % (math.pi/2) - math.pi/4
    good = np.abs(diff) < math.radians(5)
    if good.mean() < fraction or np.std(diff[good]) > math.radians(spread):
        return None
    angle = np.angle(np.average(units[good], weights=weights[good]))/4
    even = np.cos(2*(phi[good]-angle)) > 0
    if min(np.sum(even), np.sum(~even)) < minimum:
        return None
    return float(angle)


def _start_axis(points):
    """Fit straight walls to noisy scans without relying on two end rays.

    Prefix sums give the covariance of every contiguous window in one pass.
    Reject depth gaps, short runs and corners. Use the longest remaining run
    per ray, with the principal axis of *all* its returns as its direction.
    """
    n = len(points)
    if n < 72:
        return None
    spans = np.array([9, 15, 24, 38, 58])
    xy = np.vstack((points, points[:spans[-1]]))
    x, y = xy.T
    gap = np.r_[0, np.linalg.norm(np.diff(xy, axis=0), axis=1) > .14]
    sums = np.cumsum(np.stack([x, y, x*x, x*y, y*y, gap]), axis=1)
    # Inclusive sums. Each window covers the rays (a, b].
    a = np.arange(n)[:, None]
    b = a + spans
    mx, my, x2, prod, y2 = (sums[:5, b]-sums[:5, a])/spans
    xx, cross, yy = x2-mx*mx, prod-mx*my, y2-my*my
    separation = np.hypot(xx-yy, 2*cross)
    residual = .5*(xx+yy-separation)
    length = np.linalg.norm(xy[b]-xy[a+1], axis=-1)
    ok = ((length >= .23) & (length <= 1.2) & (residual <= .015**2) &
          (sums[5, b] == sums[5, a+1]) & (separation > .045**2))
    i = np.flatnonzero(ok.any(axis=1))
    if len(i) < 20:
        return None
    j = (ok*length).argmax(axis=1)[i]
    phi = .5*np.arctan2(2*cross[i, j], (xx-yy)[i, j])
    return _orthogonal_axis(phi, length[i, j]**2, fraction=.80, spread=2., minimum=5)


def _wall_axis(points):
    """Angle modulo 90 degrees from straight, perpendicular laser segments.

    Try several angular spans, keep only the longest supported chord per
    start ray. A chord bridging a doorway must also fit four interior rays.
    The fourth circular moment treats parallel and perpendicular alike.
    A single straight wall, a narrow arc or mixed directions give no hint.
    """
    n = len(points)
    if n < 72:
        return None
    shifts = np.array([9, 15, 24, 38, 58])
    ids = np.arange(n)[:, None]
    start = points[ids]
    v = points[(ids+shifts) % n] - start
    length = np.linalg.norm(v, axis=-1)
    ok = (length >= .26) & (length < 1.2)
    for ratio in (.2, .4, .6, .8):
        d = points[(ids+(shifts*ratio).astype(int)) % n] - start
        ok &= np.abs(d[:, :, 0]*v[:, :, 1] - d[:, :, 1]*v[:, :, 0]) < .021*length
    r = ids[:, 0][ok.any(axis=1)]
    if len(r) < 30:
        return None
    k = (ok*length).argmax(axis=1)[r]
    phi = np.arctan2(v[r, k, 1], v[r, k, 0])
    return _orthogonal_axis(phi, length[r, k], fraction=.90, spread=1.7, minimum=7)


class Atlas:
    """Metric boundary field and a coarse, full-circle correlation lattice."""
    def __init__(self, info, cells, *, signed_recheck=False):
        self.signed_recheck = signed_recheck
        self._axis_fit = _start_axis if signed_recheck else _wall_axis
        self.r = float(info["resolution"])
        self.origin = np.array(info["origin"][:2], dtype=float)
        self.cells = np.asarray(cells)
        if (self.cells.ndim != 2 or self.cells.size > 4_000_000 or
                not .004 <= self.r <= .10 or not np.any(cells == 100) or
                not np.any(cells == 0) or not np.isfinite(self.origin).all()):
            raise ValueError("请核对场地图的分辨率、已知墙格和自由区域")
        # Evaluate the distance transform on subcells. Repeating a cell
        # preserves every occupied/unknown area, but reduces interpolation
        # error near staircase corners. Never resample the navigation map.
        factor = max(1, round(self.r/.016667))
        if factor > 1 and self.cells.size*factor**2 <= 2_000_000:
            self.r /= factor
            self.cells = np.repeat(np.repeat(self.cells, factor, 0), factor, 1)
        cells = self.cells
        free = np.uint8(cells == 0)
        def distance(mask):
            return cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * self.r
        self.space = distance(free)
        self.axis, centre = _room_box(self.space)
        self.centre = None if centre is None else self.origin+(centre+.5)*self.r
        signed = self.space - distance(1 - free)
        signed -= np.sign(signed) * (self.r/2)
        # Unknown cells constrain the centre, but must not count as wall evidence.
        known = distance(np.uint8(cells != 100))
        self.wall = np.clip((.085 + self.r/2 - known)/.045, 0., 1.)
        self.sd = cv2.GaussianBlur(signed, (0, 0), max(.53, .017/self.r))
        self.gy, self.gx = np.gradient(self.sd, self.r)
        self.coarse = np.exp(-.5*(self.sd/.061)**2) * np.clip((.16-known)/.095, 0., 1.)
        self._lattice = None

    def _grid(self):
        # 4.5 cm and 4 degrees in this arena, keeping the most separated local peaks.
        step = max(1, round(.045/self.r))
        space = self.space[::step, ::step]
        iy, ix = np.nonzero(space >= .075)
        if not 1 <= len(ix) <= 24000:
            raise ValueError("没有合适的车身中心或地图超出小场地范围")
        pad = int(math.ceil(5.25/self.r))
        padded = np.pad(np.uint8(self.coarse*250), pad)
        stride = padded.shape[1]
        start = ((iy*step + pad)*stride + ix*step + pad).astype(np.int32)
        xy = np.column_stack((ix, iy)) * step
        angles = np.arange(90)*math.tau/90 - math.pi
        self._lattice = (space.shape, iy, ix, xy, angles, padded.ravel(), stride, start)

    def _peaks(self, points):
        if self._lattice is None:
            self._grid()
        shape, iy, ix, xy, angles, table, stride, start = self._lattice
        rays = points[np.linspace(0, len(points), min(84, len(points)), endpoint=False, dtype=int)]
        c, s = np.cos(angles)[:, None], np.sin(angles)[:, None]
        dx = np.rint((c*rays[:, 0] - s*rays[:, 1])/self.r).astype(np.int32)
        dy = np.rint((s*rays[:, 0] + c*rays[:, 1])/self.r).astype(np.int32)
        scores = np.empty((len(angles), len(start)), dtype=np.float32)
        for row, offsets in zip(scores, dx + dy*stride):
            row[:] = table[start[:, None] + offsets].sum(axis=1, dtype=np.int32)
        # Max filter in translation, rolling (periodic) maximum over headings.
        volume = np.full((len(angles), *shape), -1., dtype=np.float32)
        volume[:, iy, ix] = scores
        kernel = np.ones((5, 5), np.uint8)
        maxima = np.array([cv2.dilate(image, kernel)[iy, ix] for image in volume])
        local = maxima.copy()
        for shift in (-2, -1, 1, 2):
            np.maximum(local, np.roll(maxima, shift, axis=0), out=local)
        aa, bb = np.where(scores >= local)
        best = np.argsort(-scores[aa, bb])[:36]
        return np.column_stack((self.origin + (xy[bb[best]]+.5)*self.r, angles[aa[best]]))

    def _coords(self, poses, points):
        dx, dy = _rotated(poses, points)
        x = (poses[:, 0:1] + dx - self.origin[0])/self.r - .5
        y = (poses[:, 1:2] + dy - self.origin[1])/self.r - .5
        return dx, dy, x, y

    def _challenge(self, poses, points, heading):
        """Explicitly test rotated rooms the coarse peak filter may have missed.

        A nearby robot can shift a peak by a few cells and hide the mirror
        solution. Make the best fits compete against quarter- and half-turn
        copies even if those copies were not local maxima. The rectangle
        supplies extra *proposals* only. Every one is independently refit and
        checked for wall support, occlusion and ambiguity like the originals.
        """
        if self.centre is None:
            return poses
        # First seeds are the highest lattice correlations. Also include the
        # best after refinement, which may have started much lower in the list.
        _, _, _, w, _ = self._system(poses, points, .05)
        best = int(np.argmax(w.mean(axis=1)))
        seeds = poses[np.unique([0, 1, 2, best])] if len(poses) >= 3 else poses
        copies = []
        for quarter in (1, 2, 3):
            a = quarter*math.pi/2
            c, s = math.cos(a), math.sin(a)
            xy = (seeds[:, :2]-self.centre) @ np.array([[c, s], [-s, c]]) + self.centre
            copies.append(np.column_stack((xy, seeds[:, 2]+a)))
        challengers = self._refine(np.vstack(copies), points, heading=heading)
        return np.vstack((poses, challengers))

    def _system(self, poses, points, scale, bias=None, mask=None, *, local=False):
        dx, dy, x, y = self._coords(poses, points)
        err = _sample(self.sd, x, y, -.5)
        gx = _sample(self.gx, x, y)
        gy = _sample(self.gy, x, y)
        # A raster can include every cell touched by a wall. Its apparent face
        # then sits slightly *inside* the free room. Estimate ONE offset shared
        # by all directions, never move the walls used for planning or clearance.
        if bias is None:
            median = (np.median(err, axis=1) if mask is None else
                      np.nanmedian(np.where(mask, err, np.nan), axis=1))
            bias = np.clip(-median, -.018, .042)
        err = err + bias[:, None]
        jac = np.stack((gx, gy, dx*gy - dy*gx, np.ones_like(gx)), axis=2)
        w = _sample(self.wall, x, y)
        if local:
            # Welsch weights for a local check only. Do not use this narrow
            # kernel in the global search, ranking, or the driving guard.
            w = w * np.exp(-(err/scale)**2)
        else:
            w = w / (1 + (err/scale)**2)
        if mask is not None:
            w *= mask
        wj = jac.transpose(0, 2, 1) * w[:, None]
        return wj @ jac, (wj @ err[:, :, None])[:, :, 0], err, w, bias

    def _refine(self, poses, points, mask=None, heading=None, *, local=False):
        # All poses are refined independently. Far returns on people or a second
        # robot are downweighted instead of pulling the entire fit towards them.
        poses = poses.copy()
        bias = self._system(poses, points, .05, mask=mask)[4] if local else np.zeros(len(poses))
        scales = (.03,)*14 if local else (.08, .065, .055, .045, .037, .032, .03, .03, .03, .03)
        for scale in scales:
            a, b, _, _, _ = self._system(poses, points, scale, bias, mask, local=local)
            if heading is not None:
                # Stabilise yaw without choosing any of the four possible
                # headings. Only nudge candidates already near a measured axis.
                valid = np.isfinite(heading)
                diff = (poses[:, 2]-np.where(valid, heading, 0.)+math.pi/4) % (math.pi/2)-math.pi/4
                weight = np.where(valid & (np.abs(diff) <= .11), .32*len(points)/(1+(diff/.055)**2), 0.)
                a[:, 2, 2] += weight
                b[:, 2] += diff*weight
            a[:, 3, 3] += 4.
            b[:, 3] += 4.*bias
            step = np.linalg.solve(a + np.eye(4)*.12, b[..., None])[..., 0]
            poses -= np.clip(step[:, :3], -.035, .035)
            bias = np.clip(bias-step[:, 3], -.018, .042)
            if scale == .03 and np.max(np.abs(step)) < .0002:
                break
        poses[:, 2] = (poses[:, 2]+np.pi) % (2*np.pi) - np.pi
        return poses

    def stability(self, leaders, angles, points, laser, heading, *, recheck=False, declared=False):
        """Remove each quadrant and let *all* leading rooms refit on what remains.

        Keeping the runner-up fixed penalises a plausible alternative twice if
        a large nearby object was what biased that alternative in the first place.
        """
        sector = np.floor(angles*6/math.pi).astype(int) % 12
        keep = ((sector - np.arange(12)[:, None]) % 12) >= 3
        proposals = np.repeat(np.asarray(leaders), len(keep), axis=0)
        mask = np.tile(keep, (len(leaders), 1))
        hints = None
        if heading is not None:
            # Repeat the line measurement on the retained points only.
            axes = [self._axis_fit(points[k]) for k in keep]
            hints = np.tile([np.nan if a is None else self.axis-a for a in axes], len(leaders))
        other = self._refine(proposals, points, mask, hints)
        errors = np.asarray([delta(leaders[0], p) for p in other[:len(keep)]])
        _, votes = self._measure(other, points, laser, mask)
        scores = ((votes*mask).sum(axis=1) / mask.sum(axis=1)).reshape(len(leaders), -1)
        # Two seeds can converge to the very same pose on a retained view.
        # That is agreement. Only a *different* location or heading competes.
        refit = other.reshape(len(leaders), len(keep), 3)
        offset = refit[1:] - refit[0]
        same = ((np.linalg.norm(offset[:, :, :2], axis=-1) <= .025) &
                (np.cos(offset[:, :, 2]) >= math.cos(math.radians(2.5))))
        margin = np.where(same, 1., scores[0]-scores[1:])
        result = dict(max_shift_m=float(errors[:, 0].max()), max_yaw_rad=float(errors[:, 1].max()),
                      refit_gap=float(margin.min()))
        # At a declared start, dropping a whole quadrant can remove the
        # *only* rear wall. Separate room ambiguity from pose sensitivity:
        # every competing room must still lose on every refit. Use RMS over
        # the 12 missing sectors only for an independently strong winner.
        # Record both extremes and RMS. Never average away a room change.
        if declared and hints is not None:
            # A screen near the rear can bias both coordinates in the same
            # direction. At least half of the retained views must independently
            # recover perpendicular walls in the winning direction. Do not
            # compare the optimiser's own angle with itself.
            axes = hints[:len(keep)]
            axes = axes[np.isfinite(axes)]
            diff = (axes-leaders[0][2]+math.pi/4) % (math.pi/2)-math.pi/4
            result["wall_axes"] = int(np.count_nonzero(np.abs(diff) <= math.radians(1.75)))
        anchored = (recheck and result.get("wall_axes", 0) >= len(keep)//2 and
                    result["refit_gap"] >= .10 and result["max_shift_m"] <= .075 and
                    result["max_yaw_rad"] <= math.radians(2.5))

        def stable_rms(err):
            dx, da = np.sqrt(np.mean(err*err, axis=0))
            if dx <= .03 and da <= math.radians(1.75):
                result.update(rms_shift_m=float(dx), rms_yaw_rad=float(da))
                return True
            return False
        if anchored and stable_rms(errors):
            return result
        if (recheck and .03 < result["max_shift_m"] < .075 and
                (anchored or result["max_yaw_rad"] <= math.radians(1.75)) and result["refit_gap"] >= .10):
            # A broad refit can snap to a different edge of the same wall.
            # Keep every rival's broad score. Challenge the original pose
            # from six perturbed seeds for EACH of the 12 retained views.
            # All must converge, not just the seed closest to the leader.
            offsets = np.vstack((np.eye(3), -np.eye(3))) * [.015, .015, math.radians(1)]
            seeds = np.repeat(np.asarray(leaders[0]) + offsets, len(keep), axis=0)
            masks = np.tile(keep, (len(offsets), 1))
            axes = None if hints is None else np.tile(hints[:len(keep)], len(offsets))
            fine = self._refine(seeds, points, masks, axes, local=True)
            _, support = self._measure(fine, points, laser, masks)
            quality = ((support*masks).sum(axis=1)/masks.sum(axis=1)).reshape(-1, len(keep))
            err = np.asarray([delta(leaders[0], p) for p in fine])
            if (np.isfinite(err).all() and quality.min() >= .65 and
                    (quality.min(axis=0)-scores[1:]).min() >= .10):
                result.update(broad_shift_m=result["max_shift_m"], broad_yaw_rad=result["max_yaw_rad"],
                              max_shift_m=float(err[:, 0].max()), max_yaw_rad=float(err[:, 1].max()),
                              local_fits=len(fine), min_local_score=float(quality.min()))
                if anchored and result["max_shift_m"] <= .03 and result["max_yaw_rad"] <= math.radians(2.5):
                    stable_rms(err)
        return result

    def _occluded(self, poses, points, laser):
        """Test the free path to each return, including returns near a *far* wall."""
        # Samples 3 cm apart. A grazing ray or a slightly shifted corner is weak
        # evidence. Penalise only deep intrusions before the last 10 cm.
        vectors = points - laser
        lengths = np.hypot(*vectors.T)
        depths = np.arange(.08, max(lengths), .03)
        occlusion = np.zeros((len(poses), len(points)), dtype=np.float32)
        if not len(depths):
            return occlusion
        u, v = (vectors/lengths[:, None]).T
        beam = laser + np.stack((u[:, None]*depths, v[:, None]*depths), axis=-1)
        mask = depths[None, :] < lengths[:, None] - .10
        b = beam.reshape(-1, 2)
        samples = np.empty((len(poses), len(b)), dtype=np.float32)
        for k in range(0, len(b), 20000):
            # Avoid OpenCV's 32767-pixel dimension limit.
            chunk = b[k:k+20000]
            _, _, x, y = self._coords(poses, chunk)
            d = _sample(self.sd, x, y, -.5)
            samples[:, k:k+len(chunk)] = d
        depth = np.min(np.where(mask, samples.reshape(len(poses), *mask.shape), 0.), axis=2)
        return np.clip((-depth-.012)/.036, 0., 1.)

    def _measure(self, poses, points, laser, mask=None):
        poses = np.atleast_2d(poses).astype(float)
        a, _, err, w, bias = self._system(poses, points, .05, mask=mask)
        crossed = self._occluded(poses, points, laser)
        known = np.clip(w * (1 + (err/.05)**2), 0., 1.)
        support = known * (1-crossed)
        vote = .7*np.exp(-.5*(err/.034)**2) + .3*np.exp(-.5*(err/.07)**2)
        votes = vote*support - .35*crossed
        scores = np.mean(votes, axis=1)
        centres = (poses[:, :2] - self.origin)/self.r - .5
        clear = _sample(self.space, centres[:, :1], centres[:, 1:])[:, 0] - self.r/2
        sectors = (np.arctan2(*(points-laser).T[::-1])*6/math.pi % 12).astype(int) % 12
        conditioned = a[:, :3, :3] - a[:, :3, 3:] @ a[:, 3:, :3] / np.maximum(1., a[:, 3:, 3:])
        eig = np.linalg.eigvalsh(conditioned/len(points))
        out = []
        for i, pose in enumerate(poses):
            ok = (np.abs(err[i]) <= .065) & (support[i] >= .5)
            out.append(dict(pose=pose.tolist(), score=float(scores[i]),
                            wall_fraction=float(ok.mean()), crossed_fraction=float(crossed[i].mean()),
                            sectors=_sector_count(sectors, ok), constraint=float(eig[i, 0]),
                            clearance_m=float(clear[i]), rays=len(points),
                            wall_offset_m=float(bias[i])))
        return out, votes

    def measure(self, poses, points, laser):
        # Called on individual live frames too, outside the bounded search.
        # Do not let a bad range allocate an unbounded beam traversal.
        points, laser = np.asarray(points, float), np.asarray(laser, float)
        if (points.ndim != 2 or points.shape[1] != 2 or not 1 <= len(points) <= 5000 or
                laser.shape != (2,) or not np.isfinite(points).all() or
                not np.isfinite(laser).all() or not np.isfinite(poses).all()):
            raise ValueError("雷达复核的点或坐标无效")
        lengths = np.hypot(*(points-laser).T)
        if np.min(lengths) < 1e-5 or np.max(lengths) > 12.:
            raise ValueError("雷达复核量程异常，请检查数据来源")
        return self._measure(poses, points, laser)[0]

    def drift(self, points, centre, score):
        """Can a small displacement explain this scan much better than its TF?

        A scan translated along a wall may still have many wall hits. Test
        nearby translations/rotations without a global search or any correction.
        Require improvement away from a single occluder as well as overall.
        Coordinates here are relative to the laser centre with map-aligned axes.
        """
        if len(points) < 64 or score > .82 or score < .29:
            return None
        pose = np.array([*centre, 0.])
        offsets = np.array([[0.,0.,0.], [-.102,0.,0.], [.102,0.,0.], [0.,.102,0.],
                            [0.,-.102,0.], [0.,0.,.168], [0.,0.,-.168]])
        guess = self._refine(pose+offsets, points)
        rated, votes = self._measure(np.vstack([guess, pose]), points, np.zeros(2))
        k = max(range(len(guess)), key=lambda j: rated[j]["score"])
        alt = rated[k]
        dx, dy, yaw = guess[k]-pose
        gain = alt["score"]-score
        if ((math.hypot(dx, dy) < .09 and abs(yaw) < math.radians(9)) or gain < .115
                or alt["score"] < .65 or alt["wall_fraction"] < .76
                or alt["crossed_fraction"] > .08 or self.problem(alt)):
            return None
        support = _independent_gap(np.arctan2(points[:, 1], points[:, 0]), votes[[k, -1]])
        if support < .04:
            return None
        return float(dx), float(dy), float(yaw)

    @staticmethod
    def problem(item):
        if item["clearance_m"] < .085:
            return "车身中心太靠近墙或未知区，请核对现场"
        if item["sectors"] < 8 or item["constraint"] < .012:
            return "能看清的墙面方向太少，无法可靠判断位置和朝向"
        if item["score"] < .54 or item["wall_fraction"] < .63 or item["crossed_fraction"] > .13:
            return "雷达与地图不符，请核对地图，移开遮挡后重试"
        return ""

    def wall_crossings(self, pose, points, laser, support):
        """Can the alternative explain a fan of returns beyond a known wall?

        Nearby objects (including the other robot) shorten a ray. They
        cannot explain a far return *through* a solid wall. Count only
        long returns which agree with the leader and cross the interior
        of known occupied cells. Unknown, wall fringes, sparse spurious
        hits, and rays near their own endpoints are not evidence.
        The subtraction of a full cell diagonal covers both half-cell
        quantisation errors. The extra margin grows with range.
        """
        rays = points - laser
        distances = np.linalg.norm(rays, axis=1)
        valid = (support > .76) & (distances > .95)
        if valid.sum() < 16:
            return 0
        rays, distances = rays[valid], distances[valid]
        bearings = np.arctan2(rays[:,1],rays[:,0])
        depths = np.arange(.30, min(2.7, distances.max()-.25), .018)
        vectors = rays / distances[:,None]
        xy = in_map(laser + (vectors[:,None,:] * depths[None,:,None]).reshape(-1,2), pose)
        x,y = np.floor((xy-self.origin)/self.r).astype(int).T
        inside = (x>=0)&(x<self.cells.shape[1])&(y>=0)&(y<self.cells.shape[0])
        walls = cv2.distanceTransform(np.uint8(self.cells == 100),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        width = np.zeros(len(x))
        width[inside] = walls[y[inside],x[inside]]*self.r - self.r*math.sqrt(2)
        through = ((width.reshape(len(rays),-1) > .020+depths*.012) &
                   (depths < distances[:,None]-.25))
        # Count unique 1 degree bins so a high-rate lidar does not win
        # by density alone, then require a coherent arc in a 35° window.
        hit = np.floor(np.degrees(bearings[through.any(axis=1)])).astype(int)%360
        bins = np.bincount(hit,minlength=360)>0
        return int(np.convolve(np.r_[bins,bins[:34]],np.ones(35),mode="valid").max())

    def _start_choices(self, bay, ranked, selected):
        """Use only the declared side and facing direction, never a start pose.

        The best unconstrained estimate must already lie in the chosen start.
        Keep a wider buffer for rivals, including nearby alternatives on the
        same side. Eliminate only clear contradictions such as a half turn.
        """
        from sign_wall import WALL_NORMAL, WALL_YAW, team_grid
        if (bay not in ("a1", "a2") or self.centre is None or not team_grid(
                dict(origin=[*self.origin, 0.], resolution=self.r), self.cells)):
            raise ValueError("A1、A2 起点提示只适用于组内实测图")
        right = np.array([WALL_NORMAL[1], -WALL_NORMAL[0]])
        side = right if bay == "a1" else -right
        def relative(i):
            x, y, yaw = ranked[i]["pose"]
            xy = np.array([x, y]) - self.centre
            return xy @ side, xy @ WALL_NORMAL, angle_diff(yaw, WALL_YAW)
        lateral, depth, turn = relative(selected[0])
        if lateral < .43 or depth > -.18 or turn > math.radians(30):
            return selected, (f"雷达首选与 {bay.upper()} 摆放不符。面向三张牌，"
                              "右下是 A1，左下是 A2。其他位置请去掉起点选项")
        keep = []
        for i in selected:
            lateral, depth, turn = relative(i)
            if lateral > .18 and depth < .10 and turn < math.radians(105):
                keep.append(i)
        # Keep independent challenges even when the coarse sweep returned
        # only one or two poses in this part of the arena.
        if len(keep) < 3:
            keep += [i for i in selected if i not in keep][:3-len(keep)]
            keep.sort(key=selected.index)
        return keep, None

    def solve(self, points, laser=(0., 0.), *, sign=None, peer_xy=None, diagonal=False, bay=None,
              opposed_to=None):
        points = np.asarray(points, dtype=float)
        laser = np.asarray(laser, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 2 or not 72 <= len(points) <= 1440 or
                laser.shape != (2,) or not np.isfinite(points).all() or not np.isfinite(laser).all()
                or np.linalg.norm(laser) > .2 or np.max(np.linalg.norm(points, axis=1)) > 5.2):
            raise ValueError("有效雷达点数、范围或雷达外参异常")
        vectors = points - laser
        angles = np.arctan2(*vectors.T[::-1])
        if np.any(np.hypot(*vectors.T) < .05) or _sector_count(
                (angles*6/math.pi % 12).astype(int) % 12, np.ones(len(points), bool)) < 8:
            raise ValueError("雷达覆盖不足，请移开遮挡并保持静止")
        order = np.argsort(angles)
        points = points[order]
        axis = self._axis_fit(points) if self.axis is not None else None
        heading = None if axis is None else self.axis-axis
        poses = self._refine(self._peaks(points), points, heading=heading)
        poses = self._challenge(poses, points, heading)
        ranked, votes = self._measure(poses, points, laser)
        distinct, selected = [], []
        for i in sorted(range(len(ranked)), key=lambda k: -ranked[k]["score"]):
            item = ranked[i]
            if not any(d < .075 and a < .105 for d, a in
                       (delta(item["pose"], q["pose"]) for q in distinct)):
                distinct.append(item)
                selected.append(i)
        raw = distinct[0]
        evidence = None
        conflict = False
        if sign is not None:
            from sign_wall import exclude_backwards, team_grid, wall_support
            if not team_grid(dict(origin=[*self.origin, 0.], resolution=self.r), self.cells):
                raise ValueError("门牌墙只在组内实测地图上标定过。换图请只用 locate")
            # Reject only hypotheses pointing far away from a confirmed wall.
            # Never use the fruit identity or a room lookup to place the robot.
            keep = [i for i in selected if not exclude_backwards(ranked[i]["pose"], sign)]
            if len(keep) >= 2:
                selected = keep
                distinct = [ranked[i] for i in selected]
            top = distinct[0]
            supported = wall_support(top["pose"], points, laser, sign)
            card_conflict = len(keep) < 2 or not supported
            conflict = (card_conflict or raw["score"]-top["score"] > .045 or
                        top["score"] < .78 or top["wall_fraction"] < .84)
            evidence = dict(sign, laser_support=supported, pure_laser_best=raw,
                            excluded=sum(exclude_backwards(r["pose"], sign) for r in ranked))
        bay_reason, excluded = None, 0
        if bay is not None:
            if peer_xy is not None or diagonal:
                raise ValueError("A1、A2 只用于单车起点")
            keep, bay_reason = self._start_choices(bay, ranked, selected)
            excluded = len(selected)-len(keep)
            selected = keep
            distinct = [ranked[i] for i in keep]
        mirror = None
        if opposed_to is not None:
            from sign_wall import WALL_YAW, WALL_NORMAL, team_grid
            if (not self.signed_recheck or sign is not None or bay or peer_xy is not None or
                    not diagonal or not team_grid(dict(origin=[*self.origin, 0.], resolution=self.r), self.cells)
                    or not opposed_pair(self.centre, opposed_to, distinct)):
                raise ValueError("对角复核未找到可信的镜像对，请核对两车朝向和位置")
            # Broad half-plane buffers keep local competitors, including those
            # outside the narrow acceptance cone. Still require two challengers.
            right = np.array([WALL_NORMAL[1], -WALL_NORMAL[0]])
            def plausible(p):
                rel = np.array(p[:2]) - self.centre
                return (rel @ right < .10 and rel @ WALL_NORMAL > -.10 and
                        math.cos(p[2] - WALL_YAW) < .10)
            keep = [i for i in selected if plausible(ranked[i]["pose"])]
            if (len(keep) < 3 or keep[0] not in selected[:2] or
                    not diagonal_geometry(opposed_to, ranked[keep[0]]["pose"])):
                raise ValueError("对角复核的独立候选不足，保持静止")
            mirror = dict(anchor=list(opposed_to), original=distinct[:2], excluded=len(selected)-len(keep))
            selected = keep
            distinct = [ranked[i] for i in selected]
        peer = None
        if peer_xy is not None:
            if (sign or len(peer_xy) != 2 or not np.isfinite(peer_xy).all()
                    or math.dist(distinct[0]["pose"][:2],peer_xy) < .55):
                raise ValueError("不能用同伴位置更换首选位置或代替门牌")
            if diagonal:
                if (len(distinct) < 4 or not same_bay_alias(distinct[1]["pose"],distinct[0]["pose"],peer_xy)):
                    raise ValueError("对角摆位没有排除唯一同侧候选")
                keep = [selected[0], *selected[2:]]
            else:
                keep = [i for i in selected if math.dist(ranked[i]["pose"][:2],peer_xy) > COINCIDENT]
            if len(keep) < 3 or len(keep)==len(selected) or keep[0] != selected[0]:
                raise ValueError("同伴位置未排除重叠候选或剩余独立候选不足")
            peer = dict(xy=list(peer_xy),excluded=len(selected)-len(keep),removed=distinct[1],diagonal=diagonal)
            selected = keep
            distinct = [ranked[i] for i in keep]
        gap = distinct[0]["score"] - distinct[1]["score"] if len(distinct) > 1 else 0.
        if peer is not None:
            # A narrow doorway can contain all the evidence that distinguishes
            # the next two rooms. Only after an independent peer has disallowed
            # a co-located runner-up, test ONE further alternative for a physical
            # contradiction. Keep the original best pose and raw score gap.
            best, other = distinct[:2]
            if (len(selected) >= 5 and best["score"] >= .90 and
                    best["wall_fraction"] >= .95 and best["crossed_fraction"] < .015 and
                    best["score"]-other["score"] >= .15 and
                    other["crossed_fraction"] >= .075 and other["wall_fraction"] <= .86):
                count = self.wall_crossings(other["pose"], points, laser, votes[selected[0]])
                if count >= 15:
                    peer["solid_wall"] = dict(degree_bins=count, rejected=other)
                    selected.pop(1)
                    distinct.pop(1)
        top = distinct[0]
        stable_gap = _independent_gap(angles[order], votes[selected[:6]])
        # At a clean, high-support placement even the contour of a second,
        # almost symmetric room may match most rays. Require extra separation
        # as clutter, through-wall returns or map noise increase.
        required = .04 + min(.06, max(0., .942-top["score"])*.40)
        # A board flush with a wall can look like a partition across the
        # arena. If the next room also explains nine rays in ten with almost
        # no wall crossings, require it to have at least twice the residual
        # cost of the winner. Keep the absolute test on near-perfect scans.
        if len(distinct) > 1:
            other = distinct[1]
            if other["wall_fraction"] >= .90 and other["crossed_fraction"] <= .02:
                required = max(required, 1.-top["score"])
        # A degraded scan needs independent evidence outside the most
        # distinctive sector. Avoid an exact match to a single passing robot.
        independent = .012 + .45*(required-.04)
        reason = self.problem(top) or bay_reason or ""
        if conflict:
            if card_conflict:
                reason = "门牌方向、牌子大小或后墙雷达不一致，请核对门牌位置和遮挡，不要用手机图定位"
            else:
                reason = (f"门牌可见，但雷达与地图不够吻合（贴墙 {top['wall_fraction']:.0%}，"
                          f"穿墙 {top['crossed_fraction']:.0%}）。请核对起点和附近挡板")
        if not reason and (gap < required or stable_gap < independent):
            reason = AMBIGUOUS
        stability = None
        if not reason:
            # Only a consistent physical cue and an unchanged, well-separated
            # pure-laser winner can trigger the additional local check.
            recheck = (self.signed_recheck and (sign is not None or bay is not None) and top is raw and
                       stable_gap >= .10 and top["crossed_fraction"] <= .08)
            stability = self.stability([d["pose"] for d in distinct[:3]], angles[order],
                                       points, laser, heading, recheck=recheck or mirror is not None,
                                       declared=mirror is not None or (bay is not None and top["score"] >= .78))
            if ("rms_shift_m" not in stability and
                    (stability["max_shift_m"] > .03 or stability["max_yaw_rad"] > math.radians(1.75))):
                reason = ("去掉部分雷达后定位变化过大，可能只看到了单面墙。"
                          "检查遮挡和起点朝向，仍失败可在 RViz 点 2D Pose Estimate")
            elif stability["refit_gap"] < independent:
                reason = AMBIGUOUS
        if mirror and not reason and (stable_gap < .10 or stability["refit_gap"] < .10 or
                                      stability.get("wall_axes", 0) < 6 or stability["max_shift_m"] > .045):
            reason = AMBIGUOUS
        return dict(accepted=not reason, reason=reason, gap=gap, required_gap=required, mirror=mirror,
                    peer=peer, bay=bay, bay_excluded=excluded,
                    independent_gap=stable_gap, required_independent=independent,
                    stability=stability, best=top, sign=evidence, axis_mod_quarter_turn=heading,
                    alternatives=distinct[1:4], tested=len(ranked))


class TrackingGuard:
    """Passive check at the scan timestamp. No continuous pose corrections.

    A poor view for one frame is common while turning or passing a person.
    A repeated mismatch is latched so a later good view cannot resume a goal.
    """
    def __init__(self, atlas, *, drift_only=False):
        self.atlas = atlas
        self.drift_only = drift_only
        self.off = None
        self.streak = 0
        self.last = self.good = self.bad = 0
        self.failure = ""
        self.report = dict(samples=0, worst_streak=0, longest_drift=0)

    def observe(self, stamp, xy, centre):
        if stamp <= self.last or self.failure:
            return
        if stamp-self.last > 550_000_000:
            self.off = None
            self.streak = 0
            self.good = self.bad = 0
        self.last = stamp
        xy = np.asarray(xy)
        points = xy[::max(1, len(xy)//120)] - centre
        fit = score = 0.
        correction = None
        if len(points) >= 32:
            # Directions were already rotated by map -> base_scan at exposure.
            obs = self.atlas.measure([[*centre, 0.]], points, np.zeros(2))[0]
            fit, score = obs["wall_fraction"], obs["score"]
            if fit >= .48 or self.drift_only:
                correction = self.atlas.drift(points, centre, score)
        if correction is None:
            self.off = None
            self.streak = 0
        else:
            if (self.off is None or math.dist(self.off[:2], correction[:2]) > .055
                    or angle_diff(self.off[2], correction[2]) > math.radians(5)):
                self.streak = 0
                self.off = correction
            self.streak += 1
            self.report.update(last_drift_m=round(math.hypot(*correction[:2]), 4),
                               last_laser_delta_m=[round(float(v), 4) for v in correction[:2]],
                               last_drift_deg=round(math.degrees(correction[2]), 2),
                               longest_drift=max(self.streak, self.report["longest_drift"]))
        # A pair already has its own wall/return and freshness checks, with
        # the other robot removed. Add only the new independent drift test.
        if not self.drift_only and (fit < .48 or score < .29):
            self.bad += 1
            self.good = 0
        else:
            self.bad = 0
            self.good = 0 if self.streak else self.good + 1
        self.report.update(samples=self.report["samples"]+1, stamp_ns=stamp,
                           wall_fraction=round(fit, 4), score=round(score, 4),
                           worst_streak=max(self.bad, self.report["worst_streak"]))
        if self.bad >= 4:
            self.failure = f"连续 {self.bad} 帧雷达与地图不符，贴墙 {fit:.0%}"
        elif self.streak >= 4:
            self.failure = (f"连续 {self.streak} 帧雷达提示定位偏移，"
                            f"约 {100*self.report['last_drift_m']:.1f} cm、"
                            f"{self.report['last_drift_deg']:+.1f}°")
        if self.failure:
            self.report["failure"] = self.failure

    def check(self, now, before_start=False):
        if self.failure:
            raise RuntimeError(self.failure+"。确认停车后退出 nav，重新 locate 和预览")
        if not self.last or abs(now-self.last) > 550_000_000:
            raise RuntimeError("缺少新鲜的雷达同帧地图变换，请检查定位和网络")
        if before_start and self.good < 2:
            raise RuntimeError("等待连续两帧雷达与地图吻合")
