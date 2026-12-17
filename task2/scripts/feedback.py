"""Independent observations for the swap supervisor. No ROS dependency."""

import math
from collections import deque

import cv2
import numpy as np


class WallFit:
    """Fraction of finite scan endpoints near a known, occupied map cell.

    Use the scan's optical origin and acquisition-time TF. A hit on the
    other robot is not evidence against localisation. Unknown space is
    never counted as a wall. This is a consistency test, not localisation.
    """

    def __init__(self, grid):
        self.grid = grid
        cells = np.array(grid.costs).reshape(grid.height, grid.width)
        outside = (cells != 254).astype(np.uint8)
        self.distance = cv2.distanceTransform(
            outside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        ) * grid.resolution

    def tracking_guards(self, keys):
        """Share the immutable wall field, never the two robots' drift histories."""
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "task1" / "scripts"))
        try:
            from global_localisation import Atlas, TrackingGuard
        finally:
            sys.path.pop(0)
        g = self.grid
        p = g.origin.position
        cells = np.array(g.costs).reshape(g.height, g.width)
        occupancy = np.where(cells == 254, 100, np.where(cells == 0, 0, -1))
        atlas = Atlas(dict(origin=[p.x, p.y, 0.], resolution=g.resolution), occupancy.astype(np.int8))
        return {k: TrackingGuard(atlas, drift_only=True) for k in keys}

    def score(self, scan, sensor_pose, peer, *, tracker=None, stamp_ns=0):
        x, y, yaw = sensor_pose
        if (not all(math.isfinite(v) for v in (x, y, yaw, scan.angle_min, scan.angle_increment,
                                                scan.range_min, scan.range_max))
                or scan.angle_increment == 0 or not 0 <= scan.range_min < scan.range_max):
            return 0, 0.
        step = max(1, len(scan.ranges) // 100)
        r = np.asarray(scan.ranges[::step], dtype=float)
        angles = yaw + scan.angle_min + np.arange(len(r)) * step * scan.angle_increment
        valid = np.isfinite(r) & (r > scan.range_min) & (r < scan.range_max - 0.01)
        px = x + r[valid] * np.cos(angles[valid])
        py = y + r[valid] * np.sin(angles[valid])
        fixed = np.hypot(px - peer[0], py - peer[1]) > 0.32
        if tracker is not None:
            tracker.observe(stamp_ns, np.column_stack((px[fixed], py[fixed])), [x, y])
        ox, oy = self.grid.origin.position.x, self.grid.origin.position.y
        ix = np.floor((px[fixed] - ox) / self.grid.resolution).astype(int)
        iy = np.floor((py[fixed] - oy) / self.grid.resolution).astype(int)
        inside = (ix >= 0) & (iy >= 0) & (ix < self.grid.width) & (iy < self.grid.height)
        hits = self.distance[iy[inside], ix[inside]]
        return len(ix), float(np.count_nonzero(hits <= 0.16)) / max(1, len(ix))


class Stationary:
    """A single low-speed reading or a long gap cannot prove a physical stop."""
    def __init__(self):
        self.last = self.start = None

    def update(self, stamp, speed, turn):
        if self.last is not None:
            if stamp <= self.last:
                return
            if stamp - self.last > 250_000_000:
                self.start = None
        self.last = stamp
        if not (0 <= speed <= .02 and 0 <= turn <= .05):
            self.start = None
        elif self.start is None:
            self.start = stamp

    def confirmed(self):
        return self.start is not None and self.last - self.start >= 150_000_000


class MotionWatch:
    """A transient poor scan freezes release. Sustained loss aborts the trial."""

    def __init__(self, robot):
        self.robot = robot
        self.history = deque()
        self.last_scan = 0
        self.good = self.bad = 0
        self.fit = None
        self.disagreement = 0.
        self.last_heading = None

    def heading(self, stamp_ns, yaw):
        """Use the timestamp of the laser TF, allowing the +/-pi transition."""
        if not math.isfinite(yaw):
            raise RuntimeError(f"{self.robot}: invalid laser heading")
        if self.last_heading:
            previous, angle = self.last_heading
            dt = (stamp_ns - previous) / 1e9
            if dt <= 0:
                return
            if abs(math.remainder(yaw-angle, math.tau)) > .22 + 1.2*dt:
                raise RuntimeError(f"{self.robot}: map heading jump. 停车后退出 nav，重新 locate 和预览")
        self.last_heading = (stamp_ns, yaw)

    @property
    def ready(self):
        return self.good >= 2

    def scan(self, stamp_ns, count, fit):
        # Replaying a frame cannot confirm localisation or count as new evidence.
        if stamp_ns <= self.last_scan:
            return
        self.last_scan = stamp_ns
        self.fit = fit
        if count >= 10 and fit >= 0.40:
            self.good += 1
            self.bad = 0
        else:
            self.good = 0
            self.bad += 1
            if self.bad >= 3:
                raise RuntimeError(f"{self.robot}: LaserScan/map mismatch for {self.bad} scans "
                                   f"({count} returns, {fit:.0%} near walls)")

    def check_age(self, now_ns, wall, received, header):
        if (wall - received > 0.5 or header <= 0 or abs(now_ns - header) > 500_000_000
                or not self.last_scan or abs(now_ns - self.last_scan) > 550_000_000):
            raise RuntimeError(f"{self.robot}: scan or acquisition-time transform stale")

    def motion(self, stamp_ns, position, wheel):
        """Compare net displacement in two frames, never raw odom coordinates.

        Wheel odometry and AMCL are correlated, so this can flag an abrupt
        correction or substantial slip, but cannot measure absolute slip.
        """
        if not all(math.isfinite(v) for v in (*position, *wheel)):
            raise RuntimeError(f"{self.robot}: invalid pose")
        if self.history:
            previous, last, _ = self.history[-1]
            dt = (stamp_ns - previous) / 1e9
            if dt < 0:
                raise RuntimeError(f"{self.robot}: odometry time reversed")
            if dt == 0:
                return
            if math.dist(position, last) > 0.12 + dt * 0.35:
                raise RuntimeError(f"{self.robot}: sudden map pose jump")
        self.history.append((stamp_ns, position, wheel))
        while stamp_ns - self.history[0][0] > 1_200_000_000:
            self.history.popleft()
        start, p, w = self.history[0]
        self.disagreement = abs(math.dist(p, position) - math.dist(w, wheel))
        if stamp_ns - start >= 400_000_000 and self.disagreement > 0.12:
            raise RuntimeError(f"{self.robot}: wheel/map displacement mismatch "
                               f"({self.disagreement:.3f} m), check grip and localisation")


def scan_points(scan, pose, peer):
    """Endpoints in the sensor's own frame. Do not match the passing robot."""
    r = np.asarray(scan.ranges, dtype=float)
    a = scan.angle_min + np.arange(len(r)) * scan.angle_increment
    valid = np.isfinite(r) & (r > scan.range_min) & (r < scan.range_max-.01)
    r = np.where(valid, r, np.nan)
    x, y, yaw = pose
    fixed = np.hypot(x+r*np.cos(a+yaw)-peer[0], y+r*np.sin(a+yaw)-peer[1]) > .32
    r = np.where(fixed, r, np.nan)
    return np.column_stack((r*np.cos(a), r*np.sin(a)))


def align_scans(old, new, guess):
    """Point-to-line scan alignment, local linear steps, no map or truth data.

    Normals are only trusted across neighbouring beams on the same surface.
    Poor overlap and a single flat wall cannot constrain all three components.
    Return None for weak evidence, never guess zero displacement.
    """
    if min(len(old), len(new)) < 32 or not all(map(math.isfinite, guess)):
        return None
    left, centre, right = old[:-4], old[2:-2], old[4:]
    tangents = right-left
    lengths = np.linalg.norm(tangents, axis=1)
    useful = ((lengths > .025) & (lengths < .30)
              & (np.linalg.norm(centre-(left+right)/2, axis=1) < .035))
    p = centre[useful]
    normals = tangents[useful, ::-1]*np.array([-1., 1.])/lengths[useful, None]
    q = new[::max(1, len(new)//120)]
    q = q[np.isfinite(q).all(axis=1)]
    if min(len(q),len(p)) < 28:
        return None
    x, y, angle = guess
    for iteration in range(8):
        c, s = math.cos(angle), math.sin(angle)
        rotated = q @ np.array([[c, s], [-s, c]])
        live = rotated + (x, y)
        d2 = ((live[:, 0, None]-p[:, 0])**2 + (live[:, 1, None]-p[:, 1])**2)
        closest = d2.argmin(axis=1)
        n = normals[closest]
        err = np.sum(n*(p[closest]-live), axis=1)
        # A receding edge or a newly visible doorway is not a reliable pair.
        use = (d2[np.arange(len(q)), closest] < .24**2) & (np.abs(err) < (.18 if iteration<2 else .08))
        if use.sum() < max(28, .50*len(q)):
            return None
        J = np.column_stack((n, rotated[:,0]*n[:,1] - rotated[:,1]*n[:,0]))[use]
        correction, _, rank, singular = np.linalg.lstsq(J, err[use], rcond=None)
        if rank < 3 or singular[-1] < .10*singular[0]:
            return None
        dx, dy, da = correction
        x, y, angle = x+dx, y+dy, angle+da
        if np.linalg.norm(correction) < .001:
            rms = float(np.sqrt(np.mean(err[use]**2)))
            if rms <= .035:
                return x, y, angle, int(use.sum()), rms
            break
    return None


class ScanMotion:
    """Optional SIM cross-check. A positive mismatch can veto, never authorise."""

    def __init__(self, angle_limit=.14):
        if not .05 <= angle_limit <= .25:
            raise ValueError("Use a finite SIM yaw threshold from 0.05 to 0.25 rad")
        self.angle_limit = angle_limit
        self.past = deque()
        self.last = self.bad = 0

    def measure(self, stamp, scan, pose, peer):
        if stamp <= self.last:
            return None
        if stamp-self.last > 350_000_000:
            self.past.clear()
            self.bad = 0
        self.last = stamp
        points = scan_points(scan, pose, peer)
        self.past.append((stamp, pose, points))
        while stamp-self.past[0][0] > 1_100_000_000:
            self.past.popleft()
        t, (x, y, yaw), old = self.past[0]
        if stamp-t < 800_000_000:
            return None
        dx, dy = pose[0]-x, pose[1]-y
        c, s = math.cos(yaw), math.sin(yaw)
        estimate = (c*dx+s*dy, -s*dx+c*dy, math.remainder(pose[2]-yaw, math.tau))
        fit = align_scans(old, points, estimate)
        if fit is None:
            self.bad = 0
            return None
        error = math.dist(fit[:2], estimate[:2])
        turn = abs(math.remainder(fit[2]-estimate[2], math.tau))
        self.bad = self.bad+1 if (error > .07 or turn > self.angle_limit) else 0
        return (round((stamp-t)/1e9, 3), round(error, 5), round(turn, 5),
                fit[3], round(fit[4], 5), self.bad)
