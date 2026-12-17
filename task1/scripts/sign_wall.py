"""Optional visual disambiguation for the surveyed fruit wall.

Only use when all task cards are on the same original wall and the camera
faces forward. Colours, marker IDs and room assignments are NOT pose priors.
Camera intrinsics are not assumed to be calibrated. Only a large disagreement
in direction can exclude a candidate and the laser has to see the wall too.
"""
from collections import deque
import hashlib
import math
from pathlib import Path

import cv2
import numpy as np
import yaml

from vision_core import ArucoReader


# Measured wall axis in map coordinates from the three aligned parking bays.
# One absolute direction for the whole room, not a table of robot poses.
WALL_YAW = 1.04251
WALL_NORMAL = np.array([math.cos(WALL_YAW), math.sin(WALL_YAW)])
WALL_PLANE = 1.016   # n dot X, metres, in the team's map
TEAM_GRID = "33263270884a14c1248877d42e49e881645e1a6230a46f0ee2d9ec7ed13eb554"


def team_grid(info, cells):
    """Accept only identical metric geometry, including exact subcell copies."""
    k = cells.shape[0] // 112
    if (not 1 <= k <= 6 or cells.shape != (112*k,106*k)
            or abs(info["resolution"]*k-.05) > 1e-9 or info["origin"] != [-3.56,-2.33,0.]):
        return False
    base = np.int8(cells[::k, ::k])
    return (hashlib.sha256(base.tobytes()).hexdigest() == TEAM_GRID and
            np.array_equal(cells, np.repeat(np.repeat(base, k, 0), k, 1)))


class SignFrames:
    """Keep only geometry and timestamps from three successive, consistent frames."""
    def __init__(self, config=None):
        if config is None:
            path = Path(__file__).resolve().parents[1]/"config/real_mission.yaml"
            config = yaml.safe_load(path.read_text())
        self.reader = ArucoReader(config)
        self.frames = deque(maxlen=3)
        self.last = 0

    def push(self, image, stamp):
        if stamp <= self.last:
            return
        self.last = stamp
        ids, labels, corners = self.reader.detect(image)
        height, width = image.shape[:2]
        choices = []
        for code, label, points in zip(ids, labels, corners):
            if not label or ids.count(code) != 1:
                continue
            p = points.reshape(4, 2)
            sides = np.linalg.norm(p-np.roll(p, 1, axis=0), axis=1)
            if (sides.min() < 14 or sides.min() < sides.max()*.52 or
                    not cv2.isContourConvex(p) or np.any(p < 3) or
                    np.any(p > [width-4, height-4])):
                continue
            x, y = p.mean(axis=0) / [width, height]
            if .12 <= x <= .88:
                choices.append((abs(x-.5), int(code), float(x), float(y),
                                math.sqrt(cv2.contourArea(p))/width))
        if not choices:
            self.frames.clear()
            return
        _, code, x, y, side = min(choices)
        if self.frames:
            last, old, u, v, size = self.frames[-1]
            if (stamp-last > 450_000_000 or code != old or abs(u-x) > .022 or
                    abs(y-v) > .03 or abs(side-size) > .18*size):
                self.frames.clear()
        self.frames.append((stamp, code, x, y, side))

    def cue(self, now, after):
        if (len(self.frames) != 3 or self.frames[0][0] <= after or
                abs(now-self.frames[-1][0]) > 450_000_000 or
                self.frames[-1][0]-self.frames[0][0] < 40_000_000):
            return None
        # Approximate angle only. A wide +/-12 degree laser cross-check absorbs
        # FOV uncertainty, plate width and camera/laser separation.
        x, y, side = np.median([v[2:] for v in self.frames], axis=0)
        return dict(bearing=math.atan((.5-x)/.78), side_fraction=float(side),
                    stamps_ns=[v[0] for v in self.frames])


def exclude_backwards(pose, cue):
    """Even allowing wide camera error, this hypothesis looks away from the wall."""
    angle = math.remainder(pose[2] + cue["bearing"] - WALL_YAW, math.tau)
    return abs(angle) > math.radians(119)


def wall_support(pose, points, laser, cue):
    """Require several returns in the observed sector on the known outer face."""
    angle = math.remainder(pose[2] + cue["bearing"] - WALL_YAW, math.tau)
    if abs(angle) > math.radians(56):
        return False
    rays = points - laser
    angle = np.arctan2(rays[:, 1], rays[:, 0]) - cue["bearing"]
    fan = np.cos(angle) > math.cos(math.radians(12))
    if fan.sum() < 6:
        return False
    a = WALL_YAW-pose[2]
    wall = points[fan] @ [math.cos(a), math.sin(a)] + np.dot(pose[:2], WALL_NORMAL)
    support = np.abs(wall-WALL_PLANE) < .105
    if support.sum() < max(5, .35*fan.sum()):
        return False
    distance = np.median(np.linalg.norm(rays[fan][support], axis=1))
    # Reject obvious scale contradictions, e.g. a phone in front of the lens.
    return bool(.04 < distance * cue["side_fraction"] < .24)
