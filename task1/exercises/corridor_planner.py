"""Direction-aware A* with separate straight/turn clearance.

This is a planning heuristic for a differential-drive robot. Nav2 follows a
continuous trajectory, so even a valid centreline needs active collision
monitoring, correct localisation and a visual review of the real doorway.
"""
from heapq import heappop, heappush
import math
import os
from pathlib import Path

import cv2
import numpy as np
import yaml

DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))
DIAGONALS = ((1, 1), (-1, 1), (-1, -1), (1, -1))


def half_width():
    tuning = yaml.safe_load((Path(__file__).resolve().parents[1]/"config/nav_tuning.yaml").read_text())
    return float(tuning["body_radius_m"] + tuning["body_clearance_m"])


def masks(costs, step, half):
    """From each cell centre to closed obstacle pixels, including unknowns.

    A straight horizontal/vertical move uses the aligned padded square. A
    change of axis needs room to rotate its entire circumscribed disc.
    Border padding treats positions outside the costmap as occupied.
    """
    if not (math.isfinite(step) and math.isfinite(half) and 0 < step <= 2*half and half > 0):
        raise ValueError("Check the footprint and metric grid resolution")
    radius = math.sqrt(2)*half
    if min(costs.shape)*step <= 2*half:
        return np.zeros_like(costs,dtype=bool), np.zeros_like(costs,dtype=bool)
    n = math.ceil(radius / step + .5)
    offsets = np.maximum(0, np.abs(np.arange(-n,n+1))-.5)*step
    dx,dy = np.meshgrid(offsets,offsets)
    obstacles = np.uint8(costs >= 254)
    def fits(kernel):
        blocked = cv2.dilate(obstacles, np.uint8(kernel), borderType=cv2.BORDER_CONSTANT,
                             borderValue=1)
        return (costs < 253) & (blocked == 0)
    return fits(np.maximum(dx,dy) <= half+1e-7), fits(np.hypot(dx,dy) <= radius+1e-7)


def bends(path):
    return sum((b[0]-a[0],b[1]-a[1]) != (c[0]-b[0],c[1]-b[1])
               for a,b,c in zip(path,path[1:],path[2:]))


def diagonal_mask(costs, step, half):
    """An aligned square rotated 45 degrees is a diamond in grid coordinates."""
    radius = math.sqrt(2)*half
    n = math.ceil(radius/step + .5)
    gaps = np.maximum(0, np.abs(np.arange(-n,n+1))-.5)*step
    kernel = np.uint8(gaps[:,None]+gaps[None,:] <= radius+1e-7)
    blocked = cv2.dilate(np.uint8(costs>=254), kernel, borderType=cv2.BORDER_CONSTANT,
                         borderValue=1)
    return (costs<253) & (blocked==0)


def eighth_turn_masks(costs, step, half):
    """Space swept by a padded square from an axis to either adjacent diagonal.

    The square repeats every 90 degrees. Reflect the positive 45-degree
    sweep for the negative one. Grow each sample by the maximum corner
    travel to its nearest sample so intermediate headings are covered.
    """
    intervals = 18
    delta = math.pi / (4 * intervals)
    pad = math.sqrt(2) * half * delta / 2
    h = half + pad
    n = math.ceil(math.sqrt(2)*h/step + .5)
    axis = np.arange(-n,n+1)*step
    x,y = np.meshgrid(axis,axis)
    extent = np.maximum(abs(x),abs(y))
    hit = np.zeros(x.shape, dtype=bool)
    for i in range(intervals+1):
        c,s = math.cos(i*delta), math.sin(i*delta)
        # Separating axes of the grid pixel and of the rotated square.
        body = np.maximum(abs(c*x+s*y), abs(c*y-s*x))
        hit |= ((extent <= h*(c+s)+step/2+1e-7) &
                (body <= h+step*(c+s)/2+1e-7))
    obstacles = np.uint8(costs >= 254)
    def clear(kernel):
        blocked = cv2.dilate(obstacles, np.uint8(kernel), borderType=cv2.BORDER_CONSTANT,
                             borderValue=1)
        return (costs < 253) & (blocked == 0)
    return {1: clear(hit), -1: clear(hit[::-1])}


def turn_fits(incoming, outgoing, x, y, rotate, partial):
    if incoming == (-outgoing[0], -outgoing[1]):
        return False
    if rotate[y,x]:
        return True
    # Only a 45-degree bend qualifies. Larger turns need the full disc.
    if not partial or incoming[0]*outgoing[0]+incoming[1]*outgoing[1] != 1:
        return False
    if incoming[0] and incoming[1]:
        incoming,outgoing = outgoing,incoming
    side = incoming[0]*outgoing[1]-incoming[1]*outgoing[0]
    return bool(partial[side][y,x])


def search(costs, step, start, goal, half, *, angled=False):
    straight, rotate = masks(costs,step,half)
    h,w = straight.shape
    diagonal = diagonal_mask(costs,step,half) if angled else None
    dirs = DIRECTIONS + DIAGONALS if angled else DIRECTIONS
    if not all(0 <= x < w and 0 <= y < h and (straight[y,x] or (angled and diagonal[y,x]))
               for x,y in (start,goal)):
        return []
    if start == goal:
        return [start]
    partial = eighth_turn_masks(costs,step,half) if angled else None
    # Use native scalar lookups inside the A* loop, including the two corner tests.
    blocked = costs >= 253
    # A penalty for switching direction stops A* drawing stairs in open space.
    # The lower bound ignores turns and nonnegative obstacle costs.
    def lower(x,y):
        a,b = abs(x-goal[0]),abs(y-goal[1])
        return (max(a,b)+(math.sqrt(2)-1)*min(a,b) if angled else a+b)*step
    root = (*start, -1)
    pending = [(lower(*start),0.,root)]
    best, parent = {root: 0.}, {}
    while pending:
        _,g,state = heappop(pending)
        if best[state] != g:
            continue
        x,y,old = state
        if (x,y) == goal:
            path = [goal]
            while state != root:
                state = parent[state]
                path.append(state[:2])
            return path[::-1]
        for new,(dx,dy) in enumerate(dirs):
            u,v = x+dx,y+dy
            mask = diagonal if dx and dy else straight
            if not (0 <= u < w and 0 <= v < h and mask[y,x] and mask[v,u]):
                continue
            if dx and dy and (blocked[y,u] or blocked[v,x]):
                continue
            turning = old >= 0 and old != new
            if turning and not turn_fits(dirs[old],dirs[new],x,y,rotate,partial):
                continue
            penalty = .12 + .40*(int(costs[y,x])/252)**3 if turning else 0.
            score = g + step*math.hypot(dx,dy)*(1 + 2.5*(int(costs[v,u])/252)**3) + penalty
            nxt = (u,v,new)
            if score < best.get(nxt, math.inf):
                best[nxt],parent[nxt] = score,state
                heappush(pending,(score + lower(u,v),score,nxt))
    return []


def _guide(costs, start, goal, weights):
    """Eight-connected A* with nonnegative penalties for proximity to walls."""
    blocked = costs >= 253
    height, width = blocked.shape
    if any(not (0 <= x < width and 0 <= y < height) or blocked[y,x] for x,y in (start,goal)):
        return []
    pending = [(0.,0.,start)]
    best, parent = {start:0.}, {}
    while pending:
        _, g, cell = heappop(pending)
        if g != best[cell]:
            continue
        if cell == goal:
            path = [goal]
            while path[-1] != start:
                path.append(parent[path[-1]])
            return path[::-1]
        x, y = cell
        for dx,dy in DIRECTIONS + DIAGONALS:
            u,v = x+dx,y+dy
            if (not (0 <= u < width and 0 <= v < height)
                    or blocked[v,u] or blocked[y,u] or blocked[v,x]):
                continue
            score = g + math.hypot(dx,dy)*weights[v,u]
            if score < best.get((u,v), math.inf):
                best[u,v], parent[u,v] = score,cell
                heappush(pending,(score + math.hypot(u-goal[0],v-goal[1]),score,(u,v)))
    return []


def raster_line(a, b):
    """Round a straight segment to adjacent cells for the course's Nav2 bridge."""
    x,y = a
    dx,dy = b[0]-x,b[1]-y
    n = max(abs(dx),abs(dy))
    if n == 0:
        return [a]
    return [(x+(i*dx+n//2)//n,y+(i*dy+n//2)//n) for i in range(n+1)]


def sweep_fits(a, b, step, half, walls):
    """Test the full rectangle swept by a square driving from a to b.

    walls includes a one-cell occupied border. Crop to the swept rectangle's
    bounding box (two separating axes), then project the closed grid pixels
    onto the forward and lateral axes. Tangencies count as collisions.
    """
    dx,dy = b[0]-a[0],b[1]-a[1]
    length = math.hypot(dx,dy)
    c,s = dx/length,dy/length
    span = abs(c)+abs(s)
    x0,y0 = (a[0]+b[0])*.5, (a[1]+b[1])*.5
    pad = half/step
    radius = span*pad+.5+1e-6
    left = max(0,math.ceil(min(a[0],b[0])+1-radius))
    low = max(0,math.ceil(min(a[1],b[1])+1-radius))
    y,x = np.nonzero(walls[low:int(max(a[1],b[1])+1+radius)+1,
                           left:int(max(a[0],b[0])+1+radius)+1])
    x,y = x+(left-1-x0),y+(low-1-y0)
    h = pad+.5*span+1e-6
    return not np.any((np.abs(x*c+y*s)<=h+length*.5) & (np.abs(y*c-x*s)<=h))


def centreline(costs, step, start, goal, half):
    """Prefer long, oblique door approaches over turns inside a narrow aisle.

    A* proposes a guide; a second pass chooses visible segments in guide
    order. Only interior waypoints with room for the whole rotating footprint
    may change direction. Return both bridge cells and steering vertices.
    This is a global planning heuristic, not a prediction of controller arcs.
    """
    if not (math.isfinite(step) and math.isfinite(half) and 0 < step <= 2*half):
        raise ValueError("Check the footprint and metric grid resolution")
    walls = np.pad(np.uint8(costs>=254),1,constant_values=1)
    gap = cv2.distanceTransform(1-walls,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1]*step
    # All coefficients are metric preferences, independent of the map yaw.
    weights = 1. + (np.maximum(0.,.31-gap)/.085)**2
    guide = _guide(costs,start,goal,weights)
    if len(guide)<2:
        return guide,guide
    # Half a pixel diagonal bounds the centre-to-edge error. Keep both
    # ends of each wide interval, including a short turn pocket at an exit.
    turn_radius = half*math.sqrt(2)+step/math.sqrt(2)+.008
    wide = [gap[y,x] > turn_radius for x,y in guide]
    stride = max(1,round(.055/step),math.ceil(sum(wide)/45))
    points = [start]
    count = 0
    for i in range(1,len(guide)-1):
        if wide[i]:
            if count%stride==0 or not wide[i-1] or not wide[i+1]:
                points.append(guide[i])
            count += 1
    points.append(goal)
    path, vertices = _connect(points, costs, step, half, walls, gap, weights)
    if path or len(points) < 3:
        return path, vertices
    # A guide down the middle of the aisle can miss a viable approach by
    # just a few cells. Probe beside up to 16 bends before falling back to
    # lattice A*. Keep the original endpoints, footprint and turn tests.
    candidates = []
    offset = max(1, round(.07/step))
    interval = max(2, math.ceil(len(points)/16))
    for i,(x,y) in enumerate(points[1:-1]):
        candidates.append((x,y))
        if i%interval == 0:
            for dx,dy in DIRECTIONS:
                u,v = x+offset*dx,y+offset*dy
                if (0 <= v < gap.shape[0] and 0 <= u < gap.shape[1]
                        and gap[v,u] > turn_radius and costs[v,u] < 253):
                    candidates.append((u,v))
    middle = dict.fromkeys(p for p in candidates if p not in (start,goal))
    if len(middle) == len(points)-2:
        return [], []
    return _connect([start,*middle,goal],costs,step,half,walls,gap,weights)


def _connect(points, costs, step, half, walls, gap, weights):
    start,goal = points[0],points[-1]
    # Dynamic programming over the guide. A small cost per bend, plus a
    # surcharge for lines with less than a half-diagonal rounding reserve.
    best, parent = {0:0.}, {}
    blocked = costs>=253
    for j,b in enumerate(points[1:],1):
        for i in range(j):
            a = points[i]
            dist = math.dist(a,b)*step
            score = best.get(i,math.inf)+.12
            if score+dist >= best.get(j,math.inf):
                continue
            line = raster_line(a,b)
            score += dist*sum(weights[y,x] for x,y in line)/len(line)
            if b==goal:
                # The controller settles a few cm short of the goal, then
                # rotates to read the sign. Prefer a clear final approach.
                tail = line[-1-max(1,round(.07/step)):-1]
                score += .15*sum((max(0.,.28-gap[y,x])/.04)**2 for x,y in tail)/len(tail)
            if score >= best.get(j,math.inf):
                continue
            if any(blocked[v,u] or blocked[y,u] or blocked[v,x]
                   for (x,y),(u,v) in zip(line,line[1:])):
                continue
            if not sweep_fits(a,b,step,half,walls):
                continue
            if not sweep_fits(a,b,step,half+step/math.sqrt(2),walls):
                score += .35
            if score < best.get(j,math.inf):
                best[j],parent[j] = score,i
    i = len(points)-1
    if i not in parent:
        return [],[]
    vertices = [points[i]]
    while i:
        i = parent[i]
        vertices.append(points[i])
    vertices.reverse()
    path = [start]+[p for a,b in zip(vertices,vertices[1:]) for p in raster_line(a,b)[1:]]
    return path,vertices


def plan(*, nav2_cost_map, start_point, goal_point):
    """One implementation shared by live service, preview and final recheck."""
    meta = nav2_cost_map.metadata
    costs = np.frombuffer(bytes(nav2_cost_map.data),dtype=np.uint8).reshape(meta.size_y,meta.size_x)
    angled = os.getenv("LAB7_ANGLED_CORRIDOR")=="1"
    start,goal = tuple(start_point),tuple(goal_point)
    half = half_width()
    if angled:
        path,vertices = centreline(costs,meta.resolution,start,goal,half)
        if path:
            return path,dict(style="centreline",vertices=vertices,turns=max(0,len(vertices)-2))
    # If the guide has no suitable bend, try the existing direction-state A*
    # with the same full footprint, never reduced clearance or relaxed costs.
    path = search(costs,meta.resolution,start,goal,half,angled=angled)
    return path,dict(style="corridor",turns=bends(path))


def a_star_impl(*, nav2_cost_map, start_point, goal_point):
    path,details = plan(nav2_cost_map=nav2_cost_map,start_point=start_point,goal_point=goal_point)
    print(f"Lab 7 {details['style']} A*: {max(0,len(path)-1)} steps, {details['turns']} turns", flush=True)
    return path
