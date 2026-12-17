"""Two-robot A* over pairs of cells, with asynchronous segment clearance.

Both robots can move or wait. Minimise the number of simultaneous grid
rounds, then the number of moved cells. A round is *not* a wall-clock second.
The diagnostic is offline only. Physical planning separately calls solve()
on the live prepared survey and rechecks the whole metric schedule.
"""
from collections import deque
from functools import lru_cache
from heapq import heappop, heappush
import math

from exercises.supplied.planner_api import SearchLimitReached


def solve(grid, starts, goals, anchors, minimum_m, max_expansions, stats=None):
    from scripts.native_schedule import segment_clearance
    from scripts.passing import clear_line

    names=sorted(starts)
    if len(names)!=2 or set(goals)!=set(names) or not math.isfinite(minimum_m) or minimum_m<=0:
        raise ValueError("Joint search requires two distinct robots and positive clearance")
    if type(max_expansions)!=int or max_expansions<1:
        raise ValueError("Invalid joint-search budget")
    root=tuple(starts[n] for n in names)
    target=tuple(goals[n] for n in names)
    if not all(grid.passable(c) for c in root+target):
        raise ValueError("Joint search: a start or goal is blocked on the prepared map")

    @lru_cache(maxsize=40000)
    def xy(i,c):
        return tuple(anchors[names[i]].get(c,grid.cell_to_map(c)))

    @lru_cache(maxsize=40000)
    def edges(i,c):
        # The first and last positions are exact measurements, not cell centres.
        return tuple(v for v in grid.neighbours(c)
                     if clear_line(grid,xy(i,c),xy(i,v)))

    def potential(i):
        # A move is reversible. Each distance is a per-robot lower bound.
        q=deque([target[i]])
        d={q[0]:0}
        while q:
            u=q.popleft()
            for v in edges(i,u):
                if v not in d:
                    d[v]=d[u]+1
                    q.append(v)
        return d

    def apart(a,b):
        return math.dist(xy(0,a),xy(1,b))>=minimum_m-1e-10

    if not apart(*root) or not apart(*target):
        return None
    da,db=potential(0),potential(1)
    if root[0] not in da or root[1] not in db:
        return None

    @lru_cache(maxsize=16384)
    def regular(dx,dy,ax,ay,bx,by):
        # Translation invariance for the common case of four cell centres.
        r=grid.resolution
        return segment_clearance((0.,0.),(ax*r,ay*r),(dx*r,dy*r),
                                 ((dx+bx)*r,(dy+by)*r))>=minimum_m-1e-10

    ac,bc=(anchors[n] for n in names)

    def clear(a,b,c,d):
        if a not in ac and c not in ac and b not in bc and d not in bc:
            return regular(b[0]-a[0],b[1]-a[1],c[0]-a[0],c[1]-a[1],d[0]-b[0],d[1]-b[1])
        return segment_clearance(xy(0,a),xy(0,c),xy(1,b),xy(1,d))>=minimum_m-1e-10

    def entry(pair,cost):
        la,lb=da[pair[0]],db[pair[1]]
        return (cost[0]+max(la,lb),cost[1]+la+lb,cost[2],la+lb,cost,pair)

    # For otherwise tied routes prefer fewer direction/hold changes so
    # the executor can group safe straight phases. This last preference
    # is heuristic because the incoming direction is not part of the state.
    best={root:(0,0,0)}
    prev={}
    queue=[entry(root,best[root])]
    expanded=0
    while queue:
        _,_,_,_,g,pair=heappop(queue)
        if best[pair]!=g:
            continue
        if pair==target:
            states=[pair]
            while states[-1]!=root:
                states.append(prev[states[-1]])
            if stats is not None:
                stats.update(expanded=expanded,rounds=g[0],moves=g[1])
            return {n:[s[i] for s in reversed(states)] for i,n in enumerate(names)}
        if expanded>=max_expansions:
            raise SearchLimitReached("Joint search reached its state limit. No route certified.")
        expanded+=1
        a,b=pair
        if pair!=root:
            p,q=prev[pair]
            straight=((2*a[0]-p[0],2*a[1]-p[1]), (2*b[0]-q[0],2*b[1]-q[1]))
        for c in (*edges(0,a),a):
            for d in (*edges(1,b),b):
                nxt=(c,d)
                if nxt==pair or c not in da or d not in db:
                    continue
                cost=(g[0]+1,g[1]+int(c!=a)+int(d!=b),g[2]+int(pair!=root and nxt!=straight))
                if nxt in best and best[nxt]<=cost:
                    continue
                if not clear(a,b,c,d):
                    continue
                best[nxt]=cost
                prev[nxt]=pair
                heappush(queue,entry(nxt,cost))
    if stats is not None:
        stats.update(expanded=expanded)
    return None


def select_schedule(grid, starts, goals, anchors, minimum_m, max_expansions, stats=None):
    """Try to buy 2 cm of separation for at most one extra move and no extra rounds.

    Use only the remaining search budget. Compare the swept segments after
    straight runs are merged, as a delayed robot can be anywhere on its run.
    """
    from scripts.native_schedule import physical_phases

    def measure(paths):
        xy={k:[anchors[k].get(c,grid.cell_to_map(c)) for c in route] for k,route in paths.items()}
        groups,closest=physical_phases(xy,minimum_m)
        return len(groups),closest

    cost={}
    first=solve(grid,starts,goals,anchors,minimum_m,max_expansions,cost)
    if first is None:
        return None
    phases,gap=measure(first)
    if stats is not None:
        stats.update(cost,phases=phases,gap_m=gap,extra_room=False)
    left=max_expansions-cost["expanded"]
    if left<=0 or gap>=minimum_m+.02:
        return first
    candidate={}
    try:
        second=solve(grid,starts,goals,anchors,minimum_m+.02,left,candidate)
    except SearchLimitReached:
        return first
    if not second or candidate["rounds"]!=cost["rounds"] or candidate["moves"]>cost["moves"]+1:
        return first
    groups,wide=measure(second)
    if groups>phases+1 or wide<minimum_m+.02-1e-10:
        return first
    if stats is not None:
        stats.update(candidate,phases=groups,gap_m=wide,extra_room=True,
                     expanded=candidate["expanded"]+cost["expanded"])
    return second


def diagnose(grid, points, radius, budget=50000):
    return screen_swap(grid, points, radius, budget)[1]


def screen_swap(grid, points, radius, budget=50000):
    """Return an explicit verdict. A timeout is never a successful screen."""
    from scripts.native_schedule import arrival_tolerance_m, first_close_step
    from scripts.passing import PEER

    if grid.free_count > 8000:
        return False, "Joint A* 未判定。可走格数过多，跳过离线诊断。"
    starts = {k: grid.map_to_cell(pt) for k, pt in points.items()}
    goals = {k: starts[PEER[k]] for k in starts}
    if len(set(starts.values())) != 2:
        return False, "Joint A* 起点重合。请重新核对实际位置。"
    anchors = {k: {starts[k]: points[k], goals[k]: points[PEER[k]]} for k in starts}
    minimum = 2 * (radius + arrival_tolerance_m(grid.resolution))
    stats = {}
    try:
        paths = select_schedule(grid, starts, goals, anchors, minimum, budget, stats)
    except SearchLimitReached:
        return False, f"Joint A* 未判定。已到 {budget} 个状态的上限，不能据此断言无解。"
    if paths is None:
        return False, (f"Joint A* 当前栅格、起点及 {minimum:.3f} m 间距下无逐步换位路径。"
                "请同老师复核地图与起点。")
    xy = {k: [anchors[k].get(c, grid.cell_to_map(c)) for c in path] for k, path in paths.items()}
    if first_close_step(xy, minimum) is not None:
        raise ValueError("Independent segment check failed")
    return True, (f"Joint A* 逐步换位候选 {stats['rounds']} 步，合并后 {stats['phases']} 段，"
            f"预计最小间距 {stats['gap_m']:.3f} m，要求 {minimum:.3f} m。"
            "仅供离线诊断。可另用实时 joint 规划并复核，当前无可执行会车计划。")
