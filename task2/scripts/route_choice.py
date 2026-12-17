"""Select once between pre-checked two-car courses with identical exit legs.

Travel time is a preference, never right of way. The supervisor still uses
the full swept-segment dependencies of exactly one reviewed course.
"""
from functools import lru_cache
import math

from exercises.supplied.planner_api import SearchLimitReached
from scripts.passing import KEYS, PEER
from scripts.relay import compile_relay
from scripts.relay_plan import parallel_moves


def remaining(schedule, lag=0.):
    """Estimate seconds from first exit. Positive lag means B still in its bay.

    Rounded coefficients from 182 completed Gazebo legs (6.43 s per
    stop, 20.08 s/m and 2.12 s/rad). This ranks alternatives only.
    """
    times = {"A":[0.,max(0.,-lag)], "B":[0.,max(0.,lag)]}
    def angle(a,b):
        return math.atan2(b[1]-a[1],b[0]-a[0])
    yaws = {k:angle(*schedule.segment(k,0)) for k in KEYS}
    for i in range(1,len(schedule.phases)):
        for k in KEYS:
            a,b = schedule.segment(k,i)
            dt = 0.
            if a!=b:
                heading=angle(a,b)
                dt=6.4+20.*math.dist(a,b)+2.1*abs(math.remainder(heading-yaws[k],math.tau))
                yaws[k]=heading
            peer=times[PEER[k]][min(i,schedule.needs[k][i])]
            times[k].append(max(times[k][-1],peer)+dt)
        for k in KEYS:
            if schedule.needs[k][i]==i+1:
                times[k][-1]=max(times[k][-1],times[PEER[k]][-1])
    return max(v[-1] for v in times.values())


def compare(routes, lag):
    if not math.isfinite(lag) or not routes:
        raise ValueError("缺少两车进度或已复核路线")
    timings = [remaining(r,lag) for r in routes]
    winner = min(range(len(timings)), key=timings.__getitem__)
    if timings[0] - timings[winner] < 2.:
        winner = 0
    return winner,timings


def shared_exits(routes):
    if not 1<=len(routes)<=3:
        raise ValueError("最多三套已核对的路线")
    for r in routes:
        if (r.minimum!=routes[0].minimum or r.phases[0]!=(1,1) or
                any(r.needs[k][0]!=0 or r.segment(k,0)!=routes[0].segment(k,0) or
                    r.stops[k][-2:]!=routes[0].stops[k][-2:] for k in KEYS)):
            raise ValueError("候选路线需要相同的起点、独立出门首段和进门终段")


def options(points, gap, budget, straight, starts, targets):
    """A* with different workloads plus reverse traversals of the same exchange."""
    seen=set()
    chord = lru_cache(maxsize=None)(straight)
    for factor, penalty in ((1.,.32),(1.5,.32),(1/1.5,.32),(2.,.16),(.5,.16),(1.,.75),(1.,.08)):
        try:
            result=parallel_moves(points,(0,1),(1,0),gap,budget,chord,
                                  weights=(1.,factor),stop=penalty)
        except SearchLimitReached:
            if not seen:
                raise
            break
        if not result:
            break
        mid,expanded=result
        for part in (mid,{k:list(reversed(mid[PEER[k]])) for k in KEYS}):
            key=tuple(tuple(part[k]) for k in KEYS)
            if key in seen:
                continue
            seen.add(key)
            paths={k:[starts[k],*part[k],targets[k]] for k in KEYS}
            try:
                schedule,cert=compile_relay(paths,gap)
                shared_exits([schedule])
            except ValueError:
                continue
            yield paths,schedule,cert,expanded


def select(points, gap, budget, straight, starts, targets, validate):
    """Keep the original route and up to two useful diversions, not seven near-copies."""
    valid=[]
    for path,route,cert,expanded in options(points,gap,budget,straight,starts,targets):
        try:
            if valid:
                shared_exits([valid[0][1],route])
                if cert["swept_m"] < min(gap+.01,valid[0][2]["swept_m"]):
                    continue
            if validate(path)!=cert:
                raise ValueError("两次路线核对不一致")
        except ValueError:
            if not valid:
                raise
            continue
        valid.append((path,route,cert,expanded))
    if not valid:
        raise ValueError("没有通过全程核对的共同出门路线，停稳后检查门口与起始朝向")
    schedules=[r[1] for r in valid]
    keep=[0]
    for lag in (14.,-14.,0.,7.,-7.):
        i,secs=compare(schedules,lag)
        if len(keep)<3 and i not in keep and secs[i]<min(secs[j] for j in keep)-2.:
            keep.append(i)
    primary,_,_,expanded=valid[0]
    branches=[dict(paths=valid[i][0],relay=valid[i][2]) for i in keep[1:]]
    return primary,expanded,branches,len(valid)


def verified(primary, branches, gap, validate):
    """Rebuild all certificates from the surveyed grid, including inbound headings."""
    if type(branches)!=list or len(branches)>2:
        raise ValueError("绕行备选数量异常")
    schedules=[compile_relay(primary,gap)[0]]
    for entry in branches:
        if (not isinstance(entry,dict) or set(entry)!={"paths","relay"} or
                not isinstance(entry["paths"],dict) or set(entry["paths"])!=set(KEYS)):
            raise ValueError("绕行文件结构错误")
        paths={k:[tuple(p) for p in entry["paths"][k]] for k in KEYS}
        route,cert=compile_relay(paths,gap)
        if cert!=entry["relay"] or cert!=validate(paths):
            raise ValueError("绕行备选与路线或地图不符，请重新规划")
        schedules.append(route)
    shared_exits(schedules)
    return schedules


def exit_lag(route, done, measured):
    """A stopped car has exited. Observe the peer's remaining first-leg distance.

    No access to any injected delay, simulator state or future action result.
    """
    if (set(done)!=set(KEYS) or max(done.values())!=1 or min(done.values())<0 or
            not measured or set(measured)!=set(KEYS)):
        raise RuntimeError("仅能在首辆车出门到点确认后选择一次路线")
    left={}
    for k in KEYS:
        a,b=route.segment(k,0)
        d=math.dist(measured[k],b)
        if not math.isfinite(d) or d>math.dist(a,b)+.05:
            raise RuntimeError("两车首段进度异常")
        left[k]=0. if done[k] or d<.025 else min(22.,20.*d+min(4.,d*14.))
    return left["B"]-left["A"]
