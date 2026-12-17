"""Two-agent, swept-segment CBS for the same measured roadmap as Joint A*.

A step is a straight motion or a hold, not a time in seconds. Both robots
are free to move at different rates inside the step. Conflicts therefore
use entire segment pairs. Release dependencies are certified separately.
"""
from functools import lru_cache
from heapq import heappop, heappush
from itertools import combinations, count
import math

from exercises.supplied.planner_api import SearchLimitReached
from scripts.native_schedule import segment_clearance
from scripts.relay import project
from scripts.relay_plan import MIN_MOVE


def witness(a,b,c,d):
    """Midpoint of closest points, including interior crossings."""
    def cross(u,v):
        return u[0]*v[1]-u[1]*v[0]
    u,v,w=(b[0]-a[0],b[1]-a[1]),(d[0]-c[0],d[1]-c[1]),(c[0]-a[0],c[1]-a[1])
    den=cross(u,v)
    if den:
        t,s=cross(w,v)/den,cross(w,u)/den
        if 0<=t<=1 and 0<=s<=1:
            return a[0]+t*u[0],a[1]+t*u[1]
    pairs=[(p,project(p,side)) for p,side in
           [(a,(c,d)),(b,(c,d)),(c,(a,b)),(d,(a,b))]]
    x,y=min(pairs,key=lambda pq:math.dist(*pq))
    return (x[0]+y[0])/2,(x[1]+y[1])/2


CELL = .15  # Reference group's planning.cell_m, SIM comparison only.


def solve(points,start,target,gap,budget,straight,*,stats):
    """Conflict tree over two time-expanded A* searches. Never call joint A*.

    Both branches exclude the same open disk for ONE robot at the
    conflicting step. Any pair entering it violates separation, so this
    split does not discard a feasible pair. Use specific edge constraints
    when floating-point rounding makes the witness marginal.
    """
    n=len(points)
    if (not math.isfinite(gap) or gap<=0 or
            any(math.dist(points[a],points[b])<gap for a,b in (start,target))):
        return None
    adj=[[(u,.24)] for u in range(n)]
    for u,v in combinations(range(n),2):
        distance=math.dist(points[u],points[v])
        if distance>=MIN_MOVE and straight(points[u],points[v]):
            cost=distance+.32
            adj[u].append((v,cost))
            adj[v].append((u,cost))
    def reverse_cost(goal):
        h=[math.inf]*n
        h[goal]=0.
        q=[(0.,goal)]
        while q:
            g,u=heappop(q)
            if g>h[u]:
                continue
            for v,c in adj[u]:
                if g+c<h[v]:
                    h[v]=g+c
                    heappush(q,(g+c,v))
        return h
    lower=[reverse_cost(t) for t in target]
    stats.setdefault("low_calls",0)
    stats.setdefault("low_expanded",0)
    stats.setdefault("conflicts",0)
    stats.setdefault("expanded",0)
    @lru_cache(maxsize=50000)
    def inside(u,v,centre):
        return math.dist(centre,project(centre,(points[u],points[v])))<gap/2

    @lru_cache(maxsize=4096)
    def timed(i,rules,peer=()):
        stats["low_calls"]+=1
        origin,goal,h=start[i],target[i],lower[i]
        if not math.isfinite(h[origin]):
            return None
        by_step={}
        for step,centre,edge in rules:
            by_step.setdefault(step,[]).append((centre,edge))
        def blocked(u,v,t):
            return any(((u,v)==edge if centre is None else inside(u,v,centre))
                       for centre,edge in by_step.get(t,()))
        last=max(max(by_step,default=0),len(peer)-1)
        # A current peer action is a soft preference, never a second hard
        # prohibition. The other branch may still redirect that peer.
        def penalty(u,v,step):
            if not peer:
                return 0.
            j=min(step,len(peer)-1)
            k=min(step-1,len(peer)-1)
            return 2.0 if conflict(u,v,peer[k],peer[j]) is not None else 0.
        # Once parked, keep occupying the goal through all future rules.
        release=max((t for t in by_step if blocked(goal,goal,t)),default=0)
        frontier=[(h[origin],0.,0,origin)]
        best={(0,origin):0.}
        parent={}
        while frontier:
            _,g,t,u=heappop(frontier)
            if g>best[t,u]:
                continue
            if u==goal and t>=release:
                route=[u]
                while t:
                    u=parent[t,u]
                    route.append(u)
                    t-=1
                return g,tuple(reversed(route))
            stats["low_expanded"]+=1
            # After the last constraint a positive-cost simple suffix
            # has at most n-1 edges. A parked car never backs out again.
            if t>=last+n-1 or u==goal:
                continue
            for v,cost in adj[u]:
                if v==origin and u!=origin:
                    continue
                nxt=t+1,v
                if g+cost>=best.get(nxt,math.inf) or blocked(u,v,t+1):
                    continue
                cost+=penalty(u,v,t+1)
                if g+cost>=best.get(nxt,math.inf):
                    continue
                best[nxt]=g+cost
                parent[nxt]=u
                heappush(frontier,(g+cost+h[v],g+cost,t+1,v))
        return None

    @lru_cache(maxsize=50000)
    def conflict(a,b,c,d):
        p=[points[k] for k in (a,b,c,d)]
        if segment_clearance(*p)>=gap:
            return None
        centre=witness(*p)
        return centre if inside(a,b,centre) and inside(c,d,centre) else False

    queue=[]
    serial=count()
    def enqueue(routes,rules):
        (ga,a),(gb,b)=routes
        clashes=[]
        for t in range(1,max(len(a),len(b))):
            edges=tuple((r[min(t-1,len(r)-1)],r[min(t,len(r)-1)]) for r in (a,b))
            centre=conflict(*edges[0],*edges[1])
            if centre is not None:
                clashes.append((t,centre,edges))
        # Prefer few unresolved conflicts. This is a bounded, non-optimal
        # CBS variant, not a proof of shortest time on the physical base.
        heappush(queue,(len(clashes),ga+gb,next(serial),routes,rules,clashes))
    empty=(frozenset(),frozenset())
    root=tuple(timed(i,empty[i]) for i in range(2))
    if None in root:
        return None
    enqueue(root,empty)
    seen={empty}
    expanded=0
    while queue:
        if expanded>=min(budget,10000) or stats["low_expanded"]>250000:
            raise SearchLimitReached("Door CBS expansion budget reached")
        _,_,_,routes,rules,clashes=heappop(queue)
        expanded+=1
        stats["expanded"]+=1
        if not clashes:
            size=max(len(route) for _,route in routes)
            return {k:[points[j] for j in route+(route[-1],)*(size-len(route))]
                    for k,(_,route) in zip(("A","B"),routes)},expanded
        stats["conflicts"]+=1
        t,centre,edges=clashes[0]
        for i in range(2):
            addition=(t,None,edges[i]) if centre is False else (t,centre,None)
            child=list(rules)
            child[i]=child[i]|{addition}
            child=tuple(child)
            if child in seen:
                continue
            seen.add(child)
            new=timed(i,child[i],routes[1-i][1])
            if new:
                pair=list(routes)
                pair[i]=new
                enqueue(tuple(pair),child)
    return None
