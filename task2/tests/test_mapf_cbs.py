"""Synthetic roadmaps, no middleware or launch files."""
import math
import unittest
from itertools import pairwise

from exercises.supplied.planner_api import SearchLimitReached
from scripts.door_cbs import solve, witness
from scripts.relay import compile_relay, project
from scripts.native_schedule import segment_clearance


class DoorCBS(unittest.TestCase):
    def test_disk_split_interior_cross_and_wait(self):
        for p in [((-1.,0.),(1.,0.),(0.,-.5),(0.,.9)),
                  ((.3,.2),(.3,.2),(0.,0.),(1.,0.)),
                  ((0.,0.),(1.,0.),(.5,0.),(2.,0.))]:
            q=witness(*p)
            for edge in (p[:2],p[2:]):
                self.assertLess(math.dist(q,project(q,edge)),.15)

    def test_disjoint_moves_require_no_conflict(self):
        stats={}
        points=[(0,0),(0,1),(1,0),(1,1)]
        paths,_=solve(points,(0,1),(2,3),.5,50,lambda a,b:True,stats=stats)
        self.assertEqual(stats['low_calls'],2)
        self.assertEqual(stats['conflicts'],0)
        self.assertEqual(len(paths['A']),2)

    def test_single_crossing_needs_wait(self):
        stats={}
        points=[(-1,0),(0,-1),(1,0),(0,1)]
        straight=lambda a,b:a[0]==b[0] or a[1]==b[1]
        paths,_=solve(points,(0,1),(2,3),.5,50,straight,stats=stats)
        self.assertGreater(stats['conflicts'],0)
        self.assertEqual(len(paths['A']),3)
        self.assertTrue(any(p[0]==p[1] for p in paths.values()))
        _,cert=compile_relay(paths,.5)
        self.assertGreaterEqual(cert["swept_m"],.5)

    def test_arrived_agent_must_stay(self):
        # Agent A ends in the middle of B's second move.
        p=[(0,1),(-2,0),(0,0),(1,0),(-1,0)]
        edges=[(0,2),(1,4),(3,4)]
        paths,_=solve(p,(0,1),(2,3),.45,100,lambda a,b:(p.index(a),p.index(b)) in edges,stats={})
        for a,b in zip(pairwise(paths['A']),pairwise(paths['B']),strict=True):
            self.assertGreaterEqual(segment_clearance(*a,*b),.45)
        self.assertEqual(paths["A"][-1],p[2])
        self.assertEqual(paths["A"][-2],p[0])

    def test_unreachable_and_bounded_head_on(self):
        p=[(0.,0.),(1.,0.)]
        self.assertIsNone(solve(p,(0,1),(1,0),.5,10,lambda a,b:False,stats={}))
        with self.assertRaises(SearchLimitReached):
            solve(p,(0,1),(1,0),.5,2,lambda a,b:True,stats={})
