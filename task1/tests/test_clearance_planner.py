import unittest
from types import SimpleNamespace
from pathlib import Path
from runpy import run_path

select_route = run_path(str(Path(__file__).resolve().parents[1] /
                           "exercises/clearance_planner.py"))["select_route"]


def solve(rows, start, goal):
    meta = SimpleNamespace(size_x=len(rows[0]), size_y=len(rows))
    grid = SimpleNamespace(metadata=meta, data=sum(rows, []))
    result = select_route(nav2_cost_map=grid, start_point=start, goal_point=goal)
    assert grid.data == sum(rows, [])
    return result


class ClearancePlannerTests(unittest.TestCase):
    def test_take_two_extra_steps_to_avoid_peak(self):
        base = [0]*11
        path, p, q = solve([base, [0]*5+[225]+[0]*5, base], (0, 1), (10, 1))
        self.assertEqual((len(path),p,q), (13,225,0))
        self.assertNotIn((5,1), path)
        self.assertTrue(all(abs(a-c)+abs(b-d)==1 for (a,b),(c,d) in zip(path,path[1:])))

    def test_respect_grid_detour_budget(self):
        path, p, q = solve([[0]*10, [0]*4+[240]+[0]*5], (0, 1), (9, 1))
        self.assertEqual((len(path),p,q), (10,240,240))

    def test_choose_second_band(self):
        path, p, q = solve([[0]*5+[151]+[0]*5,[0]*5+[219]+[0]*5], (0, 1), (10, 1))
        self.assertEqual((len(path),p,q), (13,219,151))

    def test_unreachable_and_unknown_remain_blocked(self):
        for block in (253,254,255):
            self.assertEqual(solve([[0,block,0]],(0,0),(2,0)), ([],None,None))

    def test_endpoint_constraint_and_trivial_route(self):
        self.assertEqual(solve([[244]],(0,0),(0,0)), ([(0,0)],244,244))
        _,p,q=solve([[0]*11,[220]+[0]*4+[227]+[0]*5],(0,1),(10,1))
        self.assertEqual((p,q),(227,227))
