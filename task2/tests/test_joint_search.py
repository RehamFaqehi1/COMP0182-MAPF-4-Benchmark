"""Offline tests only. No ROS interfaces or physical robot."""
import math
import unittest

from exercises.supplied.grid import Grid
from exercises.supplied.paths import validate_path
from exercises.supplied.planner_api import SearchLimitReached
from scripts.joint_search import solve, diagnose
from scripts.native_schedule import first_close_step


class JointScreenTests(unittest.TestCase):
    def setUp(self):
        self.open = Grid(11, 9, (0,)*99, .10, allow_diagonals=True)
        self.line = Grid(11, 1, (0,)*11, .10, allow_diagonals=True)
        self.points = {"A": (.123, .43), "B": (.945, .46)}
        self.starts = {n: self.open.map_to_cell(xy) for n, xy in self.points.items()}
        self.goals = {"A": self.starts["B"], "B": self.starts["A"]}
        self.anchors = {n: dict(zip(self.starts.values(), self.points.values())) for n in self.starts}

    def test_sweeps_checked_including_exact_non_central_starts(self):
        stats = {}
        sol = solve(self.open, self.starts, self.goals, self.anchors, .46, 50000, stats)
        self.assertTrue(sol)
        metric = {}
        for name, cells in sol.items():
            validate_path(self.open, self.starts[name], self.goals[name], cells, allow_wait=True)
            metric[name] = [self.anchors[name].get(c, self.open.cell_to_map(c)) for c in cells]
            self.assertEqual(metric[name][0], self.points[name])
            self.assertEqual(len(cells), stats["rounds"] + 1)
        self.assertIsNone(first_close_step(metric, .46))
        self.assertIn("逐步换位候选", diagnose(self.open, self.points, .20))

    def test_reserve_is_kept_after_merging_when_one_robot_runs_late(self):
        from scripts.native_schedule import physical_phases, straight_phases
        paths={"A":[(0.,0.),(.1,0.),(.2,0.)],"B":[(.2,.47),(.3,.47),(.4,.47)]}
        self.assertEqual(len(list(straight_phases(paths,.46))),1)
        phases,gap=physical_phases(paths,.46)
        self.assertEqual(phases,((1,1),(2,2)))
        self.assertGreaterEqual(gap,.48)
        with self.assertRaises(ValueError):
            physical_phases(paths,.49)

    def test_extra_room_never_costs_a_round_or_invalidates_the_first_solution(self):
        from scripts.joint_search import select_schedule
        grid=Grid(8,7,(0,)*56,.05,allow_diagonals=True)
        starts={"A":(1,3),"B":(6,3)}
        goals={"A":starts["B"],"B":starts["A"]}
        anchors={k:{i:grid.cell_to_map(i) for i in starts.values()} for k in starts}
        first,final={},{}
        original=solve(grid,starts,goals,anchors,.13,50000,first)
        fallback=select_schedule(grid,starts,goals,anchors,.13,first["expanded"]+1)
        self.assertEqual(fallback,original)
        select_schedule(grid,starts,goals,anchors,.13,50000,final)
        self.assertTrue(final["extra_room"])
        self.assertGreaterEqual(final["gap_m"],.15)
        self.assertEqual(final["rounds"],first["rounds"])
        self.assertLessEqual(final["moves"],first["moves"]+1)

    def test_inspection_must_distinguish_a_candidate_from_timeout_or_no_path(self):
        from scripts.joint_search import screen_swap
        self.assertTrue(screen_swap(self.open, self.points, .20)[0])
        self.assertFalse(screen_swap(self.open, self.points, .20, 1)[0])
        self.assertFalse(screen_swap(self.line, {"A": (.15,.05), "B": (.95,.05)}, .12)[0])

    def test_connected_one_cell_corridor_does_not_allow_a_swap(self):
        self.assertIn("无逐步换位路径", diagnose(self.line, {"A": (.15,.05), "B": (.95,.05)}, .12))

    def test_exhaustion_is_not_infeasibility(self):
        with self.assertRaises(SearchLimitReached):
            solve(self.open, self.starts, self.goals, self.anchors, .46, 1)
        self.assertIn("未判定", diagnose(self.open, self.points, .2, 1))

    def test_invalid_start_and_limit(self):
        with self.assertRaises(ValueError):
            solve(self.line, self.starts, self.goals, self.anchors, .46, 500)
        for gap, limit in ((math.nan, 10), (.46, 0)):
            with self.assertRaises(ValueError):
                solve(self.open, self.starts, self.goals, self.anchors, gap, limit)

    def test_rounds_are_optimised_before_length(self):
        grid = Grid(5, 4, (0,)*20, .1)
        stats = {}
        sol = solve(grid, {"A": (0,0), "B": (4,3)}, {"A": (4,0), "B": (2,3)},
                    {"A": {}, "B": {}}, .23, 500, stats)
        self.assertEqual((stats["rounds"], stats["moves"]), (4, 6))
        self.assertEqual(len(set(sol["B"])), 3)
