"""Regression checks for the physical planner-to-executor handoff."""

import tempfile
import unittest
from pathlib import Path

from exercises.supplied.grid import Grid, planar_origin
from scripts.native_schedule import (
    first_close_step,
    plan_for_execution,
    read_native_schedule,
    segment_clearance,
    straight_phases,
    write_native_schedule,
)


class NativeScheduleTests(unittest.TestCase):

    def test_swept_clearance_accounts_for_different_arrival_times(self):
        self.assertEqual(segment_clearance((0, 0), (1, 0), (1, 0), (2, 0)), 0)
        self.assertEqual(segment_clearance((0, 0), (1, 1), (0, 1), (1, 0)), 0)
        self.assertAlmostEqual(segment_clearance((0, 0), (1, 0), (0, 0.5), (1, 0.5)), 0.5)
        self.assertAlmostEqual(segment_clearance((0, 0), (0, 0), (0.5, 0), (1, 0)), 0.5)

    def test_straight_merge_checks_the_full_span_and_keeps_wait_boundaries(self):
        paths = {
            "A": [(-1.0, 0), (-0.5, 0), (0, 0), (0, 0)],
            "B": [(0, 0), (0.5, 0), (1.0, 0), (1.5, 0)],
        }
        self.assertEqual(list(straight_phases(paths, 0.45)), [(1, 1), (2, 2), (3, 3)])
        paths["B"] = [(0, 1), (0.5, 1), (1.0, 1), (1.5, 1)]
        self.assertEqual(list(straight_phases(paths, 0.45)), [(1, 2), (3, 3)])

    def test_exports_real_robot_names_and_exact_map_endpoints(self):
        grid = Grid(6, 6, (0,) * 36, resolution=0.25, origin=planar_origin(-1.7, 2.3), frame_id="map")
        starts = {"tb_field_a": (1, 1), "tb_field_b": (4, 4)}
        goals = {"tb_field_a": (4, 1), "tb_field_b": (1, 4)}
        start_xy = {name: grid.cell_to_map(cell) for name, cell in starts.items()}
        goal_xy = {name: grid.cell_to_map(cell) for name, cell in goals.items()}
        name = "tb_field_a"
        start_xy[name] = (start_xy[name][0] + 0.03, start_xy[name][1])
        goal_xy[name] = (goal_xy[name][0] - 0.03, goal_xy[name][1])

        plan = plan_for_execution(
            nav2_cost_map=grid.as_costmap(),
            starts=starts, goals=goals, start_xy=start_xy, goal_xy=goal_xy,
            radius=0.15, max_expansions=1000,
        )
        self.assertEqual(plan["origin_m"], [-1.7, 2.3])
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "route.json"
            write_native_schedule(output, plan)
            paths, cell_size = read_native_schedule(output, starts, 0.15)
            self.assertEqual(cell_size, 0.25)
            self.assertEqual(paths[name][0], start_xy[name])
            self.assertEqual(paths[name][-1], goal_xy[name])
            with self.assertRaisesRegex(ValueError, "robot names"):
                read_native_schedule(output, ("tb_other", "tb_field_b"), 0.15)
            with self.assertRaisesRegex(ValueError, "footprint"):
                read_native_schedule(output, starts, 0.2)

    def test_cbs_removes_a_physical_swap_conflict(self):
        grid = Grid(6, 6, (0,) * 36, resolution=0.25, frame_id="map")
        starts = {"tb_field_a": (1, 2), "tb_field_b": (4, 2)}
        goals = {"tb_field_a": (4, 2), "tb_field_b": (1, 2)}
        plan = plan_for_execution(
            nav2_cost_map=grid.as_costmap(), starts=starts, goals=goals,
            start_xy={name: grid.cell_to_map(cell) for name, cell in starts.items()},
            goal_xy={name: grid.cell_to_map(cell) for name, cell in goals.items()},
            radius=0.105, max_expansions=1000,
        )
        self.assertIsNotNone(plan)
        self.assertIsNone(first_close_step(plan["paths_m"], plan["minimum_planned_separation_m"]))
        for name in starts:
            self.assertEqual(plan["cells"][name][0], starts[name])
            self.assertEqual(plan["cells"][name][-1], goals[name])


if __name__ == "__main__":
    unittest.main()
