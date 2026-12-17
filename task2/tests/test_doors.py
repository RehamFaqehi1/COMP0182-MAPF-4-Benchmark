"""Narrow bays, retained obstacles, wrong exit headings and schedule round trips."""

import copy
import csv
from dataclasses import replace
from heapq import heappop, heappush
from importlib.util import find_spec
from itertools import combinations, pairwise, product
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Bag
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import yaml

from exercises.supplied.grid import Grid, planar_origin
from scripts import door_lanes as doors
from scripts.native_schedule import segment_clearance
from scripts.passing_plan import map_data, read_cbs, survey_mask
from scripts.schedule_io import footprint_radius


def example(folder):
    # 37.5 cm bays, too narrow to pivot with a 30 cm padded square.
    cells = np.zeros((108, 106), dtype=np.uint8)
    cells[22:-22, 1:-1] = 254
    cells[1:22, 17:32] = 254
    cells[-22:-1, 74:89] = 254
    cells[8:10, 14:17] = 205
    cv2.imwrite(str(folder / "test.pgm"), cells[::-1])
    file = folder / "test.yaml"
    file.write_text(
        yaml.safe_dump(
            dict(
                image="test.pgm",
                mode="trinary",
                resolution=0.025,
                origin=[0.0, 0.0, 0.0],
                negate=0,
                free_thresh=0.18,
                occupied_thresh=0.65,
            )
        )
    )
    return file


def pose(pt, yaw=0.0):
    q = Bag(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))
    return Bag(header=Bag(frame_id="map"), pose=Bag(position=Bag(x=pt[0], y=pt[1]), orientation=q))


@unittest.skipUnless(find_spec("rclpy") and find_spec("nav2_msgs"), "requires the ROS Humble overlay")
class BayController(unittest.TestCase):
    def test_fine_nav_is_required_before_departure(self):
        from rclpy.parameter import Parameter
        from scripts.execute_schedule import ScheduleExecution

        def double(v):
            return Bag(double_value=v, type=Parameter.Type.DOUBLE.value)

        for plugins, xy, yaw, pivot, valid in (
            (["goal_checker"], 0, 0, math.pi, False),
            (["goal_checker", "bay_stop"], 0.04, 0.1, math.pi, False),
            (["goal_checker", "bay_stop"], 0.02, float("nan"), math.pi, False),
            (["goal_checker", "bay_stop"], 0.02, 0.1, 0.15, False),
            (["goal_checker", "bay_stop"], 0.02, 0.1, math.pi, True),
        ):
            node = Bag(
                trial=Bag(info=dict(strategy="doors", details={})),
                nav_goal_tolerance=0.03,
                arrival_tolerance=0.025,
                robot_names=dict(A="tb_test"),
                using_sim_time=True,
                original_tolerances={},
                create_client=Mock(return_value=object()),
                door_walls=object(),
                parameter_reply=Mock(
                    return_value=Bag(
                        values=[
                            double(0.1),
                            double(0.07),
                            Bag(string_array_value=plugins),
                            double(xy),
                            double(yaw),
                            double(pivot),
                        ]
                    )
                ),
                set_tolerance=Mock(),
            )
            if valid:
                ScheduleExecution.prepare_controllers(node)
                self.assertAlmostEqual(node.set_tolerance.call_args.args[1], 0.010)
                self.assertEqual(node.trial.info["details"]["pivot_goal_m"], 0.010)
                self.assertEqual(node.arrival_tolerance, 0.025)
                self.assertEqual(node.trial.info["details"]["bay_stop"]["tb_test"]["xy_m"], 0.02)
            else:
                with self.assertRaisesRegex(RuntimeError, "nav doors"):
                    ScheduleExecution.prepare_controllers(node)
                node.set_tolerance.assert_not_called()

    def test_door_monitor_keeps_yaw_on_the_stopping_sample(self):
        from scripts.relay_control import RelayControl
        from scripts.swap_record import Trial
        stops = dict(A=[(0., 0.), (1., 0.)], B=[(0., 2.), (1., 2.)])
        route = Bag(stops=stops, phases=[(1,1)])
        with TemporaryDirectory() as tmp:
            trial = Trial(Path(tmp)/"run", mode="REAL", strategy="doors", robots={},
                          paths=stops, minimum_m=.5, details={})
            trial.start_ns = 0
            node = Bag(trial=trial, field_limits=True, radius=.212, arrival_tolerance=.025,
                       door_walls=Bag(margin=lambda *_: .0017), clock_ns=lambda: 10**9,
                       headings=dict(A=1.092, B=0.))
            try:
                with self.assertRaisesRegex(RuntimeError, "door margin"):
                    RelayControl(node, route).monitor(dict(A=(.8,0.), B=(1.,2.)))
            finally:
                trial.finish(10**9, False, "test")
            with (trial.directory/"door_tracking.csv").open() as f:
                last = list(csv.DictReader(f))[-1]
            self.assertEqual(last["phase"], "1")
            self.assertAlmostEqual(float(last["yaw_rad"]), 1.092)
            self.assertAlmostEqual(float(last["goal_error_m"]), .2)
            self.assertAlmostEqual(float(last["margin_m"]), .0017)

    def test_release_rechecks_yaw_and_line_before_sending_either_car(self):
        from scripts.relay_control import RelayControl
        stops = dict(A=((0., 0.), (1., 0.), (2., 0.)),
                     B=((0., 2.), (1., 2.), (2., 2.)))
        route = Bag(stops=stops, phases=[(1,1), (2,2)], enabled=lambda *_: True,
                    segment=lambda k,i: stops[k][i:i+2])
        walls = Bag(half=.15, margin=lambda *_: .045, turn_room=lambda *_: False,
                    line=lambda *_: .015)
        node = Bag(arrival_tolerance=.025, field_limits=True, delay_b_step=None,
                   door_walls=walls, settled_at=lambda *_: True, event=Mock(), get_logger=Mock(),
                   headings=dict(A=0., B=math.radians(7)), positions=lambda: {k:r[0] for k,r in stops.items()})
        ctrl = RelayControl(node, route)
        ctrl.send = Mock()
        ctrl.release()
        self.assertEqual(set(ctrl.send.call_args.args[0]), {"A", "B"})
        ctrl.send.reset_mock()
        walls.line = lambda *_: .005
        with self.assertRaisesRegex(RuntimeError, "B 门口直线余量不足"):
            ctrl.release()
        ctrl.send.assert_not_called()
        node.headings["B"] = math.radians(12)
        with self.assertRaisesRegex(RuntimeError, "B 车头偏离出口.*12.0"):
            ctrl.release()
        ctrl.send.assert_not_called()

    def test_only_last_straight_door_leg_uses_the_bay_checker(self):
        from nav_msgs.msg import Path as NavPath
        from scripts.relay_control import RelayControl

        for doors_enabled, phase, intended in (
            (True, 0, "goal_checker"),
            (True, 1, "goal_checker"),
            (True, 2, "bay_stop"),
            (False, 2, "goal_checker"),
        ):
            client = Mock()
            client.send_goal_async.return_value.result.return_value.accepted = True
            node = Bag(
                path_clients={"A": client},
                pending=[],
                path=lambda _: NavPath(),
                door_walls=object() if doors_enabled else None,
                clock_ns=lambda: 2,
                wait=Mock(),
                arrival_tolerance=0.025,
                field_limits=True,
            )
            ctrl = RelayControl(node, Bag(phases=range(4), stops={"A": [(0.,0.),(0.,.4),(0.,.9),(0.,1.4),(0.,1.4)]}))
            ctrl.event = Mock()
            ctrl.done["A"] = phase
            ctrl.send({"A": [(1.0, 1.0), (1.0, 1.5)]})
            self.assertEqual(client.send_goal_async.call_args.args[0].goal_checker_id, intended)
            self.assertTrue(node.wait.call_args.kwargs["monitor"])


class JointRoadmap(unittest.TestCase):
    """Cross-check the vectorised search against a small exhaustive oracle."""

    @staticmethod
    def cost(before, after):
        a, b = (math.dist(p, q) + 0.32 * (p != q) for p, q in zip(before, after))
        return max(a, b) + 0.10 * (a + b)

    def compare(self, points, links, goal=(1, 0)):
        gap = 0.52

        def clear(a, b):
            return frozenset((a, b)) in links

        def edges(a):
            return [b for b in points if b == a or clear(a, b) and math.dist(a, b) >= doors.MIN_MOVE]

        best = {}
        queue = [(0.0, (points[0], points[1]))]
        target = tuple(points[j] for j in goal)
        while queue:
            cost, state = heappop(queue)
            if state in best:
                continue
            best[state] = cost
            if state == target:
                break
            a, b = state
            for c, d in product(edges(a), edges(b)):
                if (c, d) not in best and segment_clearance(a, c, b, d) >= gap:
                    heappush(queue, (cost + self.cost(state, (c, d)), (c, d)))
        answer = doors.parallel_moves(points, (0, 1), goal, gap, 10000, clear)
        if target not in best:
            self.assertIsNone(answer)
            return
        paths, _ = answer
        states = list(zip(paths["A"], paths["B"], strict=True))
        self.assertEqual(states[0], (points[0], points[1]))
        self.assertEqual(states[-1], target)
        total = 0.0
        for (a, b), (c, d) in pairwise(states):
            self.assertIn(c, edges(a))
            self.assertIn(d, edges(b))
            self.assertGreaterEqual(segment_clearance(a, c, b, d), gap)
            total += self.cost((a, b), (c, d))
        self.assertAlmostEqual(total, best[target])

    def test_intersection_and_collinear_or_motionless(self):
        for pts, edges in (
            ([(-1, 0), (0, -1), (1, 0), (0, 1)], [(0, 2), (1, 3)]),
            ([(0, 0), (3, 0), (2, 0), (1, 0)], [(0, 2), (1, 3)]),
            ([(0, 0), (1, 0), (2, 0), (1, 2)], [(0, 2), (1, 3)]),
            ([(0, 0), (0, 1), (1, 0), (1, 1)], [(0, 2), (1, 3)]),
        ):
            self.compare(pts, {frozenset((pts[a], pts[b])) for a, b in edges}, (2, 3))

    def test_small_random_roadmaps(self):
        for seed in range(40):
            rng = np.random.default_rng(seed)
            pts = [(-1.0, 0.0), (1.0, 0.0)] + list(map(tuple, rng.uniform(-1, 1, (5, 2))))
            links = {frozenset(p) for p in combinations(pts, 2) if rng.random() < 0.52}
            with self.subTest(seed=seed):
                self.compare(pts, links)


class Doors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        folder = Path(cls.temp.name)
        cls.file = example(folder)
        cls.raw, _ = map_data(cls.file)
        cls.radius = footprint_radius()
        cls.safe = doors.cleared(cls.raw)
        cls.start = dict(A=cls.raw.cell_to_map((24, 11)), B=cls.raw.cell_to_map((81, 96)))
        cls.goal = dict(A=cls.start["B"], B=cls.start["A"])
        cls.heading = dict(A=math.pi / 2, B=-math.pi / 2)
        cls.robots = dict(A="tb_first", B="tb_second")
        cls.swap = folder / "swap.yaml"
        cls.swap.write_text(yaml.safe_dump(dict(S1=list(cls.start["A"]), S2=list(cls.start["B"]))))
        cls.inputs = {
            n: (cls.raw.as_costmap(), pose(cls.start[k], cls.heading[k]), pose(cls.goal[k]))
            for k, n in cls.robots.items()
        }
        with patch.dict(os.environ, ROS_DOMAIN_ID="65"):
            cls.data = doors.from_inputs(cls.inputs, cls.robots, cls.file, cls.start, 50000, mode="REAL")

    @patch.dict(os.environ, ROS_DOMAIN_ID="65")
    def test_refine_tight_door_rechecks_both_routes_and_exact_turn(self):
        x, y = self.start["A"]
        start = dict(self.start, A=(x + .018, y))
        goal = dict(self.goal, B=start["A"])
        inputs = {n: (self.raw.as_costmap(), pose(start[k], self.heading[k]), pose(goal[k]))
                  for k,n in self.robots.items()}
        data = doors.from_inputs(inputs, self.robots, self.file, start, 50000, mode="REAL")
        stats = data["search"]["doors"]["A"]
        self.assertGreater(stats["spare_m"], stats["original_spare_m"] + .003)
        rows = {k:data["paths_m"][n] for k,n in self.robots.items()}
        self.assertEqual(rows["A"][1], rows["B"][-2])
        for k,row in rows.items():
            self.assertEqual((row[0],row[-1]), (start[k],goal[k]))
        folder = Path(self.temp.name)
        plan, marks = folder/"refined.json", folder/"refined.yaml"
        marks.write_text(yaml.safe_dump(dict(S1=list(start["A"]), S2=list(start["B"]))))
        plan.write_text(json.dumps(data))
        read_cbs(plan, self.file, self.robots, marks)
        # A stale certificate or an arbitrary shift inside the same cell is invalid.
        p = rows["A"][1]
        rows["A"][1] = rows["B"][-2] = (p[0] + .001, p[1])
        with self.assertRaises(ValueError):
            doors.validate(self.safe, self.raw, rows, self.heading, self.radius)
        rows["A"][1] = rows["B"][-2] = p
        original = doors.Walls.turn_room
        with patch.object(doors.Walls, "turn_room",
                          lambda w,q,r: False if q == p else original(w,q,r)):
            with self.assertRaises(ValueError):
                doors.validate(self.safe, self.raw, rows, self.heading, self.radius)
        rows["A"][2] = (rows["A"][2][0] + .008, rows["A"][2][1])
        with self.assertRaises(ValueError):
            doors.validate(self.safe, self.raw, rows, self.heading, self.radius)

    def test_refinement_can_fall_back_to_valid_grid_plan(self):
        x, y = self.start["A"]
        start = dict(self.start, A=(x + .018, y))
        goal = dict(self.goal, B=start["A"])
        validate = doors.validate
        def exact_only(grid, raw, paths, *args):
            p = paths["A"][1]
            if p != grid.cell_to_map(grid.map_to_cell(p)):
                raise ValueError("synthetic rejected refinement")
            return validate(grid, raw, paths, *args)
        with patch.object(doors, "validate", side_effect=exact_only) as checks:
            paths, cert, stats = doors.plan(self.safe, self.raw, start, goal, self.heading, self.radius, 50000)
            self.assertGreater(checks.call_count, 1)
        self.assertNotIn("shift_m", stats["doors"]["A"])
        self.assertEqual(cert, validate(self.safe, self.raw, paths, self.heading, self.radius))

    def test_lane_only_reduces_padding_and_keeps_body_size(self):
        for body, padding, expected in ((.13, .02, .14), (.16, .03, .17), (.14, .01, .15)):
            with patch.object(doors, "footprint_dimensions", return_value=(body, padding)):
                w = doors.Walls(self.raw, math.sqrt(2)*(body + padding))
                self.assertAlmostEqual(w.lane.half, expected)
                self.assertAlmostEqual(w.half, body + padding)
                self.assertIs(w.lane.full, w)

    def test_generic_widths_two_axes_closed_and_unknown(self):
        # A wall on each side. Mirror axes, vary width and cell semantics.
        for width_mm in (270, 280, 285, 295, 305, 315, 325, 350, 410):
            for vertical in (True, False):
                raw = self.raw
                cells = np.zeros((240, 240), dtype=np.uint8)
                lo = 80
                hi = lo + width_mm // 5
                cells[:, :lo] = 254
                cells[:, hi:] = 255
                mid = (lo + hi) * .0025
                a, b = (mid, .3), (mid, .9)
                if not vertical:
                    cells, a, b = cells.T, a[::-1], b[::-1]
                grid = replace(raw, resolution=.005, width=240, height=240,
                               costs=tuple(cells.ravel().tolist()))
                walls = doors.Walls(grid, self.radius)
                self.assertAlmostEqual(walls.half, .15)
                self.assertAlmostEqual(walls.lane.half, .14)
                self.assertAlmostEqual(walls.lane.line(a, b), width_mm / 2000 - .14)
                self.assertEqual(walls.lane.line(a, b) >= doors.REQUIRED, width_mm > 290)
                self.assertEqual(walls.line(a, b) >= .010, width_mm > 320)
                self.assertEqual(walls.lane.turn_room(a, 0.), walls.turn_room(a, 0.))
                self.assertFalse(walls.lane.open_chord(grid, a, b))

    def test_lane_scope_keeps_middle_and_inner_moves_full_size(self):
        walls = doors.Walls(self.raw, self.radius)
        for xs, expected in [
            ([0., 0., .6, 1., 1., 1.7, 1.7], [True, True, False, False, True, True, True]),
            ([0., .2, .8, 1.3, 1.9, 2.1], [False, True, False, True, False, False]),
        ]:
            row = [(x, 0.) for x in xs]
            for i, narrow in enumerate(expected):
                self.assertIs(doors.stage_walls(walls, row, i), walls.lane if narrow else walls)
        self.assertIs(walls.lane.lane, walls.lane)
        self.assertIs(walls.lane.full, walls)

    def test_lane_probe_is_oriented_from_the_exit_and_checks_both_trips(self):
        # A looks north. A 2 cm west shift leaves 27.5 mm outside the lane envelope.
        x, y = self.start["A"]
        out = [(x, y), (x, 0.81)]
        incoming = [(x - 0.02, 0.81), (x - 0.02, y)]
        probe = doors.lane_reserve(self.raw, self.radius, out, incoming)
        self.assertAlmostEqual(probe["left_1cm_m"], 0.0175)
        self.assertAlmostEqual(probe["right_1cm_m"], 0.0375)
        self.assertGreater(probe["envelope_m"], 0)
        self.assertLess(probe["envelope_m"], .01)
        central = doors.lane_reserve(self.raw, self.radius, out, out[::-1])
        self.assertAlmostEqual(central["left_1cm_m"], 0.0375)
        self.assertGreater(central["envelope_m"], 0.015)
        self.assertEqual(out[0], self.start["A"])

    def test_sweeps_with_turns_only_in_the_hall(self):
        walls = doors.Walls(self.raw, self.radius)
        for k, n in self.robots.items():
            path = self.data["paths_m"][n]
            self.assertEqual(path[0], self.start[k])
            self.assertEqual(path[-1], self.goal[k])
            self.assertFalse(self.safe.passable(self.safe.map_to_cell(path[0])))
            self.assertTrue(all(self.safe.passable(self.safe.map_to_cell(p)) for p in path[1:-1]))
            self.assertAlmostEqual(walls.margin(path[0], self.heading[k]), 0.0375)
            self.assertLess(walls.margin(path[0], self.heading[k] + math.pi / 4), 0)
            self.assertGreaterEqual(walls.line(*path[:2]), doors.REQUIRED)
            self.assertGreaterEqual(walls.line(*path[-2:]), doors.REQUIRED)
        self.assertGreater(self.data["relay"]["reachable"], 1)
        self.assertGreaterEqual(self.data["relay"]["swept_m"], self.data["minimum_planned_separation_m"])

    @patch.dict(os.environ, ROS_DOMAIN_ID="65")
    def test_sync_is_bound_to_the_survey_and_changes_only_gates(self):
        sync = doors.from_inputs(
            self.inputs, self.robots, self.file, self.start, 50000, mode="REAL", barrier=True
        )
        self.assertEqual(sync["planner"], "doors_sync")
        self.assertEqual(sync["paths_m"], self.data["paths_m"])
        self.assertEqual(sync["lane_mask"], self.data["lane_mask"])
        self.assertEqual(sync["relay"]["phases"], self.data["relay"]["phases"])
        for gates in sync["relay"]["needs"].values():
            self.assertTrue(all(need >= i for i, need in enumerate(gates)))
        filename = Path(self.temp.name) / "controlled.json"
        filename.write_text(json.dumps(sync))
        _, _, restored, raw = read_cbs(filename, self.file, self.robots, self.swap, include_plan=True)
        self.assertEqual(restored["relay"], sync["relay"])
        self.assertIsNotNone(raw)
        sync["relay"]["needs"]["B"][-1] -= 1
        filename.write_text(json.dumps(sync))
        with self.assertRaises(ValueError):
            read_cbs(filename, self.file, self.robots, self.swap)

    def test_nose_to_wall_never_turned_in_bay(self):
        yaw = dict(self.heading, B=self.heading["A"])
        with self.assertRaisesRegex(ValueError, "B 门口"):
            doors.plan(self.safe, self.raw, self.start, self.goal, yaw, self.radius, 50000)
        walls = doors.Walls(self.raw, self.radius)
        a, b = self.data["paths_m"]["tb_first"][:2]
        self.assertTrue(doors.aligned_start(walls, a, b, doors.angle(a, b)))
        self.assertTrue(doors.aligned_start(walls, a, b, doors.angle(a, b) + math.radians(5)))
        self.assertFalse(doors.aligned_start(walls, a, b, math.nan))

    def test_deep_bay_realigns_before_door_without_moving_either_mark(self):
        cells = np.array(self.raw.costs).reshape(self.raw.height, self.raw.width)
        cells[1:28, 8:41] = 0
        cells[28:39, 1:17] = 254
        cells[28:39, 32:46] = 254
        raw = replace(self.raw, costs=tuple(cells.ravel().tolist()))
        safe = doors.cleared(raw)
        start = dict(self.start, A=raw.cell_to_map((18,11)))
        goal = dict(self.goal, B=start["A"])
        paths, cert, meta = doors.plan(safe, raw, start, goal, self.heading, self.radius, 50000)
        self.assertEqual(paths["A"][0], start["A"])
        self.assertEqual(paths["B"][-1], start["A"])
        self.assertEqual(paths["A"][1], meta["doors"]["A"]["inner"])
        self.assertEqual(paths["A"][:3], paths["B"][-3:][::-1])
        self.assertGreaterEqual(cert["swept_m"], cert["minimum_m"])
        self.assertEqual(doors.validate(safe, raw, paths, self.heading, self.radius), cert)
        damaged = copy.deepcopy(paths)
        damaged["A"][1] = raw.cell_to_map((10, 14))
        damaged["B"][-2] = damaged["A"][1]
        with self.assertRaises(ValueError):
            doors.validate(safe, raw, damaged, self.heading, self.radius)
        # An unknown cell at the intermediate stop invalidates the manoeuvre.
        x,y = raw.map_to_cell(paths["A"][1])
        cells[y,x] = 255
        obstacle = replace(raw, costs=tuple(cells.ravel().tolist()))
        with self.assertRaises(ValueError):
            doors.validate(safe, obstacle, paths, self.heading, self.radius)

    def test_full_circle_includes_map_edges_and_closed_cells(self):
        walls = doors.Walls(self.raw, self.radius)
        walls.blocked[:] = False
        walls.origin = np.zeros(2)
        walls.step = .01
        walls.blocked = np.zeros((100, 100), bool)
        walls.size = np.array([100, 100])
        self.assertTrue(walls.turn_room((.5, .5), .02))
        self.assertFalse(walls.turn_room((.23, .5), .02))
        # Its centre lies outside the turning disk but its nearest edge does not.
        walls.blocked[50, 73] = True
        self.assertFalse(walls.turn_room((.5, .5), .02))
        self.assertTrue(walls.turn_room((.49, .5), .02))

    def test_exit_correction_checks_the_entire_swept_arc(self):
        a, b = (0., 0.), (1., 0.)
        walls = Bag(half=.15, margin=lambda pos, yaw: .04, turn_room=lambda pos, extra: False)
        for deg in (-10, -5, 4, 5, 10, 370):
            self.assertTrue(doors.aligned_start(walls, a, b, math.radians(deg)))
        for deg in (-10.001, 10.001, 180, math.inf):
            self.assertFalse(doors.aligned_start(walls, a, b, math.radians(deg)))
        walls.margin = lambda pos, yaw: .08
        self.assertFalse(doors.aligned_start(walls, a, b, math.radians(17)))
        walls.turn_room = lambda pos, extra: True
        walls.margin = lambda pos, yaw: .09
        self.assertTrue(doors.aligned_start(walls, a, b, math.radians(-20)))
        self.assertFalse(doors.aligned_start(walls, a, b, math.radians(20.1)))
        # Lipschitz clearance: the endpoints pass but a corner approaches
        # an obstacle in the middle of the turn.
        walls.margin = lambda pos, yaw: .009 + .19 * abs(yaw - math.radians(4))
        self.assertFalse(doors.aligned_start(walls, a, b, math.radians(8)))
        walls.margin = lambda pos, yaw: .009
        self.assertFalse(doors.aligned_start(walls, a, b, math.radians(6)))

    def test_offline_diagnosis_does_not_retarget_an_approved_mark(self):
        wrong = dict(self.heading, B=self.heading["A"])
        with self.assertRaisesRegex(ValueError, r"B 门口（S2）.*车头.*°"):
            doors.plan(self.safe, self.raw, self.start, self.goal, wrong, self.radius, 50000, explain=True)
        for sign, direction in ((1, "左"), (-1, "右")):
            x, y = self.start["A"]
            # Previously rejected at 33 mm off centre. Preserve exact endpoints.
            close = dict(self.start, A=(x + sign * 0.033, y))
            path, _, _ = doors.plan(self.safe, self.raw, close, dict(self.goal, B=close["A"]),
                                    self.heading, self.radius, 50000)
            self.assertEqual((path["A"][0], path["B"][-1]), (close["A"], close["A"]))
            start = dict(self.start, A=(x + sign * 0.046, y))
            goal = dict(self.goal, B=start["A"])
            before = copy.deepcopy((start, goal))
            with self.assertRaisesRegex(ValueError, "S1.*向" + direction + ".*cm"):
                doors.plan(self.safe, self.raw, start, goal, self.heading, self.radius, 50000, explain=True)
            self.assertEqual(before, (start, goal))
            with self.assertRaisesRegex(ValueError, "A 门口没有足够宽"):
                doors.plan(self.safe, self.raw, start, goal, self.heading, self.radius, 50000)

    def test_unrecoverable_geometry_no_suggested_move(self):
        walls = doors.Walls(self.raw, self.radius)
        msg = doors.placement_hint(self.raw, walls, np.empty((0, 2)), self.start["B"], self.heading["B"])
        self.assertIn("未找到", msg)
        self.assertNotIn("向左", msg)
        self.assertNotIn("向右", msg)

    def test_same_turn_point_not_replaced_by_a_different_lattice_vertex(self):
        with patch.object(doors, "pivot_options", return_value=[(0.1, (1.0, 1.0), 0.03)]):
            with self.assertRaisesRegex(ValueError, "转身点太近"):
                doors.plan(self.safe, self.raw, self.start, self.goal, self.heading, self.radius, 50000)

    def test_wait_in_bay_does_not_bypass_heading_or_last_leg_checks(self):
        routes={k:self.data["paths_m"][n] for k,n in self.robots.items()}
        routes={k:[p[0],*p,p[-1]] for k,p in routes.items()}
        self.assertEqual(doors.movement_bounds(routes["A"])[0],1)
        for key,row in routes.items():
            self.assertEqual(doors.moving_path(row),self.data["paths_m"][self.robots[key]])
            self.assertEqual(row[0],row[1])
            self.assertEqual(row[-1],row[-2])
        with self.assertRaisesRegex(ValueError,"车头未对准"):
            doors.validate(self.safe,self.raw,routes,dict(self.heading,A=-math.pi/2),self.radius)

    def test_closed_wall_or_unknown_in_middle_of_sweep(self):
        route = self.data["paths_m"]["tb_first"]
        for cost in (254, 255):
            values = list(self.raw.costs)
            values[19 * self.raw.width + 29] = cost  # offset from the centre line
            obstacle = replace(self.raw, costs=tuple(values))
            walls = doors.Walls(obstacle, self.radius)
            a, b = route[:2]
            self.assertGreater(walls.margin(a, self.heading["A"]), 0)
            self.assertLess(walls.line(a, b), 0)
            with self.assertRaises(ValueError):
                doors.validate(
                    self.safe,
                    obstacle,
                    {k: self.data["paths_m"][n] for k, n in self.robots.items()},
                    self.heading,
                    self.radius,
                )

    def live_inputs(self):
        inputs = copy.deepcopy(self.inputs)
        for grid, robot, _ in inputs.values():
            grid.header.stamp = Bag(sec=9, nanosec=0)
            robot.header.stamp = Bag(sec=10, nanosec=0)
        return inputs

    @patch.dict(os.environ, ROS_DOMAIN_ID="65")
    def test_alternatives_are_reviewed_again_on_the_same_pair_survey(self):
        def propose(**kw):
            return doors.from_inputs(
                self.live_inputs(), self.robots, self.file, self.start, 50000,
                mode="REAL", detour=True, **kw,
            )

        with self.assertRaises(ValueError):
            propose()
        with self.assertRaises(ValueError):
            propose(both_at_ns=10_000_000_000, barrier=True)
        plan = propose(both_at_ns=10_000_000_000)
        self.assertLessEqual(len(plan["detours"]), 2)
        self.assertEqual(plan["search"]["centre"]["alternatives"], len(plan["detours"]))
        path = Path(self.temp.name) / "branch.json"

        def check(p):
            path.write_text(json.dumps(p))
            return read_cbs(path, self.file, self.robots, self.swap, include_plan=True)

        self.assertEqual(check(plan)[2]["detours"], json.loads(path.read_text())["detours"])
        with self.assertRaisesRegex(ValueError, "同场取图"):
            check(dict(plan, search={}))
        # Also exercise a layout without a second profitable route.
        copy_route = dict(paths={k: plan["paths_m"][n] for k,n in self.robots.items()},
                          relay=plan["relay"])
        with self.assertRaises(ValueError):
            check(dict(plan, detours=[copy_route]*3))
        tampered = copy.deepcopy(copy_route)
        tampered["relay"]["swept_m"] += .02
        with self.assertRaisesRegex(ValueError, "与路线或地图不符"):
            check(dict(plan, detours=[tampered]))

    def test_both_maps_preserve_all_obstacles_and_need_fresh_measurements(self):
        inputs = self.live_inputs()
        a, b = (inputs[name][0] for name in self.robots.values())
        i = 46 * self.raw.width + 30
        a.data[i : i + 4] = [253, 0, 255, 1]
        b.data[i : i + 4] = [0, 254, 2, 255]
        combined, details = doors.paired_survey(inputs, self.robots, 10_000_000_000)
        self.assertEqual(combined.costs[i : i + 4], (253, 254, 255, 255))
        self.assertEqual((details["blocked_only_a"], details["blocked_only_b"]), (2, 2))
        self.assertEqual(b.data[i], 0)
        self.assertEqual(a.data[i + 3], 1)
        for robot, index, seconds in (("tb_first", 0, 0), ("tb_second", 1, 7), ("tb_first", 1, 12)):
            bad = self.live_inputs()
            bad[robot][index].header.stamp.sec = seconds
            with self.assertRaisesRegex(ValueError, "时间异常"):
                doors.paired_survey(bad, self.robots, 10_000_000_000)
        b.metadata.origin.position.x += 0.1
        with self.assertRaisesRegex(ValueError, "geometry"):
            doors.paired_survey(inputs, self.robots, 10_000_000_000)

    def test_reciprocal_peer_core_preserves_shared_lethal_unknown_and_outside(self):
        inputs=self.live_inputs()
        a,b=(inputs[name][0] for name in self.robots.values())
        i=11*self.raw.width+24
        j=96*self.raw.width+81
        b.data[i:i+4]=[254,254,255,254]
        a.data[i+1]=254
        a.data[j:j+2]=[254,254]
        b.data[i+6]=254
        grid,meta=doors.paired_survey(inputs,self.robots,10_000_000_000)
        split=doors.separate_peer_returns(inputs,self.robots,grid,meta)
        self.assertEqual(split.costs[i:i+4],(0,254,255,0))
        self.assertEqual(split.costs[i+6],254)
        self.assertEqual(grid.costs[i],254)
        self.assertEqual(split.costs[j],0)
        self.assertEqual(a.data[j],254)

    def test_one_sided_obstacle_does_not_count_as_two_parked_peers(self):
        inputs = self.live_inputs()

        def make(both):
            return doors.from_inputs(
                inputs,
                self.robots,
                self.file,
                self.start,
                50000,
                mode="REAL",
                both_at_ns=10_000_000_000 if both else None,
            )

        plan = make(True)
        self.assertEqual(plan["lane_mask"], self.data["lane_mask"])
        self.assertIn("both_maps", plan["search"])
        x, y = self.raw.map_to_cell(self.start["A"])
        inputs["tb_second"][0].data[y * self.raw.width + x] = 254
        with self.assertRaisesRegex(ValueError, "占用"):
            make(True)
        self.assertNotIn("both_maps", make(False)["search"])

    def test_survey_includes_inscribed_and_static_walls(self):
        survey = list(self.raw.costs)
        survey[0] = 0
        survey[13 * self.raw.width + 24] = 253
        raw, _ = doors.combine(replace(self.raw, costs=tuple(survey)), self.file)
        self.assertEqual(raw.costs[0], 254)
        self.assertEqual(doors.encode(raw)[13][24], "+")
        path = self.data["paths_m"]["tb_first"]
        self.assertFalse(doors.clear_line(raw, *path[:2]))
        self.assertEqual(doors.encode(doors.restore(self.data, self.file)), self.data["lane_mask"])

    @patch.dict(os.environ, ROS_DOMAIN_ID="65")
    def test_roundtrip_and_changes(self):
        filename = Path(self.temp.name) / "route.json"

        def check(data):
            filename.write_text(json.dumps(data))
            return read_cbs(filename, self.file, self.robots, self.swap, include_plan=True)

        paths, step, meta, raw = check(self.data)
        self.assertEqual(step, 0.025)
        self.assertEqual(paths, self.data["paths_m"])
        self.assertEqual(meta["planner"], "doors")
        self.assertEqual(survey_mask(doors.cleared(raw)), self.data["mask"])
        for field, bad in (
            ("planning_factor", 2),
            ("lane_yaws", None),
            ("lane_mask", []),
            ("lane_yaws", dict(A=0, B=0)),
            ("map_sha256", "other"),
            ("domain", "66"),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                check(dict(self.data, **{field: bad}))
        for field in ("lane_mask", "mask"):
            bad = copy.deepcopy(self.data)
            bad[field][0] = "." + bad[field][0][1:]
            with self.assertRaises(ValueError):
                check(bad)
        bad = copy.deepcopy(self.data)
        bad["relay"]["needs"]["B"][-1] += 1
        with self.assertRaises(ValueError):
            check(bad)

    def test_stale_heading_or_frame(self):
        for label in ("missing", "frame", "goal", "shifted"):
            inp = copy.deepcopy(self.inputs)
            _, a, b = inp["tb_first"]
            if label == "missing":
                a.pose.orientation.w = 0
            elif label == "frame":
                a.header.frame_id = "odom"
            elif label == "goal":
                b.pose.position.x += 0.02
            else:
                a.pose.position.y += 0.16
            with self.assertRaises(ValueError):
                doors.from_inputs(inp, self.robots, self.file, self.start, 50000, mode="REAL")

    def test_exact_diagonal_sweep_and_edges(self):
        # A thin obstacle more than a half-width off the line is outside.
        costs = [0] * 3600
        costs[30 * 60 + 30] = 254
        walls = doors.Walls(
            Grid(60, 60, tuple(costs), 0.025, planar_origin(0, 0), "map", True), self.radius
        )
        self.assertLess(walls.line((0.3, 0.3), (1.2, 1.2)), 0)
        self.assertGreater(walls.line((0.3, 0.63), (0.9, 1.23)), 0.02)
        self.assertLess(walls.margin((0.15, 0.3), math.pi / 4), 0)
        with self.assertRaises(ValueError):
            walls.margin((0.2, math.inf), 0)
