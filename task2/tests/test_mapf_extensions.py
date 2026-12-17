"""Exercise both searches, field schedule revalidation and blocked cases without ROS."""
import copy
from itertools import groupby
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from exercises.supplied.planner_api import SearchLimitReached
from scripts import door_lanes, mapf_extensions as ext
from scripts.benchmark_relay import CAR, PEER, YAW, DEFAULT, scene
from scripts.mapf_demo import plan_demo
from scripts.native_schedule import first_close_step
from scripts.passing_plan import map_data, read_cbs
from tests.test_doors import pose, example


class ExtensionSearch(unittest.TestCase):
    def test_single_lane_without_a_passing_place(self):
        # A single edge with no diversion cannot host a two-way swap.
        points = [(0., 0.), (.6, 0.)]
        starts = dict(A=(-.4, 0.), B=(1., 0.))
        goals = dict(A=starts["B"], B=starts["A"])
        ends = dict(zip(("A", "B"), points))
        for method in ext.METHODS:
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "No " + method):
                ext.solve(method, points, starts, goals, ends, {}, lambda a, b: True, .3, 5000)
            with self.assertRaises(SearchLimitReached):
                ext.solve(method, points, starts, goals, ends, {}, lambda a, b: True, .3, 1)

    def test_goal_occupied_after_priority_route_finishes(self):
        graph = ext.Roadmap([(0., 0.), (1., 0.)], {0: [1], 1: [0]}, 0, 1,
                            (-1., 0.), (2., 0.), None, None)
        # Fixed robot finishes on the goal before the follower can reach it.
        self.assertIsNone(ext.reserved_search(graph, [(2., 1.), (2., 0.)], .3, ext.Budget(500)))

    def test_following_robot_cannot_park_before_a_later_conflict(self):
        graph = ext.Roadmap([(0., 0.), (1., 0.)], {0: [1], 1: [0]}, 0, 1,
                            (-1., 0.), (2., 0.), None, None)
        fixed = [(2., 1.)] * 4 + [(2., 0.), (2., -1.)]
        other = ext.reserved_search(graph, fixed, .3, ext.Budget(500))
        self.assertIsNotNone(other)
        self.assertGreater(len(other), len(fixed))
        self.assertIsNone(first_close_step(dict(A=fixed, B=other), .3))

    def test_same_side_initial_reservation(self):
        starts = scene(True, 0, "left-left")
        demo = plan_demo("reservation", DEFAULT, (*starts[CAR], YAW), (*starts[PEER], YAW - math.pi))
        self.assertGreater(demo["search"]["mapf"]["initial_wait_steps"], 0)
        self.assertIsNone(first_close_step(demo["paths_m"], demo["validation"]["minimum_m"]))

    def test_three_separate_legs_and_no_joint_fallback(self):
        with patch.object(door_lanes, "parallel_moves", side_effect=AssertionError("Joint fallback")):
            report = plan_demo("parking", DEFAULT)
        owners = [step["moving"] for step in report["phases"]]
        self.assertTrue(all(len(o) == 1 for o in owners))
        first, second = report["search"]["mapf"]["priority_order"]
        self.assertEqual([k for k, _ in groupby(owners)], [[first], [second], [first]])
        self.assertEqual(report["mode"], "OFFLINE")
        self.assertIsNone(first_close_step(report["paths_m"], report["validation"]["minimum_m"]))


class ExtensionRecord(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cls.file = example(root)
        raw, _ = map_data(cls.file)
        cls.robots = {"A": "tb_first", "B": "tb_second"}
        cls.start = {"A": raw.cell_to_map((24, 11)), "B": raw.cell_to_map((81, 96))}
        cls.swap = root / "swap.yaml"
        cls.swap.write_text(yaml.safe_dump(dict(S1=list(cls.start["A"]), S2=list(cls.start["B"]))))
        cls.planfile = root / "sample.json"
        cls.inputs = {}
        for k, name in cls.robots.items():
            costs = raw.as_costmap()
            # S1 and S2 are independent of small localisation updates after recording.
            x, y = cls.start[k]
            current = pose((x + .001, y), math.pi/2 if k == "A" else -math.pi/2)
            current.header.stamp = costs.header.stamp = SimpleNamespace(sec=10, nanosec=0)
            cls.inputs[name] = costs, current, pose(cls.start[ext.PEER[k]])

    def plan(self, method, **kwargs):
        return door_lanes.from_inputs(self.inputs, self.robots, self.file, self.start,
                                      50000, mode="REAL", algorithm=method, **kwargs)

    def read(self, data):
        self.planfile.write_text(json.dumps(data, allow_nan=False))
        return read_cbs(self.planfile, self.file, self.robots, self.swap)

    @patch.dict(os.environ, ROS_DOMAIN_ID="65")
    def test_cbs_record_round_trip_without_joint_fallback(self):
        with patch.object(door_lanes, "parallel_moves", side_effect=AssertionError("Joint fallback")):
            data = self.plan("doors_cbs", both_at_ns=10**10)
        self.assertEqual(data["solver"], "cbs")
        self.assertGreaterEqual(data["search"]["cbs"]["low_calls"], 2)
        self.read(data)
        for key, value in (("planner", "doors"), ("solver", "joint"), ("search", {})):
            with self.assertRaises(ValueError):
                self.read(dict(data, **{key: value}))
        with self.assertRaises(ValueError):
            self.plan("doors_cbs", both_at_ns=10**10, barrier=True)

    def test_missing_stale_or_mixed_map_inputs(self):
        for method in (*ext.METHODS, "doors_cbs"):
            for options in ({}, {"both_at_ns": 15 * 10**9}, {"both_at_ns": 10**10, "detour": True}):
                with self.subTest(method=method, options=options), self.assertRaises(ValueError):
                    self.plan(method, **options)

    @patch.dict(os.environ, ROS_DOMAIN_ID="65")
    def test_both_physical_schedule_formats_round_trip(self):
        for method in ext.METHODS:
            with self.subTest(method=method), patch.object(door_lanes, "parallel_moves",
                                                         side_effect=AssertionError("Joint fallback")):
                data = self.plan(method, both_at_ns=10**10)
                paths, _ = self.read(data)
                self.assertEqual(data["planner"], method)
                for key, name in self.robots.items():
                    self.assertEqual(paths[name][-1], self.start[ext.PEER[key]])
                    self.assertNotEqual(paths[name][0], self.start[key])
                self.assertIsNone(first_close_step(paths, data["relay"]["minimum_m"]))
                changed = copy.deepcopy(data)
                changed["relay"]["minimum_m"] -= .01
                with self.assertRaises(ValueError):
                    self.read(changed)
                changed = copy.deepcopy(data)
                del changed["search"]["both_maps"]
                with self.assertRaises(ValueError):
                    self.read(changed)
                for wrong in ("doors_sync", "parking" if method == "reservation" else "reservation"):
                    with self.assertRaises(ValueError):
                        self.read(dict(data, planner=wrong))
