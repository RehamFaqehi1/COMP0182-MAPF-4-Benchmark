"""Synthetic geometry and counterfactual visit orders. No real robot imports."""

import copy
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scout import BOARDS, PARKS, activate, describe, itinerary, tour, view_stops


class LocalisationQuiz(unittest.TestCase):
    def test_replay_projects_only_the_recorded_rays_and_keeps_refusals_distinct(self):
        from field_replay import localisation_quiz

        rays = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        pose = [0.0, 0.0, math.pi / 2]
        best = dict(pose=pose, rays=3, wall_fraction=1.0)
        alt = dict(best, pose=[1.0, 1.0, 0.0], wall_fraction=2 / 3)
        fit = dict(accepted=True, laser_xy=[-0.032, 0.0], best=best, alternatives=[alt])
        report = dict(accepted=True, write="verified", estimates=[fit, fit])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "laser.npz"
            self.assertIsNone(localisation_quiz(report, p, pose))
            np.savez(p, batch_1=rays, batch_2=rays, laser=fit["laser_xy"])
            quiz = localisation_quiz(report, p, pose)
            self.assertTrue(quiz["verified"])
            self.assertEqual(quiz["options"][0]["points"], [[0, 1000], [-1000, 0], [1000, 0]])
            self.assertEqual(quiz["options"][1]["points"][0], [2000, 1000])
            self.assertIsNone(localisation_quiz(report, p, alt["pose"]))
            refused = dict(write="none", accepted=False, estimates=[dict(fit, accepted=False)])
            self.assertIsNone(localisation_quiz(refused, p, pose))
            shown = localisation_quiz(refused, p, pose, allow_refusal=True)
            self.assertFalse(shown["verified"])
            repeated = dict(report, rescan_after=1, estimates=refused["estimates"]+[fit,fit])
            self.assertIsNone(localisation_quiz(repeated, p, pose))
            np.savez(p, batch_2=rays, batch_3=rays, laser=fit["laser_xy"])
            self.assertTrue(localisation_quiz(repeated, p, pose)["verified"])
            repeated["estimates"][1] = dict(fit,accepted=False)
            self.assertIsNone(localisation_quiz(repeated, p, pose))
            fit["alternatives"] = [best]
            self.assertIsNone(localisation_quiz(report, p, pose))
            fit["alternatives"] = [alt]
            np.savez(p, batch_2=rays, laser=[0.0, 0.0])
            self.assertIsNone(localisation_quiz(report, p, pose))

    def test_foreign_scans_never_added(self):
        from field_replay import example_scans

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            result = dict(map_sha256="other", source="Gazebo Classic", scene="arena", trials=[])
            (p / "results.json").write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "同一张地图"):
                example_scans(p, "expected")


class ShortExercise(unittest.TestCase):
    def test_shift_forward_left_in_physical_frame_only(self):
        from benchmark_scout import place_start
        original = [1., -.5, math.pi/2]
        changed = place_start(original, [2,8])
        self.assertTrue(np.allclose(changed, [.92,-.48,math.pi/2]))
        self.assertEqual(original, [1.,-.5,math.pi/2])

    def test_detect_dead_gazebo_even_when_the_launcher_is_alive(self):
        from benchmark_gazebo_locate import check_server_log

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "gazebo.log"
            check_server_log(log)
            log.write_text("[gzserver-1] Running\n[other-2]: process has died")
            check_server_log(log)
            log.write_bytes(
                b"x" * 20000 + b"\n[ERROR] [gzserver-1]: process has died [pid 62, exit code -11]"
            )
            with self.assertRaisesRegex(RuntimeError, "Gazebo"):
                check_server_log(log)

    def test_interruption_needs_the_shift_and_both_stop_receipts(self):
        import benchmark_scout as exam
        from field_replay import slip_events

        track = [
            [3.0, 0.8, 0.1, 0.0],
            [3.1, 0.68, 0.1, 0.0],
            [3.4, 0.68, 0.1, 0.0],
            [3.8, 0.68, 0.1, 0.0],
            [4.1, 0.68, 0.1, 0.0],
        ]
        alarm = dict(failure="drift", longest_drift=4, stamp_ns=3400000000)
        data = dict(
            mode="SIM",
            success=False,
            signs=[],
            arrivals=[],
            localisation=alarm,
            cancel_acknowledged=True,
            stop_observed=True,
        )
        report = dict(
            success=False,
            slip=dict(before_s=3.0, jump_m=-0.12),
            max_truth_gap_s=0.4,
            min_world_margin_m=0.05,
        )
        exam.check_interruption(data, report, track)
        self.assertAlmostEqual(report["slip"]["alarm_delay_s"], 0.3)
        for bad in (
            dict(mode="REAL"),
            dict(success=True),
            dict(stop_observed=False),
            dict(cancel_acknowledged=False),
            dict(signs=[1]),
            dict(arrivals=[1]),
            dict(localisation=dict(alarm, longest_drift=3)),
            dict(localisation=dict(alarm, stamp_ns=2900000000)),
        ):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                exam.check_interruption(dict(data, **bad), report, track)
        for bad in (track[1:], [*track, [4.3, 0.8, 0.1, 0.0]]):
            with self.assertRaises(RuntimeError):
                exam.check_interruption(data, report, bad)
        report["slip"].update(verified=True, stop_confirmed_by_s=3.8, recovery_checked_s=4.1)
        recovered = dict(accepted=True, checked=dict(pose=(0.699, 0.1, 0.0)))
        events = slip_events(dict(end=1100), report, track, data, recovered)
        self.assertEqual((events["jump"], events["alarm"], events["mm"]), (100, 400, 19))
        for bad in (dict(accepted=False), dict(checked=dict(pose=(0.98, 0.1, 0.0)))):
            with self.assertRaises(ValueError):
                slip_events(dict(end=1100), report, track, data, dict(recovered, **bad))

    def test_lab9_uses_only_the_estimated_start_and_one_surveyed_view(self):
        import benchmark_scout as exam

        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", ROS_DOMAIN_ID="46"):
            box = Path(tmp)
            a, b = [0.6, -0.4, 1.0], [-0.5, 0.6, 1.0]
            cmd = exam.short_leg(box, a, b, "key")
            self.assertTrue(Path(cmd[-1]).is_relative_to(box))
            poses = box / "short/logs/poses/SIM_arena"
            self.assertEqual(sorted(p.stem for p in poses.glob("*.json")), ["A_input", "B1_input"])
            for name, pose in (("A", a), ("B1", b)):
                data = json.loads((poses / f"{name}_input.json").read_text())
                self.assertEqual((data["pose"], data["mode"], data["map_sha256"]), (pose, "SIM", "key"))

    def test_lab9_requires_the_correct_three_images_and_arrival_at_b1(self):
        import benchmark_scout as exam

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(exam, "track_margins", return_value=[0.05]),
            patch.object(exam, "world_margin", return_value=0.08),
        ):
            box = Path(tmp)
            file = box / "short/logs/first_leg/SIM_arena/1/attempt.json"
            file.parent.mkdir(parents=True)
            sign = dict(room="B1", marker_id=7, image_stamps_ns=[10, 20, 30])
            log = dict(
                mode="SIM",
                success=True,
                arrivals=[{}],
                chosen="B1",
                signs=[sign],
                localisation={"samples": 35},
            )
            report = dict(policy="b1", expected_ids=[7, 23, 42], expected_room="B1")
            rooms = {"room_1": {"view_pose": [1, 1, 0]}}

            def judge(x, **change):
                file.write_text(json.dumps({**log, **change}))
                result = dict(report)
                exam.evaluate(box, result, [[0, 1, 1, 0], [0.1, x, 1, 0]], None, None, rooms)
                return result["success"]

            self.assertTrue(judge(1.05))
            with self.assertRaises(RuntimeError):
                judge(1.2)
            for change in (dict(marker_id=23), dict(room="B2"), dict(image_stamps_ns=[10, 10, 20])):
                with self.assertRaises(RuntimeError):
                    judge(1, signs=[{**sign, **change}])
            with self.assertRaises(RuntimeError):
                judge(1, arrivals=[])
            with self.assertRaises(RuntimeError):
                judge(1, localisation={"samples": 21, "failure": "slip"})


class CameraStops(unittest.TestCase):
    def setUp(self):
        self.step = 0.01
        self.static = np.zeros((290, 300), dtype=np.int8)
        self.static[[0, -1], :] = 100
        self.static[:, [0, -1]] = 100
        self.static[148:, 82:92] = 100  # a jamb next to B1
        self.cost = np.where(self.static, 254, 0).astype(np.uint8)
        self.points = dict(A=(0.4, 0.4, 0.0))
        for i, x in enumerate([0.6, 1.48, 2.63], 1):
            self.points[f"B{i}"] = (x, 1.50, math.pi / 2)
            self.points[f"P{i}"] = (x, 2.25, math.pi / 2)

    def pick(self, locked=None):
        return view_stops(self.points, self.static, self.cost, [0.0, 0.0, 0.0], self.step, 0.15, locked)

    def test_more_space_without_changing_parking_camera_axis_or_map(self):
        orig = copy.deepcopy(self.points)
        static, live = self.static.copy(), self.cost.copy()
        result, s = self.pick()
        self.assertEqual(orig, self.points)
        self.assertTrue(np.array_equal(self.static, static) and np.array_equal(self.cost, live))
        self.assertLess(result["B1"][1], orig["B1"][1])
        self.assertEqual(result["B1"][::2], orig["B1"][::2])
        self.assertEqual(s["setback_cm"]["B2"], 0)
        self.assertTrue(all(result[k] == orig[k] for k in ("A", *PARKS)))
        self.assertTrue(all(c["image_ratio"] >= 0.87 for c in s["candidates"]["B1"] if c["allowed"]))

    def test_live_obstacle_and_unknown_do_not_become_wall_evidence(self):
        self.cost[174, 60] = 254
        with self.assertRaisesRegex(ValueError, "B1.*挡"):
            self.pick()
        self.cost[174, 60] = 0
        self.static[190, 60] = -1
        with self.assertRaisesRegex(ValueError, "B1.*已知墙"):
            self.pick()
        self.static[190, 60] = 0
        self.cost[116:185, 53:67] = 253
        with self.assertRaisesRegex(ValueError, "B1.*转身"):
            self.pick()

    def test_after_approval_no_silent_switch_of_station_or_order(self):
        points, s = self.pick()
        s["order"] = ["B3", "B2", "B1"]
        s = json.loads(json.dumps(s))
        self.assertEqual(self.pick(s)[0], points)
        x, y, _ = points["B1"]
        self.cost[math.floor(y / self.step), math.floor(x / self.step)] = 253
        self.assertNotEqual(self.pick()[0]["B1"], points["B1"])
        with self.assertRaisesRegex(ValueError, "B1"):
            self.pick(s)
        self.cost[:] = 0
        for bad in (
            dict(s, order=["B1"] * 3),
            dict(s, original={}),
            dict(s, setback_cm=dict(s["setback_cm"], B1=-12)),
        ):
            with self.assertRaises(ValueError):
                self.pick(bad)

    def test_exit_from_all_three_rooms_required_not_just_the_easiest(self):
        points, s = self.pick()

        def route(a, b):
            if a == "B3" and b == "P2":
                return dict(path=[])
            return dict(path=[points[a][:2], points[b][:2]])

        edges = tour(points, 1.0, route, s)
        self.assertEqual(len(s["tours"]), 6)
        self.assertEqual(len(edges), 6)
        self.assertNotEqual(s["order"][-1], "B3")
        self.assertEqual({v for _, v in edges[-3:]}, set(PARKS))
        self.assertEqual(sum("B3-P2" in it["blocked"] for it in s["tours"]), 2)
        self.assertIn("转身余量", describe(s)[1])
        locked = copy.deepcopy(s)
        locked["order"] = list(BOARDS)
        self.assertEqual(tour(points, 1.0, route, s, locked), itinerary(BOARDS))
        self.assertTrue(s["tours"][0]["blocked"])

    def test_fixed_order_keeps_unreachable_exit_instead_of_switching(self):
        points, s = self.pick()

        def route(a, b):
            return dict(path=[] if (a, b) == ("B3", "P2") else [(1, 0), (1, 1)])

        self.assertEqual(tour(points, 0.02, route, s, ordered=True), itinerary(BOARDS))
        self.assertEqual(s["tours"][0]["blocked"], ["B3-P2"])
        self.assertEqual(len(s["tours"]), 1)
        with self.assertRaisesRegex(ValueError, "顺序要求"):
            tour(points, 0.02, route, {}, locked=s)
        s["order"].reverse()
        with self.assertRaisesRegex(ValueError, "顺序要求"):
            tour(points, 0.02, route, {}, locked=s, ordered=True)

    def test_no_fruit_key_and_no_mutation_of_the_goal_table(self):
        points, s = self.pick()
        s["order"] = ["B3", "B2", "B1"]
        g = {"room_" + p[1]: points[p] for p in PARKS}
        node = SimpleNamespace(field=SimpleNamespace(data={}), goal_poses=g)
        report = dict(points=points, scout=s, reachable=True, ready=False)
        with self.assertRaises(RuntimeError):
            activate(node, report)
        self.assertFalse(hasattr(node, "view_poses"))
        activate(node, dict(report, ready=True))
        self.assertIs(node.goal_poses, g)
        self.assertEqual(node.visit_order, ["room_3", "room_2", "room_1"])
        self.assertEqual(node.view_poses["room_2"], points["B2"])
