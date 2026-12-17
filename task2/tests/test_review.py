"""Offline audit, correction and map checks. No active ROS nodes required."""

from dataclasses import replace
from pathlib import Path
import csv
import errno
import os
import xml.etree.ElementTree as ET
from unittest.mock import Mock, patch
import json
import math
import tempfile
import unittest

from exercises.supplied.grid import Grid, planar_origin
from scripts.compare_swaps import crossing_events, group_rows, read_run, report, scene_for, trace
from scripts.compare_swaps import relay_timing
from scripts.inspect_arena import POSES, REFERENCE, inspect, nearest
from scripts.passing import short_correction
from scripts.passing_plan import LAB, cleared_map, map_data
from scripts.swap_record import Trial
from scripts.benchmark_swap import read_log
from scripts.sim_faults import traction_test


class ReleaseAuditTests(unittest.TestCase):
    def test_relay_waits_and_replay_use_confirmed_order_with_holds(self):
        cert = dict(needs={"A": [0, 0, 2], "B": [0, 2, 2]})
        events = [
            (0., "B", "delay", "6 s before step 1"),
            (0., "A", "move", "1 after B 0"),
            (4., "A", "arrived", "1"),
            (4., "A", "move", "2 after B 0"),
            (6., "B", "move", "1 after A 1"),
            (8., "B", "arrived", "1"),
            (8., "B", "wait", "2 needs A 2"),
            (9., "A", "arrived", "2"),
            (9., "B", "hold_done", "2"),
            (9., "B", "move", "3 after A 2"),
            (9., "A", "move", "3 after B 2"),
            (11., "B", "arrived", "3"),
            (12., "A", "arrived", "3"),
        ]
        self.assertEqual(relay_timing(events, cert, True), dict(
            wait_A_s=0., wait_B_s=1., early_legs=1, max_lead_s=4.,
            sync_replay_s=16., progress_replay_s=12., release_opportunity_s=4.))
        with self.assertRaisesRegex(ValueError, "Unconfirmed"):
            relay_timing(events, dict(needs={"A": [0, 1, 2], "B": [0, 2, 2]}), True)
        with self.assertRaisesRegex(ValueError, "Missing"):
            relay_timing(events[:-1], cert, True)
        self.assertIsNone(relay_timing(events[:-1], cert, False)["release_opportunity_s"])
        self.assertIsNone(relay_timing(events, None, True)["early_legs"])

    def test_separate_wait_from_injected_delay_and_from_makespan(self):
        cert = dict(needs={"A": [0, 1], "B": [0, 1]})
        events = [
            (0., "A", "move", "1 after B 0"), (0., "B", "move", "1 after A 0"),
            (3., "B", "arrived", "1"), (3., "B", "wait", "2 needs A 1"),
            (6., "A", "arrived", "1"), (6., "B", "delay", "2 s before step 2"),
            (6., "A", "move", "2 after B 1"), (8., "B", "move", "2 after A 1"),
            (11., "A", "arrived", "2"), (12., "B", "arrived", "2"),
        ]
        timing = relay_timing(events, cert, True)
        self.assertEqual((timing["wait_B_s"], timing["early_legs"]), (3, 0))
        self.assertEqual(timing["sync_replay_s"], 12.)
        self.assertEqual(timing["release_opportunity_s"], 0.)
        with self.assertRaisesRegex(ValueError, "Out-of-order"):
            relay_timing(events[:-1] + [(2., "B", "arrived", "2")], cert, True)

    def test_delivery_order_not_tie_broken_by_time(self):
        emit = [30.1,"A","exit",""]
        drop = [30.1,"pair","inject",""]
        post = [30.2,"pair","restored",""]
        self.assertTrue(crossing_events("wifi", [drop,emit])["exit_during_loss"])
        self.assertFalse(crossing_events("blackout", [emit,drop])["exit_during_loss"])
        self.assertFalse(crossing_events("wifi", [drop,post,emit])["exit_during_loss"])
        self.assertIsNone(crossing_events("wifi", [])["exit_during_loss"])
        self.assertIsNone(crossing_events("slip", [drop])["exit_during_loss"])

    def test_time_to_confirm_restarts_if_a_proposal_is_withdrawn(self):
        actions = [[t, "pair", e, ""] for t,e in [(1,"propose"),(2,"withdraw"),(5,"propose"),(5.3,"confirm")]]
        self.assertAlmostEqual(crossing_events("", actions)["confirm_delay_s"],.3)

    def test_timed_odom_fault_preserves_pre_window_feedback(self):
        from scripts.sim_faults import SimFault
        clock = [30.1]
        trail = Mock(start_ns=1,end_ns=None,info={"mode":"SIM","details":{"fault_at_s":30.2}})
        trail.seconds.side_effect = lambda t: clock[0]
        node = Mock(using_sim_time=True, trial=trail)
        with patch.dict(os.environ,ROS_LOCALHOST_ONLY="1"):
            fault = SimFault(node,"wifi")
        self.assertTrue(fault.odometry("B", None))
        clock[0] = 30.2
        self.assertFalse(fault.odometry("B", None))
        self.assertTrue(fault.odometry("A", None))
        clock[0] = 31.5
        self.assertTrue(fault.odometry("B", None))
        self.assertEqual([c.args[1] for c in node.event.call_args_list],["inject","restored"])


class DeliveryTests(unittest.TestCase):
    def test_stationary_odom_angle_across_wrap_and_translation(self):
        import math
        from scripts.check_link import heading_change
        a, b = (0, 0, math.radians(179)), (.003, 0, math.radians(-179))
        self.assertAlmostEqual(heading_change([a, b]), 2.)
        self.assertIsNone(heading_change([a]))
        self.assertIsNone(heading_change([a, (.02, 0, 0), b]))
        self.assertIsNone(heading_change([a, (0, 0, math.nan)]))

    def test_old_samples_explained_even_when_the_rate_looks_good(self):
        from scripts.check_link import Window, issue
        w = Window()
        for i in range(1,51):
            stamp = i * 20_000_000
            w.add(stamp, .02*i, stamp + (510_000_000 if i==30 else 0))
        r = w.summary("tb_a","odom",0.,1.)
        self.assertEqual(r["status"], "CHECK")
        self.assertIn("0.510", issue(r))
        self.assertNotIn("间隔", issue(r))
        self.assertIn("不足", issue(Window().summary("tb_a","odom",0.,1.)))

    def test_timestamp_pause_is_not_a_stream(self):
        from scripts.check_link import Window
        w = Window()
        self.assertEqual(w.summary("tb_a", "scan", 0., 1.)["status"], "CHECK")
        for i in range(11):
            w.add(1, .1*i, 1)
        result = w.summary("tb_a", "scan", 0., 1.)
        self.assertEqual((result["status"], result["samples"], result["nonadvancing"]), ("CHECK",1,10))
        self.assertEqual(result["max_gap_s"], 1.)

    def test_receipt_clock_and_future_dated_amcl(self):
        from scripts.check_link import Window, issue
        w = Window()
        for i in range(1,11):
            w.add(i*100000000, i*.1, i*100000000-1000000000)
        self.assertEqual(w.summary("tb_a","map_tf",0.,1.)["status"], "OK")
        self.assertEqual(w.summary("tb_a","drive_tf",0.,1.)["status"], "CHECK")
        self.assertEqual(issue(w.summary("tb_a","map_tf",0.,1.)), "")
        self.assertIn("超前", issue(w.summary("tb_a","drive_tf",0.,1.)))
        self.assertEqual(w.summary("tb_a","map_tf",0.,2.)["status"], "CHECK")


class GripComparisonTests(unittest.TestCase):
    def test_no_interpolated_or_misaligned_evidence(self):
        from scripts.compare_grip import aligned_b
        poses = [[0, 0, 0, 3, 4], [.1, 0, 0, 33, 34], [.2, 0, 0, 3, 5]]
        model = [[0, 0, 0, 3, 4], [.15, 0, 0, 9, 2], [.2, 0, 0, 3, 4.25]]
        result = aligned_b(poses, model)
        self.assertEqual([p["t_s"] for p in result], [0, .2])
        self.assertEqual(result[1]["tf_gazebo_m"], .75)
        self.assertEqual(result[1]["tf_net_m"], 1.)
        self.assertEqual(result[1]["gazebo_net_m"], .25)
        self.assertEqual(aligned_b([], model), [])

    def test_separate_thresholds_and_preserve_startup_failures(self):
        from scripts.compare_grip import summaries
        row = dict(cap_mps=.12, mu_B=.015, scan_yaw_rad=None, success=False, status="aborted",
                   abort_s=3.6, pair_trigger=False, still_s=4., peak_gap_m=.2)
        rows = [row, dict(row, status="startup", abort_s=None, still_s=None, peak_gap_m=None),
                dict(row, scan_yaw_rad=.09, abort_s=1.2, still_s=1.6, pair_trigger=True)]
        first, second = summaries(rows)
        self.assertEqual((first["attempts"], first["early_failure"], first["aborted"]), (2, 1, 1))
        self.assertEqual(first["median_abort_s"], 3.6)
        self.assertEqual(second["pair_triggers"], 1)
        self.assertEqual(second["completed"], 0)


class IsolationTests(unittest.TestCase):
    @patch("scripts.benchmark_swap.time.sleep")
    def test_transient_windows_drive_read(self, pause):
        p = Mock()
        p.read_text.side_effect = [OSError(errno.ENODATA, "transient"), "ready"]
        self.assertEqual(read_log(p), "ready")
        pause.assert_called_once_with(.1)
        p.read_text.side_effect = OSError(errno.EACCES, "other")
        with self.assertRaises(PermissionError):
            read_log(p)
        p.read_text.side_effect = OSError(errno.ENODATA, "permanent")
        with self.assertRaises(OSError):
            read_log(p)
        self.assertEqual(pause.call_count, 5)

    @patch.dict(os.environ, LAB8_WHEEL_MU="0.015", ROS_LOCALHOST_ONLY="1", USE_SIM_TIME="true")
    def test_contact_change_is_local_to_both_drive_wheels_on_b(self):
        parts = "".join(f'<link name="wheel_{side}_link"><collision><surface><friction>'
                        '<ode><mu>1</mu><mu2>1</mu2><slip1>0</slip1></ode>'
                        '</friction></surface></collision></link>' for side in ("left", "right"))
        model = ET.fromstring("<sdf><model>" + parts + "</model></sdf>")
        traction_test(model, "tb_lab8_a")
        self.assertEqual([v.text for v in model.findall(".//mu")], ["1", "1"])
        traction_test(model, "tb_lab8_b")
        for tag in ("mu", "mu2"):
            self.assertEqual([v.text for v in model.findall(".//"+tag)], ["0.015"]*2)
        self.assertEqual([v.text for v in model.findall(".//slip1")], ["0"]*2)
        for key, value in (("USE_SIM_TIME","false"), ("ROS_LOCALHOST_ONLY","0"), ("LAB8_WHEEL_MU","nan")):
            with patch.dict(os.environ, {key:value}), self.assertRaises(ValueError):
                traction_test(model, "tb_lab8_b")
        with self.assertRaisesRegex(ValueError, "Missing"):
            traction_test(ET.fromstring("<sdf/>"), "tb_lab8_b")


def room():
    return Grid(32, 20, (0,)*640, .05, planar_origin(), "map", True)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.positions = dict(A=(.5, .41), B=(1.35, .38))
        self.goals = dict(A=(.57, .41), B=(1.35, .38))
        self.grid = room()

    def suggestion(self, moving=("A",)):
        return short_correction(self.grid, self.positions, self.goals, moving, .213)

    def test_single_small_miss(self):
        key, correction = self.suggestion()
        self.assertEqual(key, "A")
        self.assertEqual(correction, (self.positions["A"], self.goals["A"]))

    def test_no_extra_action_when_near_or_too_far_or_not_moving(self):
        self.assertIsNone(self.suggestion(("B",)))
        for x in (.52, .70, math.nan):
            self.goals["A"] = (x, .41)
            self.assertIsNone(self.suggestion())

    def test_close_peer_or_multiple_misses(self):
        self.goals["B"] = (.95, .4)
        self.assertIsNone(self.suggestion(("A", "B")))
        self.positions["B"] = self.goals["B"]
        self.assertIsNone(self.suggestion())

    def test_blocked_shortcut(self):
        costs = list(self.grid.costs)
        costs[11+8*32] = 253
        self.grid = replace(self.grid, costs=tuple(costs))
        self.assertIsNone(self.suggestion())


class ReachTests(unittest.TestCase):
    def test_reference_is_not_a_dispatch_plan(self):
        path = LAB / "maps/physical_arena.yaml"
        raw, checksum = map_data(path)
        self.assertEqual(checksum, REFERENCE)
        result, groups = inspect(raw, cleared_map(path)[0], POSES)
        self.assertTrue(result["poses"]["S2"]["raw_free"])
        self.assertFalse(result["poses"]["S2"]["prepared_free"])
        self.assertLess(result["poses"]["S2"]["nearest"]["distance_m"], result["radius_m"])
        self.assertFalse(result["reachable_from_S1"]["B1"])
        self.assertGreater(len(groups), 1)

    def test_landmarks_only_apply_to_one_map(self):
        from scripts.inspect_arena import reference_checks
        raw, checksum = map_data(LAB / "maps/physical_arena.yaml")
        with self.assertRaises(ValueError):
            reference_checks(raw, "unverified")
        review = reference_checks(raw, checksum)
        self.assertAlmostEqual(review["door_landmarks"]["S1"]["span_m"], .45)
        self.assertAlmostEqual(review["door_landmarks"]["S2"]["span_m"], .35)
        self.assertFalse(review["optimistic_disc_S1_B1"])
        self.assertGreater(review["fixed_yaw_axis_gap_m"]["S2"], 0.)
        self.assertLess(review["fixed_yaw_axis_gap_m"]["S2"], .004)
        self.assertLess(review["fixed_yaw_axis_gap_m"]["B3"], 0.)

    def test_exact_square_can_touch_when_rotated(self):
        from scripts.inspect_arena import square_gap
        g = room()
        cells = list(g.costs)
        cells[14+10*g.width] = 254
        g = replace(g, costs=tuple(cells))
        self.assertAlmostEqual(square_gap(g, (.5, .525), 0., .15), .05)
        self.assertLess(square_gap(g, (.5, .525), math.pi/4, .15), 0.)

    def test_measurement_circles_do_not_export_or_authorise_a_route(self):
        from scripts.inspect_arena import pinch_points
        raw = room()
        first,second = (.25,.5),(1.2,.5)
        closed = replace(raw,costs=tuple(255 if i%32==14 else 0 for i in range(640)))
        self.assertEqual(pinch_points(closed,closed,first,second,.2)["reason"],"raw")
        self.assertEqual(pinch_points(closed,closed,(.725,.5),second,.2)["reason"],"endpoint")
        result,_=inspect(raw,closed,dict(S1=first,S2=second))
        self.assertFalse(result["reachable_from_S1"]["S2"])
        report=result["remeasure"]
        self.assertTrue(report["diagnostic_only"])
        self.assertTrue(report["optimistic_disc"])
        self.assertNotIn("path",report)
        self.assertEqual(len(report["areas"]),1)
        self.assertEqual(report["areas"][0]["zone"],"passage")
        self.assertAlmostEqual(report["areas"][0]["xy"][0],.725)
        self.assertNotIn("remeasure",inspect(raw,raw,dict(S1=first,S2=second))[0])

    def test_generous_disc_check_blocks_a_full_unknown_wall(self):
        from scripts.inspect_arena import optimistic_link
        g = room()
        a, b = (.25, .5), (1.2, .5)
        self.assertTrue(optimistic_link(g, a, b, .2))
        g = replace(g, costs=tuple(255 if i % 32==14 else 0 for i in range(640)))
        self.assertFalse(optimistic_link(g, a, b, .2))

    def test_unknown_cell_is_closed(self):
        g = room()
        cells = list(g.costs)
        cells[10+10*g.width] = 255
        m = nearest(replace(g, costs=tuple(cells)), (.48, .53))
        self.assertEqual(m["kind"], "unknown")
        self.assertAlmostEqual(m["distance_m"], .02)


class GeometryReviewTests(unittest.TestCase):
    def test_midstep_crossing_and_clock_alignment(self):
        from scripts.compare_swaps import diagnostics
        segment = [[0., -1., 0., 1., 0., 2.], [.2, 1., 0., -1., 0., 2.]]
        estimates = [[0., -.88, 0., 1., 0., 1.88], [.25, 2., 0., -1., 0., 3.]]
        result = diagnostics(segment, estimates, [(1.2, .1, 2., 2.)], [])
        self.assertEqual(result["linear_min_m"], 0.)
        self.assertAlmostEqual(result["nearest_wall_centre_m"], math.hypot(.2,.1))
        self.assertEqual(result["matched_pose_pairs"], 1)
        self.assertAlmostEqual(result["max_pose_difference_m"], .12)
        self.assertIsNone(result["cancel_to_still_s"])

    def test_gaps_are_not_bridged(self):
        from scripts.compare_swaps import diagnostics
        segment = [[0., -1., 0., 1., 0., 2.], [.6, 1., 0., -1., 0., 2.]]
        actions = [(1,"A","wait",""), (3,"pair","release",""),
                   (5,"pair","abort",""), (5.2,"pair","stop_observed","")]
        result = diagnostics(segment, [], [], actions)
        self.assertEqual(result["linear_min_m"], 2.)
        self.assertEqual(result["wait_A_to_release_s"], 2.)
        self.assertAlmostEqual(result["cancel_to_still_s"], .2)
        self.assertIsNone(result["max_pose_difference_m"])


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.scene = scene_for(LAB/"maps/arena.yaml", "SIM")
        self.cfg = dict(mode="SIM", strategy="adaptive", delay_s=0, step=0, cap=.25,
                        trial_no=1, fault="")
        self.folder = self.root/"synthetic"
        start = dict(A=(-2., -.5), B=(-1., -.5))
        end = dict(A=(-2., -.3), B=(-1., -.3))
        trial = Trial(self.folder, mode="SIM", strategy="adaptive",
                      robots=dict(A="tb_mock_a", B="tb_mock_b"), minimum_m=.424,
                      paths={k: [start[k], end[k]] for k in start},
                      details=dict(map_sha256=self.scene["checksum"], delay_s=0, observe_sim=True,
                                   controller_mps=dict(A=.25, B=.25)))
        trial.start_ns = 10_000_000
        for name in ("tf", "gazebo"):
            trial.sample(trial.start_ns, start, source=name)
            trial.sample(trial.start_ns+300_000_000, end, source=name)
        self.assertTrue(trial.finish(trial.start_ns+300_000_000, True, ""))

    def test_recompute_and_count_missing(self):
        r = read_run("trial", self.folder, self.cfg, self.scene)
        missing = read_run("empty", self.root / "absent", self.cfg, self.scene)
        self.assertAlmostEqual(r["row"]["min_m"], 1.)
        self.assertAlmostEqual(r["row"]["path_A_m"], .2)
        row, = group_rows([r, missing])
        self.assertEqual((row["attempts"], row["started"], row["completed"]), (2, 1, 1))
        self.assertEqual(row["success_rate"], .5)
        self.assertEqual(row["median_s"], .3)

    def test_different_survey_methods_do_not_share_one_success_rate(self):
        solo = read_run("solo", self.folder, self.cfg, self.scene)
        summary = self.folder / "summary.json"
        content = json.loads(summary.read_text())
        content["details"]["both_maps"] = True
        summary.write_text(json.dumps(content))
        pair = read_run("pair", self.folder, self.cfg, self.scene)
        rows = group_rows([solo, pair])
        self.assertEqual({r["both_maps"]: r["attempts"] for r in rows}, {False: 1, True: 1})

    def test_disagreement_or_wrong_map_rejected(self):
        with self.assertRaisesRegex(ValueError, "map mismatch"):
            read_run("wrong", self.folder, self.cfg, dict(self.scene, checksum="x"))
        with self.assertRaisesRegex(ValueError, "declared treatment"):
            read_run("wrong", self.folder, dict(self.cfg, mode="REAL"), self.scene)
        summary = self.folder/"summary.json"
        content = json.loads(summary.read_text())
        content["gazebo"]["min_m"] = .45
        summary.write_text(json.dumps(content))
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            read_run("wrong", self.folder, self.cfg, self.scene)

    def test_grip_does_not_enter_unmodified_results(self):
        prefix = self.root / "altered"
        prefix.mkdir()
        settings = dict(repeats=1, strategies=["adaptive"], delay=0, wheel_mu=.015)
        (prefix / "manifest.json").write_text(json.dumps(dict(settings=settings)))
        with self.assertRaisesRegex(ValueError, "separate report"):
            report([self.folder, prefix], self.root/"mixed", plots=False)
        with self.assertRaisesRegex(ValueError, "declared treatment"):
            read_run("wrong", self.folder, dict(self.cfg, wheel_mu=.015), self.scene)

    def test_csv_distance_corruption(self):
        file = self.folder/"gazebo.csv"
        with file.open() as f:
            rows = list(csv.reader(f))
        rows[1][5] = "3.00"
        with file.open("w", newline="") as f:
            csv.writer(f).writerows(rows)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            trace(file, self.scene)

    def test_no_double_counting_and_portable_html(self):
        out = self.root / "review"
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            report([self.folder, self.folder], out, plots=False)
        report([self.folder], out, plots=False)
        self.assertIn("两辆车", (out/"index.html").read_text(encoding="utf-8"))
        self.assertNotIn("/*__TRIALS__*/", (out/"index.html").read_text(encoding="utf-8"))
        with self.assertRaises(FileExistsError):
            report([self.folder], out, plots=False)
