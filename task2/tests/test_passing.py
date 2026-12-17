"""Run as part of TEST_CLEARANCE=1 make check. All data are local fixtures."""

import json
import math
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from exercises.supplied.grid import Grid, planar_origin
from scripts.feedback import MotionWatch, Stationary, WallFit
from scripts.passing import (
    KEYS, PEER, Crossing, Gate, clear_line, distance_to, find_routes, later_stop_lines,
    length, poly_gap, required_gap, subdivide, swept_gap, validate_routes,
)
from scripts.passing_plan import (
    DEFAULT_CASE, DEFAULT_MAP, NAMES, build_plan, check_registration, cleared_map,
    map_data, plan_from_survey, read_cbs, read_plan, sim_endpoints,
)
from scripts.schedule_io import footprint_radius
from scripts.swap_record import Trial

RADIUS = footprint_radius()


def corridor(pocket=True):
    """Synthetic grid after footprint preparation. Only the middle widens."""
    w, h = 64, 44
    g = Grid(w, h, tuple(0 if 20 <= y <= 24 or (pocket and 20 <= x <= 44 and 9 <= y <= 34)
                         else 254 for y in range(h) for x in range(w)),
             .05, planar_origin(), "map", True)
    s = {"A": g.cell_to_map((3, 22)), "B": g.cell_to_map((59, 22))}
    return g, s, {k: s[PEER[k]] for k in KEYS}


class PassingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid, cls.s, cls.g = corridor()
        cls.routes = find_routes(cls.grid, cls.s, cls.g, RADIUS)

    def test_corner_not_a_free_shortcut(self):
        m = Grid(2, 2, (0, 254, 0, 0), 1., planar_origin(), "map", True)
        self.assertFalse(clear_line(m, (.5, .5), (1.5, 1.5)))
        self.assertFalse(clear_line(m, (1.5, 1.5), (.5, .5)))
        self.assertTrue(clear_line(m, (.5, .5), (.5, 1.5)))

    def test_no_passing_in_single_lane(self):
        with self.assertRaisesRegex(ValueError, "No certified"):
            find_routes(*corridor(False), RADIUS)

    def test_disconnected_or_obstructed_endpoint(self):
        grid = self.grid
        costs = list(grid.costs)
        costs[22 * grid.width + 3] = 255
        with self.assertRaisesRegex(ValueError, "blocked"):
            find_routes(replace(grid, costs=tuple(costs)), self.s, self.g, RADIUS)
        costs = list(grid.costs)
        for y in range(grid.height):
            costs[y * grid.width + 29] = 254
        with self.assertRaisesRegex(ValueError, "disconnected"):
            find_routes(replace(grid, costs=tuple(costs)), self.s, self.g, RADIUS)

    def test_both_assignments_keep_distance_at_arbitrary_progress(self):
        for paths in (self.routes, later_stop_lines(self.routes, RADIUS)):
            d = validate_routes(self.grid, paths, self.s, self.g, RADIUS)
            self.assertGreaterEqual(d, required_gap(RADIUS))
            for k in KEYS:
                self.assertAlmostEqual(sum(map(length, paths[k])), sum(map(length, self.routes[k])))
                gate = Gate.build(paths, k, RADIUS)
                # The whole remaining *continuous* peer path, not just its next cell.
                if len(gate.after) > 1:
                    self.assertGreaterEqual(poly_gap(gate.after, gate.outgoing), gate.gap)
                self.assertFalse(gate.peer_clear(self.s[PEER[k]]))
                for pos in subdivide(paths[PEER[k]][0], .02):
                    if gate.peer_clear(pos):
                        self.assertGreaterEqual(distance_to(pos, gate.outgoing), gate.gap)

    def test_delayed_robot_does_not_unlock_by_timeout(self):
        cross = Crossing(self.routes, RADIUS)
        pos = {"A": self.routes["A"][0][-1], "B": self.s["B"]}
        for stage in ("start", "delay", "entry"):
            self.assertFalse(cross.permit(pos, {"A": "wait", "B": stage}))
        pos["B"] = self.routes["B"][0][-1]
        self.assertTrue(cross.permit(pos, dict.fromkeys(KEYS, "wait")))
        self.assertTrue(cross.permit(self.g, dict.fromkeys(KEYS, "parked")))

    def test_early_grant_and_control_group(self):
        pos = {k: self.routes[k][0][-1] for k in KEYS}
        arriving = dict.fromkeys(KEYS, "entry")
        self.assertTrue(Crossing(self.routes, RADIUS).permit(pos, arriving))
        self.assertFalse(Crossing(self.routes, RADIUS, barrier=True).permit(pos, arriving))

    def test_release_requires_post_proposal_evidence_from_both(self):
        positions = {k: self.routes[k][0][-1] for k in KEYS}
        waiting = dict.fromkeys(KEYS, "wait")
        for index in range(6):
            crossing = Crossing(self.routes, RADIUS, confirm=True)
            samples = {k: [95, 98, 99] for k in KEYS}
            self.assertFalse(crossing.permit(positions, waiting, now_ns=100, samples=samples))
            samples = {k: [115, 120, 125] for k in KEYS}
            for invalid in [94, 100, 151]:
                samples[KEYS[index//3]][index%3] = invalid
                self.assertFalse(crossing.permit(positions, waiting, now_ns=150, samples=samples))
            samples[KEYS[index//3]][index%3] = 105
            self.assertTrue(crossing.permit(positions, waiting, now_ns=150, samples=samples))

    def test_new_data_can_arrive_between_sim_clock_ticks(self):
        c = Crossing(self.routes, RADIUS, confirm=True)
        p = {k: self.routes[k][0][-1] for k in KEYS}
        waiting = dict.fromkeys(KEYS, "wait")
        def grant(clock, a, b):
            return c.permit(p, waiting, now_ns=clock, samples={"A": a, "B": b})
        # B's odometry already led the clock at the moment of proposal.
        self.assertFalse(grant(100, (95, 98, 99), (97, 113, 99)))
        self.assertFalse(grant(110, (111, 112, 113), (114, 113, 112)))
        self.assertFalse(grant(120, (121, 122, 123), (117, 113, 127)))
        self.assertFalse(grant(130, (131, 132, 133), (138, 139, 127)))
        self.assertTrue(grant(140, (141, 142, 143), (145, 146, 147)))
        self.assertEqual(c.proofs, {"A": [111,112,113], "B": [114,139,112]})

    def test_no_progress_or_backwards_clock_cannot_open_the_gate(self):
        c = Crossing(self.routes, RADIUS, confirm=True)
        p = {k: self.routes[k][0][-1] for k in KEYS}
        state = dict.fromkeys(KEYS, "wait")
        same = dict.fromkeys(KEYS, (101, 102, 103))
        for now in (100,120,220,99,1000):
            self.assertFalse(c.permit(p,state,now_ns=now,samples=same))
        self.assertEqual(c.proposed_ns,1000)
        c.withdraw()
        self.assertFalse(c.proofs)
        self.assertFalse(c.floor)

    def test_contact_is_withdrawn_when_b_leaves_the_bay(self):
        c = Crossing(self.routes, RADIUS, barrier=True, confirm=True)
        p = {k: self.routes[k][0][-1] for k in KEYS}
        waiting = dict.fromkeys(KEYS, "wait")
        stamps = dict.fromkeys(KEYS, (50, 60, 70))
        self.assertFalse(c.permit(p, waiting, now_ns=90, samples=stamps))
        self.assertEqual(c.proposed_ns, 90)
        self.assertFalse(c.permit(p, dict(waiting, B="entry"), now_ns=95, samples=stamps))
        self.assertIsNone(c.proposed_ns)
        stamps = dict.fromkeys(KEYS, (100, 150, 180))
        self.assertFalse(c.permit(p, waiting, now_ns=200, samples=stamps))
        self.assertEqual(c.proposed_ns, 200)

    def test_moving_from_a_hold_or_leaving_path_aborts(self):
        cross = Crossing(self.routes, RADIUS)
        for pos, state, reason in (
            ({"A": (1., 1.), "B": (1., 1.)}, "entry", "reserve"),
            ({"A": (1., 3.), "B": self.s["B"]}, "entry", "outside"),
            ({"A": (1., 3.), "B": self.s["B"]}, "wait", "moved away"),
        ):
            with self.assertRaisesRegex(RuntimeError, reason):
                cross.check(pos, dict.fromkeys(KEYS, state))

    def test_intersection_between_vertices_fails(self):
        self.assertEqual(poly_gap([(0., 0.), (1., 1.)], [(0., 1.), (1., 0.)]), 0.)
        paths = {k: ([self.s[k], (1.55, 1.1)], [(1.55, 1.1), self.g[k]]) for k in KEYS}
        with self.assertRaisesRegex(ValueError, "too close"):
            validate_routes(self.grid, paths, self.s, self.g, RADIUS)

    def test_regress_map_frame_and_radius(self):
        with self.assertRaises(ValueError):
            check_registration(replace(self.grid, frame_id="odom"), self.grid)
        with self.assertRaises(ValueError):
            required_gap(float("nan"))


class PhysicalStopTests(unittest.TestCase):
    def test_requires_consistent_new_odometry(self):
        s = Stationary()
        for t in (10, 20, 20, 40, 5, 140):
            s.update(t*1000000, .01, .01)
            self.assertFalse(s.confirmed())
        s.update(160000000, 0., .03)
        self.assertTrue(s.confirmed())
        s.update(166000000, .01, .09)
        self.assertFalse(s.confirmed())
        s.update(200000000, 0., 0.)
        s.update(520000000, 0., 0.)
        self.assertFalse(s.confirmed())
        s.update(675000000, .015, .0)
        self.assertTrue(s.confirmed())
        for v in (.1, float("nan")):
            s.update(s.last+10000000, v, 0.)
            self.assertFalse(s.confirmed())


class PlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid, cls.digest = cleared_map(DEFAULT_MAP)
        cls.s, cls.g = sim_endpoints(DEFAULT_MAP, DEFAULT_CASE)
        cls.plan = build_plan(cls.grid, cls.digest, cls.s, cls.g, NAMES, "SIM",
                              {"A": math.pi/2, "B": -math.pi/2})

    def test_roundtrip_and_reject_changed_mode_map_path(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "sim.json"
            p.write_text(json.dumps(self.plan))
            self.assertAlmostEqual(swept_gap(read_plan(p, DEFAULT_MAP)), self.plan["swept_m"])
            for changes in ({"map_sha256": "different"}, {"mode": "REAL"},
                            {"robots": {"A": "tb_other", "B": "tb_else"}}, {"radius_m": 0.},
                            {"swept_m": 9.0}, {"resolution": 0.07}):
                p.write_text(json.dumps({**self.plan, **changes}))
                with self.assertRaises(ValueError):
                    read_plan(p, DEFAULT_MAP)
            plan = json.loads(json.dumps(self.plan))
            plan["routes"]["A"][0][0] = [1000., 1000.]
            p.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):
                read_plan(p, DEFAULT_MAP)

    def test_real_cbs_requires_survey_map_robot_order_swap_and_legal_moves(self):
        for method in ("joint","cbs","relay"):
            with self.subTest(planner=method):
                self.assert_survey_schedule(method)

    def assert_survey_schedule(self, method):
        # Completely synthetic geometry and robot records, no ROS nodes.
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, ROS_DOMAIN_ID="11"):
            root=Path(root)
            m, s, p = root/"test.yaml", root/"places.yaml", root/"plan.json"
            m.write_text(json.dumps(dict(origin=[0,0,0],resolution=.30,image="test.pgm",
                                         mode="trinary",negate=0,free_thresh=.2,occupied_thresh=.65)))
            (root/"test.pgm").write_bytes(b"P5\n20 20\n255\n" + bytes([254])*400)
            robots = {"A": "tb_one", "B": "tb_two"}
            for factor in (1, 2):
                grid, _ = cleared_map(m, factor)
                a, b = (2, 4), (7, 4)
                start = {"tb_one":a, "tb_two":b}
                goal = {"tb_two":a, "tb_one":b}
                point = grid.cell_to_map
                s.write_text(json.dumps({"S1": point(a),"S2": point(b)}))
                plan = plan_from_survey(nav2_cost_map=grid.as_costmap(), starts=start, goals=goal,
                    start_xy={k:point(v) for k,v in start.items()}, goal_xy={k:point(v) for k,v in goal.items()},
                    map_file=m, swap_file=s, names=list(robots.values()), yaws={}, native_cbs=True,
                    factor=factor, radius=RADIUS, max_expansions=500, method=method)
                self.assertIsNotNone(plan)
                self.assertEqual(plan["planner"],method)
                p.write_text(json.dumps(plan))
                self.assertAlmostEqual(read_cbs(p, m, robots, s)[1], factor*.30)
                if method == "relay":
                    wrong = json.loads(json.dumps(plan))
                    wrong["relay"]["needs"]["A"][-1] += 1
                    p.write_text(json.dumps(wrong))
                    with self.assertRaisesRegex(ValueError,"release rules"):
                        read_cbs(p,m,robots,s)
                    p.write_text(json.dumps(plan))
                with patch.dict(os.environ, ROS_DOMAIN_ID="13"), self.assertRaises(ValueError):
                    read_cbs(p, m, robots, s)
                with self.assertRaises(ValueError):
                    read_cbs(p, m, {"A":"tb_two","B":"tb_one"}, s)
                s.write_text(json.dumps({"S1":point(a), "S2":point((7,5))}))
                with self.assertRaises(ValueError):
                    read_cbs(p, m, robots, s)
                s.write_text(json.dumps({"S1":point(a), "S2":point(b)}))
                for change in (dict(planner="typo"),dict(map_sha256="other"),dict(cell_size_m=.24),dict(mask=[]),
                               dict(mask=["#"*grid.width]*grid.height)):
                    p.write_text(json.dumps({**plan, **change}))
                    with self.assertRaises(ValueError):
                        read_cbs(p, m, robots, s)
                broken=json.loads(json.dumps(plan))
                broken["paths_m"]["tb_one"][1][1] += .002
                p.write_text(json.dumps(broken))
                with self.assertRaises(ValueError):
                    read_cbs(p, m, robots, s)

    def test_simulated_survey_with_named_instances_and_approved_coordinates(self):
        # Synthetic inputs on the teaching map. No network, no physical motion.
        robots = {"A": "tb_one", "B": "tb_two"}
        starts = {robots[k]: p for k, p in self.s.items()}
        goals = {robots[k]: p for k, p in self.g.items()}
        cell = self.grid.map_to_cell
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, ROS_DOMAIN_ID="11"):
            swap, output = Path(temp) / "swap.yaml", Path(temp) / "paths.json"
            swap.write_text(json.dumps({"S1": self.s["A"], "S2": self.s["B"]}))
            result = plan_from_survey(
                nav2_cost_map=self.grid.as_costmap(),
                starts={k: cell(p) for k, p in starts.items()}, goals={k: cell(p) for k, p in goals.items()},
                start_xy=starts, goal_xy=goals, map_file=DEFAULT_MAP,
                swap_file=swap, names=list(robots.values()), yaws=dict.fromkeys(robots.values(), 0.))
            output.write_text(json.dumps(result))
            def read():
                return read_plan(output, DEFAULT_MAP, robots=robots, swap_file=swap)

            self.assertEqual(set(read()), set(KEYS))
            with patch.dict(os.environ, ROS_DOMAIN_ID="12"), self.assertRaisesRegex(ValueError, "domain"):
                read()
            swap.write_text(json.dumps({"S1": [-1., 0.], "S2": self.s["B"]}))
            with self.assertRaisesRegex(ValueError, "approved start"):
                read()


class FeedbackTests(unittest.TestCase):
    def test_map_heading_wrap_and_jump(self):
        watcher = MotionWatch("B")
        watcher.heading(1_000_000_000, math.pi-.03)
        watcher.heading(1_100_000_000, -math.pi+.02)
        watcher.heading(1_100_000_000, 0.)  # replay cannot rewrite heading
        with self.assertRaisesRegex(RuntimeError, "heading jump"):
            watcher.heading(1_200_000_000, 0.)

    def test_stale_and_frozen_input(self):
        w = MotionWatch("B")
        w.scan(100, 40, 1.)
        w.scan(100, 40, 1.)
        self.assertFalse(w.ready)
        w.scan(200, 30, .88)
        self.assertTrue(w.ready)
        w.check_age(200, 2., 1.9, 200)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            w.check_age(200, 2.6, 1.9, 200)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            w.check_age(600_000_400, 4., 4., 600_000_400)

    def test_one_bad_frame_pauses_grant_and_three_bad_frames_stop(self):
        w = MotionWatch("B")
        for t in range(1, 3):
            w.scan(t, 30, 1.)
        self.assertTrue(w.ready)
        w.scan(3, 2, 1.)
        self.assertFalse(w.ready)
        w.scan(4, 30, .6)
        self.assertFalse(w.ready)
        w.scan(5, 30, .8)
        self.assertTrue(w.ready)
        w.scan(6, 20, .2)
        w.scan(7, 20, .2)
        with self.assertRaisesRegex(RuntimeError, "map mismatch"):
            w.scan(8, 20, .2)

    def test_wheel_displacement_compared_in_distinct_frames(self):
        w = MotionWatch("A")
        for i in range(20):
            w.motion(i*100_000_000, (1., .02*i), (7.-.02*i, 33.))
        self.assertAlmostEqual(w.disagreement, 0.)
        with self.assertRaisesRegex(RuntimeError, "wheel/map"):
            w.motion(2_000_000_000, (1., .4), (6.4, 33.))
        with self.assertRaisesRegex(RuntimeError, "jump"):
            w.motion(2_100_000_000, (3., .41), (6.4, 33.))

    def test_two_separate_slide_histories_on_the_same_walls(self):
        cells = tuple(254 if x in (0,59) or y in (0,59) else 0
                      for y in range(60) for x in range(60))
        w = WallFit(Grid(60,60,cells,.05,planar_origin(),"map",True))
        guards = w.tracking_guards(KEYS)
        step = math.tau/360
        scan = SimpleNamespace(range_min=.1, range_max=4., angle_min=0.,
                               angle_increment=step, ranges=[
                                   1.45/max(abs(math.sin(i*step)),abs(math.cos(i*step)))
                                   for i in range(360)])
        for i in range(1,5):
            for k,x in zip(("A","B"), (1.62,1.50)):
                n,fit = w.score(scan, (x,1.5,0.), (1.5,2.88),
                                tracker=guards[k], stamp_ns=i*100_000_000)
                self.assertTrue(64 < n < 120)
                self.assertGreater(fit,.70)  # would pass the original 40% support test
        self.assertIn("定位偏移", guards["A"].failure)
        self.assertEqual(guards["B"].good,4)
        self.assertFalse(guards["B"].failure)

    def test_only_known_walls_count_and_peer_is_filtered(self):
        g = Grid(60, 60, tuple(254 if i % 60 == 40 else 255 for i in range(3600)),
                 .05, planar_origin(), "map", True)
        scan = SimpleNamespace(range_min=.1, range_max=4., angle_min=-.08,
                               angle_increment=.01, ranges=[1.]*17+[math.inf, math.nan])
        fit = WallFit(g)
        self.assertEqual(fit.score(scan, (1., 1., 0.), (0., 0.)), (17, 1.))
        self.assertEqual(fit.score(scan, (.5, 1., 0.), (0., 0.)), (17, 0.))
        self.assertEqual(fit.score(scan, (1., 1., 0.), (2., 1.)), (0, 0.))


class RecordingTests(unittest.TestCase):
    def test_partial_trial_is_kept_and_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "first"
            args = dict(mode="SIM", strategy="adaptive", robots=NAMES,
                        paths={"A": [(1., 0.)], "B": [(0., 1.)]}, minimum_m=.42, details={})
            t = Trial(path, **args)
            t.start_ns = 1
            t.event(1, "pair", "abort", "stale")
            t.sample(1, {"A": (1., 0.), "B": (0., 1.)})
            self.assertFalse(t.finish(2, False, "stale"))
            self.assertEqual(json.loads((path / "summary.json").read_text())["reason"], "stale")
            with self.assertRaises(FileExistsError):
                Trial(path, **args)

    def test_sim_truth_can_veto_false_tf_success(self):
        with tempfile.TemporaryDirectory() as temp:
            t = Trial(Path(temp)/"t", mode="SIM", strategy="adaptive", robots=NAMES,
                      paths={"A": [(1., 0.)], "B": [(0., 1.)]}, minimum_m=.42,
                      details={"observe_sim": True})
            t.start_ns = 1
            t.sample(1, {"A": (1., 0.), "B": (0., 1.)})
            t.sample(1, {"A": (1.2, 0.), "B": (0., 1.)}, source="gazebo")
            self.assertFalse(t.finish(2, True, ""))
            self.assertIn("final centre error", t.info["reason"])


class ScanPairTests(unittest.TestCase):
    @staticmethod
    def rectangle(pose, noise=0.):
        # Analytic ranges to a synthetic, offset rectangle in the sensor frame.
        x,y,yaw = pose
        ranges = []
        for i in range(360):
            a = yaw + math.tau*i/360
            c, s = math.cos(a), math.sin(a)
            candidates = [d/z for d,z in ((-1.65-x,c), (1.21-x,c), (-.85-y,s), (1.1-y,s)) if d*z>0]
            ranges.append(min(candidates)+noise*math.sin(13*i))
        return SimpleNamespace(angle_min=0, angle_increment=math.tau/360,
                               range_min=.08, range_max=4., ranges=ranges)

    def test_recovers_motion_with_noise_in_both_axes(self):
        from scripts.feedback import align_scans, scan_points
        a, b = (0., 0., 0.), (.11, -.04, .2)
        u, v = (scan_points(self.rectangle(p,.001),p,(4.,4.)) for p in (a,b))
        fit = align_scans(u,v,(.17, -.02, .28))
        self.assertIsNotNone(fit)
        for k in range(3):
            self.assertAlmostEqual(fit[k], b[k], delta=.004)

    def test_single_wall_and_sparse_returns_are_inconclusive(self):
        import numpy as np
        from scripts.feedback import align_scans
        wall = np.array([(i/80, 1.) for i in range(100)])
        self.assertIsNone(align_scans(wall, wall, (.03,.01,0)))
        self.assertIsNone(align_scans(wall[:20], wall[:20], (0,0,0)))
        self.assertIsNone(align_scans(wall, wall*np.nan, (0,0,0)))

    def test_early_yaw_when_rolling(self):
        from scripts.feedback import ScanMotion
        # Stationary walls while the drive estimates rotation.
        scan = self.rectangle((0., 0., 0.))
        for limit, expected in ((.14, False), (.09, True)):
            watch = ScanMotion(limit)
            for i in range(11):
                watch.measure((i+1)*100_000_000, scan, (0., 0., .0115*i), (5., 5.))
            self.assertEqual(watch.bad >= 2, expected)

    def test_slip_requires_two_new_results_and_clears_after_gap(self):
        from scripts.feedback import ScanMotion
        watch = ScanMotion()
        scan = self.rectangle((0.,0.,0.))
        def add(i):
            return watch.measure((i+1)*100_000_000,scan,(.012*i, 0., 0.),(5.,5.))
        for i in range(9):
            evidence = add(i)
        self.assertEqual(evidence[-1], 1)
        self.assertIsNone(add(8))
        self.assertGreater(add(9)[1], .1)
        self.assertEqual(watch.bad, 2)
        self.assertIsNone(add(15))
        self.assertEqual(watch.bad, 0)

    def test_known_motion_no_alarm_across_yaw_wrap(self):
        from scripts.feedback import ScanMotion
        watch = ScanMotion()
        for i in range(15):
            pose = (.01*i,.002*i,math.remainder(3.+.03*i,math.tau))
            evidence = watch.measure(i*100_000_000,self.rectangle(pose),pose,(5.,5.))
        self.assertIsNotNone(evidence)
        self.assertLess(evidence[1], .006)
        self.assertEqual(watch.bad, 0)
