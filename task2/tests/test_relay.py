"""Asynchronous release, exact exchanges and a stationary/faulting peer."""

from dataclasses import replace
from itertools import product
import math
import random
import unittest

from exercises.supplied.grid import Grid, planar_origin
from scripts.relay import compile_relay, planned_gap, project
from scripts.relay_plan import ARRIVAL, MIN_MOVE, optimise_progress, pack, plan, prepare, validate
from scripts.passing import KEYS
from scripts.schedule_io import footprint_radius


def crossing():
    return dict(
        A=[(-2, 0), (-1, 0), (0, 0), (1, 0), (2, 0)], B=[(0, 2), (0, 1), (0, 1), (0, 1), (0, 0), (0, -1)]
    )


def chamber(wall=False):
    w, h = 56, 33
    return Grid(
        w,
        h,
        tuple(254 if wall and x == 28 else 0 for y in range(h) for x in range(w)),
        0.05,
        planar_origin(0, 0),
        "map",
        True,
    )


def lerp(a, b, t):
    return tuple(u + t * (v - u) for u, v in zip(a, b))


class TestRelease(unittest.TestCase):
    def test_cut_conflict_in_middle_and_illegal_simultaneous_exchange(self):
        for p in (
            dict(A=[(-1, 0), (1, 0)], B=[(0, 1), (0, -1)]),
            dict(A=[(0, 0), (1, 0)], B=[(1, 0), (0, 0)]),
            dict(A=[(0, 0), (0, 0)], B=[(-2, 0), (2, 0)]),
        ):
            with self.assertRaises(ValueError):
                compile_relay(p, 0.5)

    def test_precedence_even_without_explicit_hold(self):
        paths = dict(A=[(-1, 0), (0, 0), (1, 0), (1.5, 0)], B=[(1, 2), (0, 1.6), (0, 1), (0, 0)])
        route, stats = compile_relay(paths, 0.5)
        self.assertGreater(stats["concurrent"], 0)
        self.assertTrue(route.enabled("A", dict(A=1, B=0)))
        self.assertFalse(route.enabled("B", dict(A=1, B=2)))
        self.assertTrue(route.enabled("B", dict(A=2, B=2)))
        with self.assertRaises(ValueError):
            replace(route, needs={k: (0,) * len(route.phases) for k in KEYS}).verify()

    def test_scheduled_wait_even_far_away_and_paired_wait(self):
        p = dict(A=[(0, 0), (0, 0), (1, 0), (1, 0), (2, 0)], B=[(5, 0), (6, 0), (7, 0), (7, 0), (8, 0)])
        r, _ = compile_relay(p, 0.5)
        self.assertFalse(r.enabled("A", dict(A=0, B=0)))
        self.assertTrue(r.enabled("A", dict(A=0, B=1)))
        self.assertFalse(r.enabled("B", dict(A=1, B=2)))
        self.assertTrue(r.enabled("B", dict(A=2, B=2)))
        self.assertTrue(r.enabled("A", dict(A=2, B=2)))

    def test_parked_tail_cannot_disappear(self):
        with self.assertRaises(ValueError):
            compile_relay(dict(A=[(0, 0), (1, 0)], B=[(2, 2), (2, 1), (1, 0)]), 0.4)

    def test_joint_wait_cannot_form_a_deadlock(self):
        r, _ = compile_relay(dict(A=[(0, 0), (1, 0)], B=[(2, 2), (1, 2)]), 0.5)
        with self.assertRaisesRegex(ValueError, "deadlock"):
            replace(r, needs=dict(A=(1,), B=(1,))).verify()

    def test_contiguous_straight_moves_split_for_delay_only(self):
        p = dict(A=[(0, 0), (0, 0), (0, 0)], B=[(5, 0), (6, 0), (7, 0)])
        self.assertEqual(len(compile_relay(p, 0.5)[0].phases), 1)
        r, _ = compile_relay(p, 0.5, split_step=2)
        self.assertEqual(r.phases, ((1, 1), (2, 2)))
        self.assertFalse(r.enabled("A", dict(A=1, B=1)))

    def test_freeze_reservation_and_no_wider_sweeps_than_declared(self):
        r, stats = compile_relay(crossing(), 0.5)
        rng = random.Random(451)
        n = len(r.phases)
        for _ in range(100):
            progress = dict.fromkeys(KEYS, 0)
            while min(progress.values()) < n:
                segments = {}
                enabled = []
                for k in KEYS:
                    i = progress[k]
                    if r.enabled(k, progress):
                        enabled.append(k)
                        segments[k] = r.segment(k, i)
                    else:
                        segments[k] = (r.stops[k][i],) * 2
                for a, b in product((0, rng.random(), 1), repeat=2):
                    self.assertGreaterEqual(
                        math.dist(lerp(*segments["A"], a), lerp(*segments["B"], b)), stats["swept_m"] - 1e-8
                    )
                progress[rng.choice(enabled)] += 1

    def test_interpolated_track_error_and_end_caps(self):
        self.assertEqual(project((1.0, 1.0), [(0.0, 0.0), (3.0, 0.0)]), (1.0, 0.0))
        self.assertEqual(project((5.0, 5.0), [(0.0, 0.0), (3.0, 0.0)]), (3.0, 0.0))
        self.assertEqual(project((1.0, 1.0), [(2.0, 5.0), (2.0, 5.0)]), (2.0, 5.0))

    def test_invalid_geometry_fails_closed(self):
        for route in ([], [(0,)], [(0, 0), (math.nan, 0)]):
            with self.assertRaises(ValueError):
                compile_relay({"A": route, "B": [(1, 1), (2, 2)]}, 0.5)
        with self.assertRaises(ValueError):
            compile_relay(crossing(), math.nan)


class TestMetric(unittest.TestCase):
    def setUp(self):
        self.start = {"A": (0.515, 0.80), "B": (2.29, 0.84)}
        self.target = {"A": (2.26, 0.82), "B": (0.508, 0.782)}
        self.radius = footprint_radius()

    def test_open_room_and_exact_metric_anchors(self):
        g = chamber()
        p, cert, stats = plan(g, self.start, self.target, self.radius, 5000)
        self.assertGreaterEqual(cert["swept_m"], planned_gap(self.radius, ARRIVAL) - 1e-9)
        self.assertEqual(validate(g, p, self.radius), cert)
        self.assertLess(stats["moves"], 10)
        for k in KEYS:
            self.assertEqual((p[k][0], p[k][-1]), (self.start[k], self.target[k]))
            for a, b in zip(p[k], p[k][1:]):
                self.assertTrue(a == b or math.dist(a, b) >= MIN_MOVE)
        with self.assertRaisesRegex(ValueError, "surveyed interior"):
            validate(chamber(True), p, self.radius)

    def test_no_shortcut_through_wall(self):
        with self.assertRaises(ValueError):
            plan(chamber(True), self.start, self.target, self.radius, 5000)

    def test_interior_release_keeps_the_original_geometric_reserve(self):
        g = Grid(84, 84, (0,) * (84**2), 0.05, planar_origin(-3.5, -2.0), "map", True)
        start = dict(A=(-3.0, -1.2), B=(-0.5, 1.3))
        pa, pb = (-2.925, -0.825), (-0.925, -0.025)
        moves = [
            ("A", start["A"], pa),
            ("B", start["B"], pb),
            ("A", pa, start["B"]),
            ("B", pb, pa),
            ("B", pa, start["A"]),
        ]
        gap = planned_gap(self.radius, ARRIVAL)
        before = compile_relay(pack(start, moves, gap), gap)[1]
        paths, cert, stats = optimise_progress(prepare(g)[0], start, moves, gap)
        self.assertIsNotNone(stats["gate"])
        self.assertLess(stats["effort_after"], stats["effort_before"])
        self.assertGreaterEqual(cert["swept_m"], before["swept_m"] - 1e-9)
        self.assertEqual(validate(g, paths, self.radius), cert)
        self.assertEqual(stats["moves"], 6)
        self.assertGreaterEqual(cert["concurrent"], 2)

    def test_no_extra_stop_on_independent_parallel_lanes(self):
        start = dict(A=(0.375, 0.475), B=(0.375, 1.175))
        moves = [(k, p, (2.375, p[1])) for k, p in start.items()]
        paths, _, stats = optimise_progress(chamber(), start, moves, planned_gap(self.radius, ARRIVAL))
        self.assertIsNone(stats["gate"])
        self.assertEqual(stats["effort_after"], stats["effort_before"])
        self.assertEqual([len(p) for p in paths.values()], [2, 2])

    def test_starts_too_close(self):
        with self.assertRaises(ValueError):
            plan(chamber(), dict(self.start, B=(0.6, 0.8)), self.target, self.radius, 5000)
