"""Generate tiny local fixtures with the native Trial writer. No ROS required."""

import csv
import io
import math
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import compare_benchmark as cmp
from scripts.swap_record import Trial, write_json


class RecordedSwaps(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def fixture(self, tag, planner, *, sim=True, x=0., yaw=179, target=0., cap=.07, passed=True):
        robots = {"A": "one", "B": "two"}
        paths = {"A": [[0, 0], [1, 0]], "B": [[1, 0], [target, 0]]}
        initial = {"A": [x, 0], "B": [1, 0]}
        end = {"A": [1, 0], "B": [target, 0]}
        mode = "SIM" if sim else "REAL"
        plan = dict(mode=mode, robots=robots, planner=planner, map_sha256="test",
                    paths_m={robots[k]: paths[k] for k in robots}, search=dict(both_maps={}, plan_s=.1))
        meta = dict(solver="cbs") if planner == "doors_cbs" else {}
        if meta:
            plan.update(meta)
            plan["search"]["cbs"] = dict(expanded=3, conflicts=2, low_calls=6, low_expanded=27)
        if sim:
            plan["search"]["planner_elapsed_s"] = .04
            folder = self.root / "benchmark" / "demo" / tag
            folder.mkdir(parents=True)
            write_json(folder / "attempt.json", dict(series="demo", mode="simulation", run_id=tag,
                       algorithm=planner, returncode=int(not passed), zenoh=True))
            write_json(folder / "verification.json", dict(planner=planner, success=passed, diagonal=True, **meta,
                       both_maps=True, detour=False, starts={"one": [0, 0], "two": [1, 0]}, inset_cm=0, b_yaw_deg=0,
                       placement_hint=False, rmw="mock", local_grid_m=.0075, reason="" if passed else "Stopped"))
            write_json(folder / "truth.json", {k: [[0, *initial[k], math.radians(yaw)], [.1, *end[k], 0]]
                                               for k in robots})
            write_json(folder / "survey.json", plan)
            path = folder / "trial"
        else:
            folder = self.root / "field" / "demo"
            folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / "profile.json", dict(session="demo", mode="pair", robots=["one", "two"],
                       map_sha256="test", domain="46"))
            write_json(folder / f"{planner}_{tag}.json", plan)
            path = self.root / "runs" / f"REAL_demo_{tag}"
        controls = dict(**meta, session="demo", domain="46", both_maps=True, map_sha256="test", relay=dict(phases=[[1, 1]]),
                        controller_mps=dict(one=cap, two=cap), bay_stop={}, pivot_goal_m=.01)
        trial = Trial(path, mode=mode, strategy="relay" if sim and planner=="doors" else planner,
                      robots=robots, paths=paths, minimum_m=.3, details=controls)
        trial.start_ns = 0
        for source in (["tf", "gazebo"] if sim else ["tf"]):
            trial.sample(0, initial, source=source)
            trial.sample(100000000, end, source=source)
        trial.finish(100000000, True, "done")
        if not sim:
            (path / "door_tracking.csv").write_text("t_s,agent,yaw_rad\n0.03,A,0\n0.03,B,0\n")
        return path

    def test_simulation_and_retry(self):
        self.fixture("01", "doors")
        self.fixture("02", "reservation", passed=False)
        self.fixture("03", "parking", yaw=-179, x=.01)
        self.fixture("04", "reservation")
        _, partial = cmp.collect(self.root, "simulation", "demo", [])
        self.assertFalse(cmp.compare(partial, .02, 5))
        self.fixture("05", "doors_cbs")
        dest, rows = cmp.collect(self.root, "simulation", "demo", [])
        with redirect_stdout(io.StringIO()):
            self.assertTrue(cmp.write(dest, rows, "demo", "simulation", .02, 5))
        self.assertEqual([r["eligible"] for r in rows], [True, False, True, True, True])
        self.assertEqual(rows[0]["planning_s"], .04)
        self.assertEqual(rows[-1]["cbs_low_calls"], 6)
        self.assertIn("Four-way comparison ready", (dest / "comparison.html").read_text())
        self.assertAlmostEqual(rows[2]["a_turn_deg"], 2.)
        self.assertAlmostEqual(rows[2]["travelled_m"], 1.99)
        self.assertIn("Stopped", (dest/"comparison.html").read_text())
        with (dest/"comparison.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 5)

    def test_post_run_error_does_not_replace_independent_success(self):
        folder = self.fixture("01", "doors").parent
        data = cmp.read(folder / "attempt.json")
        write_json(folder / "attempt.json", dict(data, returncode=1))
        _, rows = cmp.collect(self.root, "simulation", "demo", [])
        self.assertEqual(rows[0]["outcome"], "PASS")
        self.assertIn("Runner exited", rows[0]["note"])

    def test_mislabeled_or_moved_cbs_cannot_complete_the_comparison(self):
        for tag, name in enumerate(("doors", "reservation", "parking"), 1):
            self.fixture(str(tag), name)
        self.fixture("4", "doors_cbs", x=.04)
        root = self.fixture("5", "doors_cbs").parent
        check = cmp.read(root / "verification.json")
        write_json(root / "verification.json", dict(check, solver="joint"))
        _, rows = cmp.collect(self.root, "simulation", "demo", [])
        self.assertFalse(cmp.compare(rows, .02, 5))
        self.assertEqual(rows[3]["check"], "MISMATCH")
        self.assertEqual(rows[4]["outcome"], "INCOMPLETE")
        self.assertIn("CBS identity", rows[4]["note"])

    def test_controls_starts_headings_and_goals(self):
        self.fixture("01", "doors")
        self.fixture("02", "reservation", x=.021)
        self.fixture("03", "parking", yaw=173.)
        self.fixture("04", "reservation", target=.03)
        self.fixture("05", "parking", cap=.06)
        _, rows = cmp.collect(self.root, "simulation", "demo", [])
        self.assertFalse(cmp.compare(rows, .02, 5))
        self.assertEqual([r["check"] for r in rows], ["REFERENCE"] + ["MISMATCH"]*4)
        for row, issue in zip(rows[1:], ("A start", "A heading", "B goal", "controller_mps")):
            self.assertIn(issue, row["note"])

    def test_incomplete_and_failed_records_never_become_the_reference(self):
        p = self.fixture("01", "reservation")
        (p.parent / "truth.json").unlink()
        self.fixture("02", "doors", passed=False)
        self.fixture("03", "parking")
        _, rows = cmp.collect(self.root, "simulation", "demo", [])
        self.assertFalse(cmp.compare(rows, .02, 5))
        self.assertEqual([r["outcome"] for r in rows], ["INCOMPLETE", "FAIL", "PASS"])
        self.assertEqual(rows[2]["check"], "REFERENCE")

    def test_physical_separate_from_simulation_and_no_fallback_to_planned_pose(self):
        self.fixture("01", "doors")
        ids = ["r01", "r02", "r03", "r04"]
        for trial, planner in zip(ids, ("doors", "reservation", "parking", "doors_cbs")):
            path = self.fixture(trial, planner, sim=False)
        dest, rows = cmp.collect(self.root, "physical", "demo", ids)
        self.assertTrue(cmp.compare(rows, .02, 5))
        self.assertEqual(dest.parent.name, "_physical")
        self.assertTrue(all("planning_s" not in r for r in rows))
        (path / "door_tracking.csv").unlink()
        _, rows = cmp.collect(self.root, "physical", "demo", ids)
        self.assertFalse(cmp.compare(rows, .02, 5))
        self.assertEqual(rows[-1]["outcome"], "INCOMPLETE")
        with self.assertRaises(ValueError):
            cmp.collect(self.root, "physical", "demo", ids + ["r01"])
