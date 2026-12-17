"""Check the two simulation entry points without launching ROS or Gazebo."""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Bag
import unittest
from unittest.mock import Mock, patch

from scripts import benchmark_relay as sim
from scripts.passing_plan import footprint_radius, map_data
from tests.test_doors import pose


class ExtensionSimulation(unittest.TestCase):
    def test_options_reach_isolated_benchmark(self):
        spec = spec_from_file_location("practice", sim.LAB8.parent / "rehearse.py")
        practice = module_from_spec(spec)
        spec.loader.exec_module(practice)
        for name in ("reservation", "parking", "cbs", "doors_cbs"):
            argv = ["rehearse.py", "sim-swap", "--zenoh", "--diagonal", "--both-maps", "--algorithm", name]
            with patch.object(practice, "arena_trial") as trial, patch.object(sys, "argv", argv):
                practice.main()
                cmd, compare = trial.call_args.args
                self.assertFalse(compare)
                self.assertEqual(Path(cmd[2]), Path(sim.__file__))
                expected = "doors_cbs" if name == "cbs" else name
                self.assertEqual(cmd[cmd.index("--algorithm") + 1], expected)
                self.assertIn("--zenoh", cmd)
                with patch.object(sim, "private_gazebo") as launch, patch.object(sys, "argv", cmd[2:]):
                    sim.main()
                    self.assertEqual(launch.call_args.args[1], cmd[3:])
                for bad in ("--compare", "--baseline", "--detour"):
                    with patch.object(sys, "argv", argv + [bad]), redirect_stderr(StringIO()):
                        with self.assertRaises(SystemExit):
                            practice.main()
                trial.assert_called_once()

    def test_cbs_verification_names_the_solver_even_if_localisation_fails(self):
        argv = ["benchmark_relay.py", "--private", "--diagonal", "--both-maps", "--algorithm", "cbs"]
        with TemporaryDirectory() as tmp, patch.object(Path, "home", return_value=Path(tmp)), \
                patch.object(sim, "check_isolation"), patch.object(sim, "simulation_routers", return_value=nullcontext()), \
                patch.object(sim, "exercise", side_effect=RuntimeError("mock stop")), \
                patch.object(sys, "argv", argv), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(sim.main(), 1)
            file, = Path(tmp).rglob("verification.json")
            record = json.loads(file.read_text())
            self.assertEqual(record["planner"], "doors_cbs")
            self.assertEqual(record["strategy"], "doors_cbs")
            self.assertEqual(record["solver"], "cbs")
            self.assertFalse(record["success"])
            argv.remove("--both-maps")
            with self.assertRaises(SystemExit):
                sim.main()

    def test_mocked_inputs_and_dispatch_use_identical_schedules(self):
        for name in ("reservation", "parking", "doors_cbs"):
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                box = Path(tmp)
                path = sim.subdivide(sim.DEFAULT, box / "arena", 3)
                raw, _ = map_data(path)
                starts = sim.scene(True, 0)
                inputs, goals = {}, {}
                for robot, other in ((sim.CAR, sim.PEER), (sim.PEER, sim.CAR)):
                    costs = raw.as_costmap()
                    current = pose(starts[robot], sim.YAW if robot == sim.CAR else sim.YAW - math.pi)
                    costs.header.stamp = current.header.stamp = Bag(sec=10, nanosec=0)
                    goals[robot] = pose(starts[other])
                    inputs[robot] = (costs, current, goals[robot])
                node = Mock()
                node.get_clock().now().nanoseconds = 10**10
                native = Bag(read_inputs=Mock(return_value=inputs),
                             map_xy=lambda p: (p.pose.position.x, p.pose.position.y))
                with patch.dict(sys.modules, {"scripts.plan_native": native}):
                    paths, search, walls = sim.get_plan(box, path, node, goals, None, True, algorithm=name)
                self.assertEqual(paths["A"][-1], starts[sim.PEER])
                self.assertEqual(paths["B"][-1], starts[sim.CAR])
                saved = json.loads((box / "survey.json").read_text())
                self.assertEqual(saved["planner"], name)
                self.assertGreater(saved["search"]["planner_elapsed_s"], 0)
                if name == "doors_cbs":
                    self.assertEqual(saved["solver"], "cbs")
                    self.assertGreaterEqual(search["cbs"]["low_calls"], 2)
                else:
                    self.assertEqual(search["mapf"]["algorithm"], name)
                controller = Mock()
                executor = Bag(map_data=map_data, footprint_radius=footprint_radius,
                               Trial=Mock(return_value=Bag(info=dict(duration_s=0, reason="mock"))),
                               run_trial=lambda settings, trial, reference, dispatch, **kw: dispatch(Bag()))
                modules = {"scripts.execute_schedule": executor, "scripts.relay_control": Bag(RelayControl=controller)}
                report = dict(strategy=name, search=search, scene="mock")
                if name == "doors_cbs":
                    report["solver"] = "cbs"
                args = Bag(baseline=False, delay=0, diagonal=True, detour=False)
                with patch.dict(sys.modules, modules), patch.object(sim, "check_isolation"), \
                        patch.object(sim, "judge", return_value=""):
                    sim.drive(box, path, paths, report, args, walls)
                    self.assertEqual(controller.call_args.kwargs["barrier"], name != "doors_cbs")
                    if name == "doors_cbs":
                        self.assertEqual(executor.Trial.call_args.kwargs["details"]["solver"], "cbs")
                        for invalid in (dict(saved, solver="joint"), dict(saved, paths_m={}), dict(saved, relay={})):
                            (box / "survey.json").write_text(json.dumps(invalid))
                            with self.assertRaisesRegex(ValueError, "do not match"):
                                sim.drive(box, path, paths, report, args, walls)
                    self.assertEqual(controller.call_args.args[1].verify(), saved["relay"])
                    self.assertEqual(executor.Trial.call_args.kwargs["strategy"], name)
                    (box / "survey.json").write_text(json.dumps(dict(saved, planner="doors")))
                    with self.assertRaisesRegex(ValueError, "do not match"):
                        sim.drive(box, path, paths, report, args, walls)
                    controller.assert_called_once()
