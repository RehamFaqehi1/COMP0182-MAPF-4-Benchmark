"""Exercise the recorder with a tiny stand-in for rehearse.py. No ROS nodes."""

from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import record_benchmark as recorder


FAKE = """
from pathlib import Path
import json, sys, tempfile
base = Path.home()/".local/state/comp0182-practice"
base.mkdir(exist_ok=True, parents=True)
method = sys.argv[-1]
source = Path(tempfile.mkdtemp(prefix="GAZEBO-swap-", dir=base))
print("隔离 Gazebo 双车记录", source, flush=True)
(source/"trial").mkdir()
(source/"trial/summary.json").write_text("{}")
(source/"trial/gazebo.csv").write_text("t_s")
(source/"trial/ignore.log").write_text("ignore")
(source/"costmaps.npz").touch()
(source/"ros").mkdir()
(source/"verification.json").write_text(json.dumps({"planner":method, "solver":"cbs" if method=="doors_cbs" else "other"}))
if method == "parking":
    sys.exit(1)
(source/"replay.html").write_text(method)
"""


class RecorderTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runner = self.root / "rehearse.py"
        self.runner.write_text(FAKE, encoding="utf-8")
        self.output = self.root / "task2/results/benchmark/swap1"
        self.native = self.root / ".local/state/comp0182-practice"

    def record(self, *args):
        self.stream = StringIO()
        with patch.object(recorder, "ROOT", self.root), patch.dict(os.environ, HOME=str(self.root)), \
                redirect_stdout(self.stream), redirect_stderr(self.stream):
            return recorder.main(["--series", "swap1", "--algorithm", *args])

    def test_repeating_same_method_appends_and_preserves_partial_failures(self):
        self.assertEqual(self.record("doors", "--zenoh"), 0)
        self.assertIn(recorder.MARKER, self.stream.getvalue())
        self.assertEqual(self.record("doors", "--zenoh"), 0)
        self.assertEqual(self.record("reservation"), 0)
        self.assertEqual(self.record("parking"), 1)
        dirs = sorted(self.output.iterdir())
        self.assertEqual(len(dirs), 4)
        sources = set()
        for folder, algorithm in zip(dirs, ["doors", "doors", "reservation", "parking"]):
            data = json.loads((folder / "attempt.json").read_text())
            self.assertEqual(data["algorithm"], algorithm)
            self.assertEqual(data["run_id"], folder.name)
            self.assertEqual(data["returncode"], int(algorithm == "parking"))
            self.assertEqual("--zenoh" in data["command"], algorithm == "doors")
            self.assertEqual(data["command"][-4:], ["--diagonal", "--both-maps", "--algorithm", algorithm])
            sources.add(data["source"])
            self.assertTrue((folder / "trial/summary.json").exists())
            self.assertEqual((folder / "trial/gazebo.csv").read_text(), "t_s")
            self.assertTrue((folder / "costmaps.npz").exists())
            self.assertFalse((folder / "trial/ignore.log").exists())
            self.assertFalse((folder / "ros").exists())
            self.assertEqual((folder / "replay.html").exists(), algorithm != "parking")
        self.assertEqual(len(sources), 4)

    def test_cbs_records_the_door_solver_and_rejects_wrong_identity(self):
        self.assertEqual(self.record("cbs", "--zenoh"), 0)
        folder, = self.output.iterdir()
        data = json.loads((folder / "attempt.json").read_text())
        self.assertEqual(data["algorithm"], "doors_cbs")
        self.assertEqual(data["command"][-4:], ["--diagonal", "--both-maps", "--algorithm", "doors_cbs"])
        self.runner.write_text(FAKE.replace('"solver":"cbs"', '"solver":"joint"'), encoding="utf-8")
        self.assertEqual(self.record("doors_cbs"), 1)

    def test_stale_or_missing_marker_never_reuses_old_run(self):
        old = self.native / "GAZEBO-swap-old"
        old.mkdir(parents=True)
        (old / "verification.json").write_text('{"planner":"doors"}')
        for script in ("", f"print({(recorder.MARKER + str(old))!r})"):
            self.runner.write_text(script, encoding="utf-8")
            self.assertEqual(self.record("doors"), 1)
        for folder in self.output.iterdir():
            self.assertFalse((folder / "verification.json").exists())
            data = json.loads((folder / "attempt.json").read_text())
            self.assertIsNone(data["source"])
            self.assertIn("error", data)

    def test_ambiguous_or_wrong_run_is_reported(self):
        for script in (FAKE + '\nprint("隔离 Gazebo 双车记录", source)',
                       FAKE.replace("method = sys.argv[-1]", 'method = "reservation"')):
            self.runner.write_text(script, encoding="utf-8")
            self.assertEqual(self.record("doors"), 1)

    def test_reject_path_traversal(self):
        with self.assertRaises(SystemExit):
            self.record("doors", "--series", "../swap1")
        self.assertFalse(self.native.exists())
