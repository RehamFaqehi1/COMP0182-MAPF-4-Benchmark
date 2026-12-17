#!/usr/bin/env python3
"""Run one isolated Task 2 swap and keep only that invocation's evidence."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
MARKER = "隔离 Gazebo 双车记录 "  # benchmark_relay.py prints this immediately after mkdtemp


def save(directory, attempt):
    temp = directory / ".attempt.tmp"
    temp.write_text(json.dumps(attempt, indent=2) + "\n", encoding="utf-8")
    temp.replace(directory / "attempt.json")


def archive(source, directory):
    """Keep original measurements and replay. Leave ROS logs in the native folder."""
    for folder, suffixes in (("", (".json", ".npz", ".html")), ("trial", (".json", ".csv"))):
        origin = source / folder
        if origin.is_symlink() or not origin.is_dir():
            continue
        for path in origin.iterdir():
            if path.suffix in suffixes and not path.is_symlink() and path.is_file():
                if folder:
                    (directory / folder).mkdir(exist_ok=True)
                with path.open("rb") as src, (directory / folder / path.name).open("xb") as dst:
                    shutil.copyfileobj(src, dst)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", required=True)
    parser.add_argument("--algorithm", required=True, choices=("doors", "reservation", "parking", "cbs", "doors_cbs"))
    parser.add_argument("--zenoh", action="store_true")
    args = parser.parse_args(argv)
    if args.algorithm == "cbs":
        args.algorithm = "doors_cbs"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.series):
        parser.error("Use a short series name such as swap1 (letters, digits, _ or -).")
    parent = ROOT / "task2/results/benchmark" / args.series
    parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    prefix = now.strftime("%Y%m%dT%H%M%S.%fZ_") + args.algorithm + "_"
    directory = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
    command = [sys.executable, "-u", "rehearse.py", "sim-swap"]
    if args.zenoh:
        command.append("--zenoh")
    command.extend(["--diagonal", "--both-maps", "--algorithm", args.algorithm])
    attempt = dict(mode="simulation", series=args.series, algorithm=args.algorithm,
                   run_id=directory.name, recorded_at=now.isoformat(), command=command,
                   zenoh=args.zenoh, source=None, returncode=None)
    save(directory, attempt)
    print("Recording", directory, flush=True)
    native = (Path.home() / ".local/state/comp0182-practice").resolve()
    existing = set(native.glob("GAZEBO-swap-*"))
    records = []
    try:
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, text=True,
                              encoding="utf-8", errors="replace") as child:
            try:
                for line in child.stdout:
                    print(line, end="", flush=True)
                    if line.startswith(MARKER):
                        records.append(Path(line[len(MARKER):].strip()).resolve())
                attempt["returncode"] = child.wait()
            except KeyboardInterrupt:
                # Ctrl+C reaches the whole foreground group. Let the simulator flush its files.
                attempt["returncode"] = 130
                child.wait()
        if (len(records) != 1 or records[0].parent != native or
                not records[0].name.startswith("GAZEBO-swap-") or
                records[0] in existing or not records[0].is_dir()):
            raise ValueError("Expected one fresh Gazebo swap directory from this invocation.")
        source = records[0]
        attempt["source"] = str(source)
        save(directory, attempt)
        archive(source, directory)
        check = json.loads((directory / "verification.json").read_text(encoding="utf-8"))
        if not isinstance(check, dict) or check.get("planner") != args.algorithm:
            raise ValueError("Recorded planner differs from the requested algorithm.")
        if args.algorithm == "doors_cbs" and check.get("solver") != "cbs":
            raise ValueError("Missing CBS solver identity in verification.json.")
    except (OSError, ValueError) as exc:
        attempt["error"] = str(exc)
        print("Recording incomplete:", exc, file=sys.stderr)
    finally:
        save(directory, attempt)
        print("Attempt saved in", directory, flush=True)
    return attempt["returncode"] or int("error" in attempt)


if __name__ == "__main__":
    raise SystemExit(main())
