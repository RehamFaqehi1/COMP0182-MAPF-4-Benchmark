#!/usr/bin/env python3
"""Register the bundled reference geometry locally. Does not start ROS."""
from pathlib import Path
import shutil


def main():
    root = Path(__file__).resolve().parent
    source = root / "data/survey"
    copies = {
        source / "session": root / "task2/results/field/s2",
        source / "poses": root / "task1/logs/poses/REAL_s2",
    }
    for src, dest in copies.items():
        if not src.is_dir():
            raise SystemExit(f"Missing reference directory {src}")
        if dest.exists():
            for item in src.rglob("*"):
                if item.is_file():
                    path = dest / item.relative_to(src)
                    if not path.is_file() or path.read_bytes() != item.read_bytes():
                        raise SystemExit(f"Existing survey differs. Nothing overwritten. Check {dest}")
    for src, dest in copies.items():
        if not dest.exists():
            shutil.copytree(src, dest)
    print("Reference s2 available locally. Use a new session and record its own start.")


if __name__ == "__main__":
    main()
