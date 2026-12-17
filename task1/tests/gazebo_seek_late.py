"""Drop first-window sign detections in isolated Gazebo, then allow real frames.

Both the stationary control and the active client face the same short outage.
Neither client gets ground truth or a synthetic marker.
"""
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_gazebo_locate as bench


def main():
    if "--private" not in sys.argv:
        return bench.private_gazebo(__file__, ["--scene", "arena", "--seek", "--n", "0"])
    bench.check_isolation()
    from locate import Sensor
    original = Sensor.select_view
    placements = bench.cases
    exercise = bench.run_exam

    def delayed(sensor, elapsed):
        if sensor.optional_signs:
            sensor.signs.frames.clear()
        return original(sensor, elapsed)

    def two_starts(*args):
        for name, pose in placements(*args):
            if name in ("left", "right"):
                yield name, pose

    def run(args, box):
        status = exercise(args, box)
        rows = json.loads((box / "results.json").read_text())["trials"]
        recovered = 0
        for row in rows:
            result = row["amcl"]
            if result.get("view", {}).get("commanded"):
                raise AssertionError("unexpected pivot in late-sign case")
            if result.get("stationary_retry") and result["accepted"]:
                if result["write"] != "verified" or not all(
                        f.get("sign") and f["sign"]["laser_support"] for f in result["estimates"][-2:]):
                    raise AssertionError("missing stationary evidence")
                recovered += 1
        print(f"Late sign, two verified signed fits without pivot: {recovered}/{len(rows)}")
        return status or int(recovered != 2)

    with patch.object(Sensor, "select_view", delayed), patch.object(bench, "cases", two_starts), \
            patch.object(bench, "run_exam", run):
        return bench.main()


if __name__ == "__main__":
    sys.exit(main())
