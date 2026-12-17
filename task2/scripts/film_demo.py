"""Optional SIM-only, sensor-timestamped Gazebo overhead camera for a recorded run.

From Lab 8: source /opt/ros/humble/setup.bash
python3 scripts/film_demo.py results/film01 --strategy rolling --delay 24
The observer never publishes TF, goals or velocity commands. No source world is edited.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from xml.etree import ElementTree as ET

LAB = Path(__file__).resolve().parents[1]
CAMERA = dict(x=-1.75, y=.05, height=4.5, yaw=.7461+math.pi/2, span_m=5.2, width=1152,
              rows=648, rate=20, physics_hz=540)


def add_camera(world):
    c = CAMERA
    # Limit only the filming world's wall-clock speed. Physics stays at
    # 1 ms per step. Keep these runs out of all performance cohorts.
    world.find("physics/real_time_update_rate").text = str(c["physics_hz"])
    hfov = 2 * math.atan(.5 * c["span_m"] / c["height"])
    camera = ET.fromstring(f"""
    <model name="overhead_observer">
      <static>true</static>
      <pose>{c['x']} {c['y']} {c['height']} 0 {math.pi/2} {c['yaw']}</pose>
      <link name="film_mount">
        <sensor name="overhead" type="camera">
          <always_on>true</always_on><update_rate>{c['rate']}</update_rate>
          <camera name="overhead">
            <horizontal_fov>{hfov}</horizontal_fov>
            <image><width>{c['width']}</width><height>{c['rows']}</height><format>R8G8B8</format></image>
            <clip><near>0.1</near><far>15</far></clip>
          </camera>
          <plugin name="lab8_film" filename="liboverhead.so"/>
        </sensor>
      </link>
    </model>
    """)
    plugin = camera.find(".//plugin")
    plugin.set("filename", os.environ["LAB8_OVERHEAD_PLUGIN"])
    ET.SubElement(plugin, "directory").text = os.environ["LAB8_OVERHEAD_FRAMES"]
    world.append(camera)


def compile_camera(path):
    """Build in a temporary directory. Uses installed Gazebo 11 and OpenCV headers."""
    opts = shlex.split(subprocess.check_output(
        ["pkg-config", "--cflags", "--libs", "gazebo", "opencv4", "OGRE", "OGRE-Paging", "OGRE-Terrain"], text=True))
    subprocess.run(["g++", "-fPIC", "-shared", str(Path(__file__).with_name("overhead.cc")),
                    "-o", str(path), *opts, "-lCameraPlugin"], check=True)


def main():
    from benchmark_swap import experiment
    from sim_inputs import check_master_available
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--strategy", choices=("rolling", "adaptive", "barrier", "cbs"), default="rolling")
    parser.add_argument("--delay", type=float, default=0.)
    args = parser.parse_args()
    out = args.directory.resolve()
    if not out.is_relative_to((LAB/"results").resolve()) or not 0 <= args.delay <= 60:
        parser.error("Choose a results/ folder and 0 to 60s delay")
    if args.strategy == "cbs" and args.delay:
        parser.error("Use a passing strategy for delayed departure")
    if os.environ.get("ROS_DISTRO") != "humble":
        parser.error("Please source /opt/ros/humble/setup.bash first")
    check_master_available("http://127.0.0.1:15198")
    frames = out/"frames"
    out.mkdir(parents=True, exist_ok=False)
    frames.mkdir()
    os.environ.update(ROS_DOMAIN_ID="78", ROS_LOCALHOST_ONLY="1", USE_SIM_TIME="true",
                      LAB8_OVERHEAD="1", PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory(prefix="lab8_movie_") as tmp:
        plugin = Path(tmp)/"liboverhead.so"
        compile_camera(plugin)
        os.environ.update(LAB8_OVERHEAD_PLUGIN=str(plugin), LAB8_OVERHEAD_FRAMES=str(frames))
        passed = experiment(out, args.strategy, 78, args.delay, None, None)
    info = json.loads((out/"trial/summary.json").read_text())
    base = info.get("sim_origin_ns")
    if not base or not info["duration_s"]:
        raise RuntimeError("No timed run to film")
    stamps = sorted(int(p.stem) for p in frames.glob("*.jpg"))
    times = [(t-base)/1e9 for t in stamps if 0 <= t-base <= info["duration_s"]*1e9]
    if not times:
        raise RuntimeError("No overhead frames during the trial")
    intervals = [0., *times, info["duration_s"]]
    gap = max(b-a for a,b in zip(intervals, intervals[1:]))
    camera = dict(**CAMERA, frames=len(times), max_gap_s=gap, sim_origin_ns=base,
                  duration_s=info["duration_s"], started_utc=info["recorded_utc"])
    (out/"camera.json").write_text(json.dumps(camera, indent=2)+"\n")
    print(f"Camera: {len(times)} frames, maximum gap {gap:.3f}s", flush=True)
    return int(not passed or gap > .5)


if __name__ == "__main__":
    sys.exit(main())
