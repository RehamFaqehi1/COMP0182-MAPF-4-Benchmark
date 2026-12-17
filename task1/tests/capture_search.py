"""Record the SIM detector images before DDS transport loses any frames."""
import csv
import os
from pathlib import Path
import sys
import time

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import aruco


def main(directory, arguments):
    args = aruco.arguments(arguments)
    if (os.environ.get("ROS_LOCALHOST_ONLY"), os.environ.get("ROS_DOMAIN_ID"),
            os.environ.get("USE_SIM_TIME")) != ("1","88","true") or not args.use_sim_time:
        raise ValueError("Use tests/mission_gazebo.py --video in the isolated practice world")
    directory.mkdir(exist_ok=False)
    task = yaml.safe_load(args.task_config.read_text())
    with (directory/"frames.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_ns","received_monotonic","file"))

        def record(t, image):
            now = time.monotonic()
            if image.shape != (480,640,3):
                raise ValueError("Unexpected detector stream")
            filename = f"{t:018d}.jpg"
            if not cv2.imwrite(str(directory/filename), image, [cv2.IMWRITE_JPEG_QUALITY,96]):
                raise OSError("Failed to record frame")
            writer.writerow((t, f"{now:.6f}", filename))

        return aruco.run(args, task, record)


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), sys.argv[2:]))
