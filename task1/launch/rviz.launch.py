"""View one named robot's scans, map and localisation in RViz."""

import json
import math
import re
import tempfile
from pathlib import Path
from string import Template

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    OpaqueFunction,
    RegisterEventHandler,
    Shutdown,
)
from launch.event_handlers import OnShutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _stop_session(event, context):
    if context.is_shutdown:
        return []

    if event.returncode != 0:
        raise RuntimeError(f"{event.process_name} exited with status {event.returncode}")

    return [Shutdown(reason=f"{event.process_name} closed")]


def _launch_nodes(context):
    import os
    name = LaunchConfiguration("robot_name").perform(context)
    if not re.fullmatch(r"tb_[A-Za-z0-9_]+", name):
        raise ValueError("robot_name must be tb_<NAME> (e.g. tb_ada)")

    namespace = name
    fixed_frame = LaunchConfiguration("fixed_frame").perform(context)
    if fixed_frame not in ("odom", "map"):
        raise ValueError("fixed_frame must be odom or map")

    fixed_frame = f"{namespace}/odom" if fixed_frame == "odom" else "map"
    # hardware descriptions already contain the namespace in their link names
    use_sim_time = LaunchConfiguration("use_sim_time")
    simulated = use_sim_time.perform(context) == "true"
    tf_prefix = namespace if simulated else ""
    config_dir = Path(__file__).resolve().parents[1] / "config"
    task = config_dir / ("static/sim_task.yaml" if simulated else "real_mission.yaml")
    template = config_dir / "static/lab.rviz"
    rendered = Template(template.read_text()).substitute(
        agent_name=namespace, tf_prefix=tf_prefix, fixed_frame=fixed_frame,
        aruco_task_config=json.dumps(str(task)),
    )
    extras = []
    if simulated and os.getenv("LAB7_ARENA_SIM") == "1":
        rendered = rendered.replace('Value: ""', f'Value: "/{namespace}/camera/video_encoded"', 1)
    if not simulated and os.environ.get("FIELD_SESSION"):
        # This is the lab's encoded video transport, not the raw CAMERA_TOPIC override.
        rendered = rendered.replace('Value: ""', f'Value: "/{namespace}/camera/video_encoded"', 1)
        # Orient only the VIEW. No pose is published. Leave the occupancy
        # map visible while localising, before a costmap publisher exists.
        rendered = rendered.replace("Name: Global Costmap\n      Enabled: true",
                                    "Name: Global Costmap\n      Enabled: false")
        tag = os.environ["FIELD_SESSION"].replace("-","_")
        overlay = f"""    - Class: rviz_default_plugins/MarkerArray
      Name: Field stops and live TF
      Enabled: true
      Topic:
        Value: /{namespace}/field_stops/{tag}
        Depth: 1
        Reliability Policy: Reliable
        Durability Policy: Volatile
"""
        rendered = rendered.replace("    - Class: rviz_default_plugins/Path",
                                    overlay+"    - Class: rviz_default_plugins/Path",1)
        extras.append(ExecuteProcess(cmd=["python3",str(config_dir.parent/"scripts/field_overlay.py")],
                                     output="screen"))
        print("紫色 A 是记录起点，橙色 B 是读牌点，绿色 P 是停车点。蓝色箭头来自实时定位。",flush=True)
        if "FIELD_VIEW_YAW" in os.environ:
            yaw = float(os.environ["FIELD_VIEW_YAW"])
            angle = math.remainder(yaw-math.pi/2, math.tau)
            if math.isfinite(angle):
                import sys
                import numpy as np
                sys.path.insert(0,str(config_dir.parent/"scripts"))
                from field_map import read_map,occupancy
                info,pixels,_ = read_map(os.environ["MAP"])
                cells = np.argwhere(occupancy(info,pixels)==0)
                scale = 114
                if len(cells):
                    world = (cells[:,::-1]+.5)*info["resolution"] + info["origin"][:2]
                    x,y = np.median(world,axis=0)
                    # Ignore isolated mapping streaks when selecting the
                    # camera zoom only. The occupancy raster is untouched.
                    radius = np.percentile(np.linalg.norm(world-[x,y],axis=1),98)
                    scale = min(180,round(300/max(.1,radius)))
                    rendered = rendered.replace("      X: 0\n      Y: 0",
                                                f"      X: {x:.4f}\n      Y: {y:.4f}")
                rendered = rendered.replace("      Scale: 80", f"      Scale: {scale}\n      Angle: {angle:.6f}")
                print("RViz 仅旋转了视图，记录的 A 点车头朝屏幕上方。未改变定位。", flush=True)
    directory = tempfile.TemporaryDirectory(prefix=f"rviz_{namespace}_")
    config = Path(directory.name) / "lab.rviz"
    config.write_text(rendered)

    return [
        RegisterEventHandler(OnShutdown(on_shutdown=lambda event, context: directory.cleanup())),
        *extras,
        Node(
            package="rviz2",
            executable="rviz2",
            arguments=["-d", str(config)],
            parameters=[{
                "use_sim_time": ParameterValue(use_sim_time, value_type=bool),
            }],
            output="screen",
            on_exit=_stop_session,
        ),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "robot_name", description="Full namespace tb_<NAME> (e.g. tb_ada)"
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="true",
                choices=["true", "false"],
                description="Use Gazebo time; set false for a physical robot",
            ),
            DeclareLaunchArgument(
                "fixed_frame",
                default_value="odom",
                choices=["odom", "map"],
                description="Start in the robot's odom frame, or map after a mapper/localiser starts",
            ),
            OpaqueFunction(function=_launch_nodes),
        ]
    )
