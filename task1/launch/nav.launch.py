"""Nav2 controller and a single bridge to the Python A*."""

import json
import math
import os
import re
from pathlib import Path

import yaml
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    OpaqueFunction,
    SetLaunchConfiguration,
    TimerAction,
)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile, ParameterValue


def _nodes(context):
    name = LaunchConfiguration("robot_name").perform(context)
    if not re.fullmatch(r"tb_[A-Za-z0-9_]+", name):
        raise ValueError("robot_name must be tb_<NAME> (e.g. tb_ada)")

    config = Path(__file__).resolve().parents[1] / "config"
    tuning = yaml.safe_load((config / "nav_tuning.yaml").read_text())
    if not isinstance(tuning, dict) or any(
        type(value) not in (int, float) or not math.isfinite(value) or value <= 0
        for value in tuning.values()
    ):
        raise ValueError("config/nav_tuning.yaml must contain positive finite numbers")

    sim = LaunchConfiguration("use_sim_time").perform(context) == "true"
    arena_sim = sim and os.getenv("LAB7_ARENA_SIM") == "1"
    if not sim or arena_sim:
        speed = float(os.environ.get("REAL_SPEED", "0.12"))
        if not .03 <= speed <= tuning["max_speed_mps"]:
            raise ValueError("REAL_SPEED must be within 0.03 and the configured speed limit")
        tuning["max_speed_mps"] = speed
        label = "Gazebo" if sim else "Physical robot"
        print(f"{label} {name}: laptop Nav2 speed limit {speed:g} m/s", flush=True)
    route = os.environ.get("LAB7_ROUTE", "shortest")
    choices = {"shortest": "planner.py", "clearance": "clearance_planner.py",
               "corridor": "corridor_planner.py"}
    if route not in choices:
        raise ValueError("LAB7_ROUTE must be shortest, clearance or corridor")
    exercise = choices[route]
    print(f"Lab 7 global planner: {exercise}", flush=True)
    # Shorter lookahead avoids cutting corners. A finer local grid reduces
    # rounding of laser hits without changing the footprint or collision checks.
    if route == "corridor":
        tuning["path_lookahead_m"] = min(.18, tuning["path_lookahead_m"])
        if (not sim or arena_sim) and os.environ.get("LAB7_ANGLED_CORRIDOR")=="1":
            # The previous 10 cm stop radius often left the robot beside
            # a doorpost instead of in front of the sign. Keep all collision
            # checks, footprint padding and speed limits unchanged.
            # At B3 a real final turn drifted from 3.1 to 4.5 cm in TF,
            # switching back to path pursuit before the sign was in view.
            # Only the field turn profile gets the extra centimetre.
            stop_radius = .05 if not sim and os.getenv("LAB7_TURN_PROGRESS") == "1" else .04
            tuning["goal_position_tolerance_m"] = min(stop_radius, tuning["goal_position_tolerance_m"])
            # 11 cm left less clearance on the surveyed P1 approach even
            # when the trajectory cleared Gazebo's approximated dividers.
            tuning["path_lookahead_m"] = min(.14, tuning["path_lookahead_m"])
            print("Centreline · 门洞居中，终点容差", tuning["goal_position_tolerance_m"], "m", flush=True)
    local_resolution = .01 if route == "corridor" else .025
    print(f"Lookahead {tuning['path_lookahead_m']} m, local grid {local_resolution} m", flush=True)
    radius = tuning["body_radius_m"] + tuning["body_clearance_m"]
    footprint = json.dumps(
        [[radius, radius], [radius, -radius], [-radius, -radius], [-radius, radius]]
    )
    use_sim_time = ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)
    params = [
        ParameterFile(str(config / "static/nav2.yaml"), allow_substs=True),
        {"use_sim_time": use_sim_time},
    ]
    overrides = {}
    if os.getenv("LAB7_TURN_PROGRESS") == "1":
        if route != "corridor":
            raise ValueError("Turn progress requires corridor navigation")
        overrides["controller_server"] = [{
            "progress_checker.plugin": "nav2_controller::PoseProgressChecker",
            "progress_checker.required_movement_angle": .35,
        }]
        # An accepted FollowPath can outlive the BT's default 20 ms wait
        # for its reply under load. Wait for the handle, never re-send it.
        # This does not change sensor, collision or progress timeouts.
        overrides["bt_navigator"] = [{"default_server_timeout": 150}]
        print("原地转向也检查进度。10 秒内须前进 5 cm 或转过 0.35 rad。Nav2 内部动作回执等待 150 ms。", flush=True)
    servers = [
        ("nav2_controller", "controller_server"),
        ("nav2_planner", "planner_server"),
        ("nav2_behaviors", "behavior_server"),
        ("nav2_velocity_smoother", "velocity_smoother"),
        ("nav2_collision_monitor", "collision_monitor"),
        ("nav2_bt_navigator", "bt_navigator"),
        ("nav2_waypoint_follower", "waypoint_follower"),
    ]
    actions = [
        SetLaunchConfiguration("agent_name", name),
        SetLaunchConfiguration("lab_config_dir", str(config / "static")),
        SetLaunchConfiguration("collision_footprint", footprint),
        SetLaunchConfiguration("local_resolution_m", str(local_resolution)),
    ]
    actions.extend(SetLaunchConfiguration(key, str(value)) for key, value in tuning.items())
    actions.append(
        Node(
            package="planner",
            executable="planner_service.py",
            output="screen",
            parameters=[{
                "use_sim_time": use_sim_time,
                "exercise_file": ParameterValue(str(config.parent / "exercises" / exercise), value_type=str),
            }],
        )
    )
    for package, executable in servers:
        actions.append(
            Node(
                package=package,
                executable=executable,
                name=executable,
                output="screen",
                parameters=params + overrides.get(executable, []),
                remappings=(
                    [("cmd_vel", "cmd_vel_nav")]
                    if executable in ("controller_server", "behavior_server", "velocity_smoother")
                    else []
                ),
            )
        )

    actions.append(
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_navigation",
            output="screen",
            parameters=[
                {
                    "use_sim_time": ParameterValue(
                        LaunchConfiguration("use_sim_time"), value_type=bool
                    ),
                    "autostart": not sim,
                    "node_names": [executable for _, executable in servers],
                }
            ],
        )
    )

    if sim:
        start = ExecuteProcess(cmd=[
            "ros2", "service", "call", "/lifecycle_manager_navigation/manage_nodes",
            "nav2_msgs/srv/ManageLifecycleNodes", "{command: 0}",
        ], output="screen")
        actions.append(TimerAction(period=3., actions=[start]))
    return actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "robot_name", description="Full namespace tb_<NAME> (e.g. tb_ada)"
            ),
            DeclareLaunchArgument(
                "use_sim_time", default_value="true", choices=["true", "false"]
            ),
            OpaqueFunction(function=_nodes),
        ]
    )
