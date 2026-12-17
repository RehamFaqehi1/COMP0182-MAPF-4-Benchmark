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

    if LaunchConfiguration("use_sim_time").perform(context) == "false":
        speed = float(os.environ.get("LAB8_REAL_SPEED", "0.12"))
        if not math.isfinite(speed) or not 0.03 <= speed <= tuning["max_speed_mps"]:
            raise ValueError("REAL_SPEED must be within 0.03 and the configured speed limit")
        tuning["max_speed_mps"] = speed
        print(f"Physical robot {name}: laptop Nav2 speed limit {speed:g} m/s", flush=True)
    elif os.environ.get("LAB8_SIM_CAP"):
        cap = float(os.environ["LAB8_SIM_CAP"])
        if not 0.03 <= cap <= tuning["max_speed_mps"]:
            raise ValueError("SIM_CAP may only lower the simulated speed")
        tuning["max_speed_mps"] = cap
    # Subdivide only the rolling laser grid. Never shrink the padded car,
    # edit the static survey or omit the live obstacle/collision layers.
    fine = os.environ.get("LAB8_FINE_LOCAL") == "1"
    tuning["local_grid_m"] = 0.0075 if fine else 0.025
    if fine:
        # Doors only. Keep the speed cap, prediction, footprint and final
        # bay checker. Short segments need a closer carrot and time to turn.
        tuning["path_lookahead_m"] = min(.20, tuning["path_lookahead_m"])
        print(f"{name}: doors lookahead {tuning['path_lookahead_m']} m, progress window 20 s", flush=True)
    print(f"{name}: local laser grid {tuning['local_grid_m']} m/cell", flush=True)
    radius = tuning["body_radius_m"] + tuning["body_clearance_m"]
    footprint = json.dumps(
        [[radius, radius], [radius, -radius], [-radius, -radius], [-radius, radius]]
    )
    use_sim_time = ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)
    params = [
        ParameterFile(str(config / "static/nav2.yaml"), allow_substs=True),
        {"use_sim_time": use_sim_time},
    ]
    # A millimetre of lateral error near a bay end can trigger a sharp
    # steering correction. Only the last straight uses this checker. The
    # supervisor still verifies 25 mm, the wall envelope and a fresh stop.
    final = [{
        "progress_checker.movement_time_allowance": 20.0,
        "goal_checker_plugins": ["goal_checker", "bay_stop"],
        # At a pivot the incoming heading is disposable. Stop at XY, then
        # let the next leg turn toward its own target after peer clearance.
        "goal_checker.yaw_goal_tolerance": math.pi,
        "bay_stop.plugin": "nav2_controller::SimpleGoalChecker",
        "bay_stop.xy_goal_tolerance": 0.020,
        "bay_stop.yaw_goal_tolerance": 0.10,
        "bay_stop.stateful": True,
    }] if fine else []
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
    ]
    actions.extend(SetLaunchConfiguration(key, str(value)) for key, value in tuning.items())
    actions.append(
        Node(
            package="planner",
            executable="planner_service.py",
            output="screen",
            parameters=[{
                "use_sim_time": use_sim_time,
                "exercise_file": ParameterValue(str(config.parent / "exercises/planner.py"), value_type=str),
            }],
        )
    )
    for package, executable in servers:
        actions.append(
            Node(
                package=package,
                executable=executable,
                # The planner plugin creates a second node in this process.
                name=None if executable == "planner_server" else executable,
                output="screen",
                parameters=params + (final if executable == "controller_server" else []),
                remappings=(
                    [("cmd_vel", "cmd_vel_nav")]
                    if executable in ("controller_server", "behavior_server", "velocity_smoother")
                    else []
                ),
            )
        )

    paired_sim = LaunchConfiguration("use_sim_time").perform(context) == "true"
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
                    "autostart": not paired_sim,
                    "node_names": [executable for _, executable in servers],
                }
            ],
        )
    )

    # Humble creates the lifecycle clients inside the manager. Waiting before
    # constructing the manager doesn't let their *reply* endpoints discover
    # each other. Start the manager with its servers, then trigger it once.
    if paired_sim:
        start = ExecuteProcess(cmd=[
            "ros2", "service", "call", f"/{name}/lifecycle_manager_navigation/manage_nodes",
            "nav2_msgs/srv/ManageLifecycleNodes", "{command: 0}",
        ], output="screen")
        actions.append(TimerAction(period=3.0, actions=[start]))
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
