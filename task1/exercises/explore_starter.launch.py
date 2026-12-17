"""Connect explore_lite to the live map, robot frame and Nav2 action."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    robot = LaunchConfiguration("robot_name")
    # Keep Explore's pause/resume interface private to the robot. In this
    # single-robot lab the action server is at the ROS root, outside that
    # namespace. Humble resolves each of the five endpoints separately.
    endpoints = ("send_goal", "get_result", "cancel_goal", "feedback", "status")
    remaps = [(f"navigate_to_pose/_action/{key}", f"/navigate_to_pose/_action/{key}")
              for key in endpoints]
    return LaunchDescription([
        DeclareLaunchArgument("robot_name", description="Full simulated robot name"),
        DeclareLaunchArgument("use_sim_time", default_value="true", choices=["true"]),
        Node(
            package="explore_lite", executable="explore", name="explore_node",
            namespace=robot, output="screen",
            parameters=[{
                "use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool),
                "costmap_topic": "/map",
                "costmap_updates_topic": "/map_updates",
                "robot_base_frame": ParameterValue([robot, "/base_footprint"], value_type=str),
                "return_to_init": False,
            }],
            remappings=remaps,
        ),
    ])
