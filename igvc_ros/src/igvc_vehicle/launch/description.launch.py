"""Publish the measured chassis and sensor transforms for bench checks."""

import json
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from igvc_vehicle.description import robot_description


def configure(context):
    path = Path(LaunchConfiguration("mounts").perform(context))
    mounts = json.loads(path.read_text(encoding="utf-8-sig"))
    camera = LaunchConfiguration("camera_frame").perform(context)
    return [Node(package="robot_state_publisher", executable="robot_state_publisher",
                 output="screen", parameters=[{"robot_description": robot_description(mounts, camera)}])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("mounts"),
        DeclareLaunchArgument("camera_frame", default_value="camera_optical_frame"),
        OpaqueFunction(function=configure),
    ])
