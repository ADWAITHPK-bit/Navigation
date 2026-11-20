"""Inspect sensor data and camera projection without launching a motor bridge."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    arguments = ("vehicle_config", "camera_config", "model")
    return LaunchDescription([
        *[DeclareLaunchArgument(name) for name in arguments],
        DeclareLaunchArgument("camera_frame", default_value="camera_optical_frame"),
        Node(package="igvc_vehicle", executable="imu_gate", output="screen",
             parameters=[LaunchConfiguration("vehicle_config")]),
        Node(package="igvc_vehicle", executable="perception", output="screen", parameters=[{
            "calibration_file": LaunchConfiguration("camera_config"),
            "model_file": LaunchConfiguration("model"),
            "camera_frame": LaunchConfiguration("camera_frame"),
            "preview_only": True,
        }]),
    ])
