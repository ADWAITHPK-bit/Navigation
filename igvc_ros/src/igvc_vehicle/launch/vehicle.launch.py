"""Hardware bringup. The three external sensor drivers publish standard ROS messages."""

import json
import math
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.descriptions import ParameterFile
from nav2_common.launch import RewrittenYaml
import yaml

from igvc_vehicle.description import robot_description


def configure(context, config):
    value = lambda name: LaunchConfiguration(name).perform(context)
    vehicle = value("vehicle_config")
    with open(vehicle, encoding="utf-8-sig") as file:
        safety = yaml.safe_load(file)
    autonomy = safety["igvc_autonav"]["ros__parameters"]
    drive = safety["igvc_drive"]["ros__parameters"]
    stage = value("stage")
    if stage == "vehicle" and (not math.isclose(autonomy["track_width_m"], drive["track_width_m"]) or (
            autonomy["max_velocity_m_s"] > drive["max_wheel_speed_m_s"])):
        raise ValueError("Vehicle and Arduino bridge settings disagree")
    front = autonomy["front_m"]
    rear = autonomy["rear_m"]
    width = autonomy["half_width_m"]
    if stage != "localization" and not all(math.isfinite(v) and 0 < v <= 2 for v in (front, rear, width)):
        raise ValueError("Measure and set the real vehicle footprint")
    footprint = json.dumps([[front, width], [front, -width], [-rear, -width], [-rear, width]])
    mounts = json.loads(Path(value("mounts")).read_text(encoding="utf-8-sig"))
    camera_frame = value("camera_frame")
    nodes = [Node(package="robot_state_publisher", executable="robot_state_publisher",
                  output="screen", parameters=[{"robot_description": robot_description(mounts, camera_frame)}])]

    localization = str(config / "localization.yaml")
    nav2 = ParameterFile(RewrittenYaml(
        source_file=str(config / "nav2.yaml"), root_key="",
        param_rewrites={"footprint": footprint,
                        "desired_linear_vel": str(float(autonomy["max_velocity_m_s"]))},
        convert_types=True,
    ))
    nodes.extend([
        Node(package="igvc_vehicle", executable="imu_gate", parameters=[vehicle], output="screen"),
        Node(package="igvc_vehicle", executable="perception", output="screen", parameters=[{
            "calibration_file": value("camera_config"), "model_file": value("model"),
            "camera_frame": camera_frame, "use_sim_time": False,
            "imu_mount_rpy": [float(angle) for angle in mounts["imu_link"]["rpy"]],
        }]),
        Node(package="robot_localization", executable="ekf_node", name="igvc_global_ekf",
             parameters=[localization], remappings=[("odometry/filtered", "/igvc/global_odom")],
             output="screen"),
        Node(package="robot_localization", executable="navsat_transform_node", name="igvc_navsat",
             parameters=[localization], remappings=[
                 ("gps/fix", "/igvc/gps"), ("imu", "/igvc/imu"),
                 ("odometry/filtered", "/igvc/global_odom"),
                 ("odometry/gps", "/igvc/projected_gps"),
             ], output="screen"),
    ])
    if stage == "localization":
        return nodes
    nodes.extend([
        Node(package="nav2_controller", executable="controller_server", name="controller_server",
             parameters=[nav2],
             remappings=[("cmd_vel", "/igvc/nav_cmd")], output="screen"),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
             name="lifecycle_manager_igvc", parameters=[{
                 "use_sim_time": False, "autostart": True, "node_names": ["controller_server"],
             }], output="screen"),
    ])
    if stage == "vehicle":
        nodes.extend([
            Node(package="igvc_vehicle", executable="autonav", output="screen",
                 parameters=[vehicle, {"course_file": value("course"), "use_sim_time": False}]),
            Node(package="igvc_vehicle", executable="drive_bridge", output="screen",
                 parameters=[vehicle, {"use_sim_time": False}]),
        ])
    return nodes


def generate_launch_description():
    config = Path(get_package_share_directory("igvc_vehicle")) / "config"
    required = ("vehicle_config", "camera_config", "mounts", "model")
    return LaunchDescription([
        *[DeclareLaunchArgument(name) for name in required],
        DeclareLaunchArgument("camera_frame", default_value="camera_optical_frame"),
        DeclareLaunchArgument("course", default_value=""),
        DeclareLaunchArgument("stage", default_value="vehicle",
                              choices=["localization", "navigation", "vehicle"]),
        OpaqueFunction(function=configure, args=[config]),
    ])
