"""Headless ROS camera processing and continuous visual odometry."""

from pathlib import Path

import cv2
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster

from .core import Grid, body_tilt, quaternion, time_fresh
from .ros_io import encode_grid, seconds
from .vision import CameraGeometry, LaneInference, VisualOdom


def bgr_image(msg):
    channels = {"mono8": 1, "bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4}.get(msg.encoding)
    if channels is None or msg.step < msg.width*channels or len(msg.data) != msg.step*msg.height:
        raise ValueError("Unsupported or malformed camera image")
    raw = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    pixels = raw[:, :msg.width*channels].reshape(msg.height, msg.width, channels)
    conversion = {"mono8": cv2.COLOR_GRAY2BGR, "rgb8": cv2.COLOR_RGB2BGR,
                  "bgra8": cv2.COLOR_BGRA2BGR, "rgba8": cv2.COLOR_RGBA2BGR}
    return cv2.cvtColor(pixels, conversion[msg.encoding]) if msg.encoding != "bgr8" else pixels


class Perception(Node):
    def __init__(self):
        super().__init__("igvc_perception")
        self.declare_parameter("calibration_file", "")
        default_model = str(Path(__file__).with_name("model") / "v2_best.onnx")
        self.declare_parameter("model_file", default_model)
        self.declare_parameter("camera_frame", "camera_optical_frame")
        self.declare_parameter("threads", 2)
        self.declare_parameter("imu_mount_rpy", [0.0, 0.0, 0.0])
        self.declare_parameter("preview_only", False)
        self.imu_mount = self.get_parameter("imu_mount_rpy").value
        self.geometry = CameraGeometry(self.get_parameter("calibration_file").value)
        self.motion = self.geometry.validated and not self.get_parameter("preview_only").value
        self.vo = VisualOdom(self.geometry)
        self.model = LaneInference(self.get_parameter("model_file").value,
                                   self.get_parameter("threads").value)
        self.camera_frame = self.get_parameter("camera_frame").value
        self.info_ok = False
        self.attitude = None
        self.last_image = 0.
        self.raw = self.create_publisher(OccupancyGrid, "/igvc/ground", 1)
        self.preview = self.create_publisher(OccupancyGrid, "/igvc/ground_preview", 1)
        self.status = self.create_publisher(String, "/igvc/perception_status", 1)
        self.lane = self.create_publisher(OccupancyGrid, "/igvc/lane_grid", 1)
        self.center = self.create_publisher(PoseStamped, "/igvc/lane_target", 1)
        self.cost = self.create_publisher(OccupancyGrid, "/igvc/camera_costmap",
                                          QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.odom = self.create_publisher(Odometry, "/igvc/visual_odom", 5)
        self.tf = TransformBroadcaster(self)
        latest = QoSProfile(depth=1, reliability=qos_profile_sensor_data.reliability)
        self.create_subscription(Image, "/camera/image_raw", self.receive, latest)
        self.create_subscription(CameraInfo, "/camera/camera_info", self.info, qos_profile_sensor_data)
        self.create_subscription(Imu, "/igvc/imu", self.imu, 5)

    def info(self, msg):
        self.info_ok = msg.header.frame_id == self.camera_frame and self.geometry.camera_info_matches(msg)
        if not self.info_ok:
            self.get_logger().error("CameraInfo differs from the deployed calibration",
                                    throttle_duration_sec=3.0)

    def imu(self, msg):
        self.attitude = (seconds(msg.header.stamp), *body_tilt(msg.orientation, self.imu_mount))

    def receive(self, msg):
        stamp = seconds(msg.header.stamp)
        now = self.get_clock().now().nanoseconds*1e-9
        if (not self.info_ok or msg.header.frame_id != self.camera_frame
                or not time_fresh(now, stamp, 0.40) or stamp <= self.last_image
                or self.attitude is None or abs(stamp-self.attitude[0]) > 0.20
                or max(abs(a) for a in self.attitude[1:]) > self.geometry.tilt):
            self.vo.reject()
            return
        self.last_image = stamp
        try:
            bgr = self.geometry.rectify(bgr_image(msg))
            bird = self.geometry.warp(bgr)
            grid, floor = self.geometry.occupancy(bird)
            estimate = self.vo.update(cv2.cvtColor(bird, cv2.COLOR_BGR2GRAY), floor, stamp)
            if estimate is None:
                if self.vo.lost:
                    self.get_logger().error("Visual odometry lost continuity; restart while disarmed",
                                            throttle_duration_sec=2.0)
                if self.motion:
                    return
            else:
                pose, twist = estimate
                self.publish_odom(msg.header.stamp, pose, twist)
            detection = self.geometry.lane_grid(grid, *self.model.process(bgr, self.geometry.hood))
        except (ValueError, FloatingPointError, cv2.error) as exc:
            self.get_logger().error(f"Perception frame rejected: {exc}", throttle_duration_sec=2.0)
            self.vo.reject()
            return
        if not self.motion:
            preview = grid if detection is None else detection[0]
            self.preview.publish(encode_grid(preview, "base_link", msg.header.stamp))
            self.status.publish(String(data="BENCH: LANE" if detection is not None else "BENCH: NO LANE"))
            self.get_logger().warn("Calibration and RGB ground detector are in bench mode. Motion grids disabled.",
                                   throttle_duration_sec=5.0)
            return
        self.raw.publish(encode_grid(grid, "base_link", msg.header.stamp))
        self.status.publish(String(data="LANE" if detection is not None else "NO LANE"))
        self.publish_costmap(grid, pose, msg.header.stamp)
        if detection is not None:
            lane, target = detection
            goal = PoseStamped()
            goal.header = msg.header
            goal.header.frame_id = "base_link"
            goal.pose.position.x, goal.pose.position.y = target
            goal.pose.orientation.w = 1.0
            self.center.publish(goal)
            self.lane.publish(encode_grid(lane, "base_link", msg.header.stamp))

    def publish_costmap(self, grid, pose, stamp):
        resolution = 0.06
        size = 120
        origin = np.floor(np.asarray((pose.x, pose.y))/resolution)*resolution
        origin -= (size//2)*resolution
        world = Grid(np.zeros((size, size), np.int8), resolution, tuple(origin))
        world.cells = grid.sample(pose.inverse(world.centers())).astype(np.int8)
        self.cost.publish(encode_grid(world, "odom", stamp))

    def publish_odom(self, stamp, pose, twist):
        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = "odom"
        msg.child_frame_id = "base_link"
        msg.pose.pose.position.x, msg.pose.pose.position.y = pose.x, pose.y
        q = msg.pose.pose.orientation
        q.x, q.y, q.z, q.w = quaternion(pose.yaw)
        msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.angular.z = twist
        for index, variance in zip((0, 7, 14, 21, 28, 35), (.09, .09, 1e3, 1e3, 1e3, .08)):
            msg.pose.covariance[index] = variance
            msg.twist.covariance[index] = variance
        tf = TransformStamped()
        tf.header = msg.header
        tf.child_frame_id = msg.child_frame_id
        tf.transform.translation.x, tf.transform.translation.y = pose.x, pose.y
        tf.transform.rotation = q
        self.tf.sendTransform(tf)
        self.odom.publish(msg)


def main():
    rclpy.init()
    node = None
    try:
        node = Perception()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
