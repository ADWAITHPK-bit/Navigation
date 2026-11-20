"""Gate the ROS IMU driver before using its orientation as earth-referenced yaw."""

import math
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, NavSatFix

from .core import euler, time_fresh
from .ros_io import seconds


class ImuGate(Node):
    def __init__(self):
        super().__init__("imu_gate")
        self.declare_parameter("earth_referenced_enu_verified", False)
        self.declare_parameter("maximum_yaw_variance", 0.09)
        self.declare_parameter("maximum_gps_variance", 4.0)
        self.out = self.create_publisher(Imu, "/igvc/imu", 5)
        self.fix = self.create_publisher(NavSatFix, "/igvc/gps", 5)
        self.create_subscription(Imu, "/imu/data", self.receive, qos_profile_sensor_data)
        self.create_subscription(NavSatFix, "/gps/fix", self.receive_fix, qos_profile_sensor_data)

    def receive_fix(self, msg):
        if (msg.header.frame_id != "gps_link" or msg.status.status < 0
                or msg.position_covariance_type == NavSatFix.COVARIANCE_TYPE_UNKNOWN
                or not all(map(math.isfinite, (msg.latitude, msg.longitude, msg.altitude)))
                or not -90.0 <= msg.latitude <= 90.0 or not -180.0 <= msg.longitude <= 180.0
                or not all(0 < msg.position_covariance[i] <=
                           self.get_parameter("maximum_gps_variance").value for i in (0, 4))
                or not time_fresh(self.get_clock().now().nanoseconds*1e-9,
                                  seconds(msg.header.stamp), 0.90)):
            return
        self.fix.publish(msg)

    def receive(self, msg):
        if not self.get_parameter("earth_referenced_enu_verified").value:
            return
        try:
            euler(msg.orientation)
        except ValueError:
            return
        rate = msg.angular_velocity
        variance = msg.orientation_covariance[8]
        if (msg.header.frame_id != "imu_link"
                or not time_fresh(self.get_clock().now().nanoseconds*1e-9,
                                  seconds(msg.header.stamp), 0.30)
                or msg.orientation_covariance[0] < 0 or msg.angular_velocity_covariance[0] < 0
                or not 0 < variance <= self.get_parameter("maximum_yaw_variance").value
                or not math.isfinite(msg.angular_velocity_covariance[8])
                or msg.angular_velocity_covariance[8] <= 0
                or not all(map(math.isfinite, (rate.x, rate.y, rate.z)))):
            return
        self.out.publish(msg)


def main():
    rclpy.init()
    node = ImuGate()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
