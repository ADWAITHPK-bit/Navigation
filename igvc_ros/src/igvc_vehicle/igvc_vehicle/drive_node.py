"""Only this node talks to the Arduino. Boot, reconnect and shutdown stop the drive."""

import secrets
import time

from geometry_msgs.msg import TwistStamped
import rclpy
from rclpy.node import Node
import serial
from std_msgs.msg import Bool, Empty

from .core import time_fresh
from .drive import BridgeStatus, packet, wheel_pwm
from .ros_io import seconds


class Bridge(Node):
    def __init__(self):
        super().__init__("igvc_drive")
        self.declare_parameter("port", "")
        self.declare_parameter("track_width_m", 0.0)
        self.declare_parameter("max_wheel_speed_m_s", 0.0)
        self.declare_parameter("max_pwm", 0)
        self.speed_config = tuple(self.get_parameter(name).value for name in (
            "track_width_m", "max_wheel_speed_m_s", "max_pwm"))
        wheel_pwm(0.0, 0.0, *self.speed_config)
        if not self.get_parameter("port").value:
            raise ValueError("Use a persistent Arduino /dev/serial/by-id port")
        self.session = secrets.randbelow(0xFFFFFFFE) + 1
        self.sequence = 0
        self.ack = 0
        self.command = None
        self.autonomy = (False, -1.)
        self.transport = None
        self.buffer = bytearray()
        self.last_status = -1.
        self.last_progress = -1.
        self.handshake = False
        self.pressed = None
        self.latched = False
        self.was_ready = False
        self.reported_healthy = False
        self.next_connection = 0.
        self.health = self.create_publisher(Bool, "/igvc/drive_ready", 1)
        self.start = self.create_publisher(Empty, "/igvc/operator_start", 1)
        self.create_subscription(TwistStamped, "/igvc/gated_cmd", self.receive, 1)
        self.create_subscription(Bool, "/igvc/autonomous", self.receive_mode, 1)
        self.create_timer(0.04, self.tick)

    def receive(self, msg):
        self.command = msg

    def receive_mode(self, msg):
        self.autonomy = msg.data, time.monotonic()

    def healthy(self, now):
        return (self.handshake and self.reported_healthy and not self.latched
                and time_fresh(now, self.last_status, 0.18)
                and time_fresh(now, self.last_progress, 0.18))

    def write(self, line):
        payload = packet(line)
        if self.transport.write(payload) != len(payload):
            raise serial.SerialException("Partial bridge write")

    def consume(self, now):
        self.buffer.extend(self.transport.read(min(512, self.transport.in_waiting)))
        while b"\n" in self.buffer:
            line, _, self.buffer = self.buffer.partition(b"\n")
            try:
                status = BridgeStatus.parse(line)
            except ValueError:
                continue
            if status.session != self.session:
                if self.handshake:
                    self.latched = True
                continue
            if not self.handshake:
                if status.ack != 0:
                    continue
                self.handshake = True
                self.last_progress = now
            if self.ack <= status.ack <= self.sequence:
                self.last_status = now
                self.reported_healthy = status.healthy
                if status.ack > self.ack or self.sequence == 0:
                    self.last_progress = now
                self.ack = status.ack
            if status.healthy and self.healthy(now) and self.pressed is False and status.start_pressed:
                self.start.publish(Empty())
            if not status.healthy and self.was_ready:
                self.latched = True
            self.was_ready |= status.healthy
            self.pressed = status.start_pressed if status.healthy else None
        if len(self.buffer) > 256:
            self.buffer.clear()
            self.latched = True

    def tick(self):
        now = time.monotonic()
        if self.transport is None and now < self.next_connection:
            self.health.publish(Bool(data=False))
            return
        try:
            if self.transport is None:
                self.transport = serial.Serial(self.get_parameter("port").value, 115200,
                                               timeout=0, write_timeout=0.02)
            self.consume(now)
            if not self.handshake or self.latched:
                self.write(f"H,{self.session}")
            else:
                if not self.healthy(now):
                    self.latched = True
                command = self.command
                ros_now = self.get_clock().now().nanoseconds*1e-9
                active = self.healthy(now) and self.autonomy[0] and time_fresh(now, self.autonomy[1], 0.22)
                if (active and command is not None
                        and command.header.frame_id == "base_link"
                        and time_fresh(ros_now, seconds(command.header.stamp), 0.12)):
                    left, right = wheel_pwm(command.twist.linear.x, command.twist.angular.z,
                                            *self.speed_config)
                else:
                    left = right = 0
                self.sequence += 1
                self.write(f"D,{self.session},{self.sequence},{left},{right},{int(active)}")
        except (serial.SerialException, OSError, ValueError) as exc:
            self.get_logger().error(f"Arduino bridge: {exc}", throttle_duration_sec=3.0)
            self.close_port()
            self.latched |= self.handshake
            self.next_connection = now + 1.0
        self.health.publish(Bool(data=self.healthy(now)))

    def close_port(self):
        if self.transport is not None:
            try:
                self.write(f"H,{self.session}")
            except (serial.SerialException, OSError):
                pass
            finally:
                self.transport.close()
                self.transport = None


def main():
    rclpy.init()
    node = None
    try:
        node = Bridge()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.close_port()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
