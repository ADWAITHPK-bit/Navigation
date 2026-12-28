"""Mission, Nav2 FollowPath client and the independent software velocity gate."""

import math
import time

from action_msgs.msg import GoalStatus
from geographic_msgs.msg import GeoPoint
from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
from nav2_msgs.action import FollowPath
from nav_msgs.msg import OccupancyGrid, Odometry, Path as RosPath
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.time import Time
from robot_localization.srv import FromLL
from sensor_msgs.msg import Imu, NavSatFix
from std_msgs.msg import Bool, Empty, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from .core import Chassis, Mission, Mode, Pose, command_clear, load_course, plan, quaternion, time_fresh
from .ros_io import decode_grid, pose_from_transform, seconds


ACTIVE = (Mode.LANE, Mode.GPS, Mode.REACQUIRE)


class AutoNav(Node):
    def __init__(self):
        super().__init__("igvc_autonav")
        defaults = {
            "course_file": "", "front_m": 0.0, "rear_m": 0.0, "half_width_m": 0.0,
            "margin_m": 0.12, "track_width_m": 0.0, "max_velocity_m_s": 0.60,
            "max_curvature_inv_m": 0.85, "braking_m_s2": 0.0, "reaction_s": 0.0,
            "maximum_global_variance": 1.0, "arrival_radius_m": 1.0,
            "maximum_image_age_s": 0.32, "allow_service_start": False,
        }
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        param = lambda key: self.get_parameter(key).value
        self.chassis = Chassis(*(param(key) for key in ("front_m", "rear_m", "half_width_m", "margin_m")))
        self.speed = param("max_velocity_m_s")
        self.curvature = param("max_curvature_inv_m")
        self.braking = param("braking_m_s2")
        self.reaction = param("reaction_s")
        self.image_age = param("maximum_image_age_s")
        self.covariance = param("maximum_global_variance")
        self.arrival = param("arrival_radius_m")
        track = param("track_width_m")
        if (not 0 < track <= 2 or not 0 < self.speed <= 2.2352
                or not 0 < self.curvature < 2/track or not 0 < self.braking <= 10
                or not 0 < self.reaction <= 2 or not 0.1 <= self.image_age <= 0.5
                or not 0 < self.covariance <= 4 or not 0.2 <= self.arrival <= 1.0):
            raise ValueError("Set measured reaction, braking, and drive limits before deployment")
        self.geographic = load_course(param("course_file"))
        self.qualification = len(self.geographic) == 1
        self.course = []
        self.pending_fix = None
        self.route_error = False
        self.mission = Mission(self.arrival, acquire_frames=4)
        self.allow_service_start = param("allow_service_start")

        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.client = ActionClient(self, FollowPath, "/follow_path")
        self.converter = self.create_client(FromLL, "/fromLL")
        self.goal = None
        self.pending_goal = None
        self.generation = 0
        self.path_stamp = None
        self.last_mode = self.mission.mode
        self.last_progress = None
        self.last_fix_processed = None
        self.arrival_count = 0
        self.mode_since = time.monotonic()
        self.started_at = None
        self.ros_now_previous = None
        self.failed_since = None
        self.raw = self.lane = self.target = None
        self.odom = self.global_odom = None
        self.fix = self.imu_stamp = -1.
        self.projected_fix = -1.
        self.drive = (False, -1.)
        self.request = None
        self.active_grid = None
        self.gated = self.create_publisher(TwistStamped, "/igvc/gated_cmd", 1)
        self.state = self.create_publisher(String, "/igvc/state", 1)
        self.active = self.create_publisher(Bool, "/igvc/autonomous", 1)
        self.create_subscription(OccupancyGrid, "/igvc/ground", self.receive_ground, 1)
        self.create_subscription(OccupancyGrid, "/igvc/lane_grid", self.receive_lane, 1)
        self.create_subscription(PoseStamped, "/igvc/lane_target", self.receive_target, 1)
        self.create_subscription(Odometry, "/igvc/visual_odom", self.receive_odom, 5)
        self.create_subscription(Odometry, "/igvc/global_odom", self.receive_global, 5)
        self.create_subscription(NavSatFix, "/igvc/gps", self.receive_fix, 5)
        self.create_subscription(Odometry, "/igvc/projected_gps", self.receive_projected, 5)
        self.create_subscription(Imu, "/igvc/imu", self.receive_imu, 5)
        self.create_subscription(Bool, "/igvc/drive_ready", self.receive_drive, 1)
        self.create_subscription(Empty, "/igvc/operator_start", lambda _: self.start(), 1)
        self.create_subscription(Twist, "/igvc/nav_cmd", self.receive_command, 1)
        self.create_service(Trigger, "/igvc/bench_start", self.bench_start)
        self.create_service(Trigger, "/igvc/stop", self.stop)
        self.create_timer(0.10, self.tick)
        self.create_timer(0.035, self.gate)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def receive_ground(self, msg):
        self.raw = self.read_grid(msg)

    def receive_lane(self, msg):
        self.lane = self.read_grid(msg)

    def read_grid(self, msg):
        if msg.header.frame_id != "base_link":
            return None
        try:
            return decode_grid(msg), msg.header.stamp, seconds(msg.header.stamp)
        except ValueError as exc:
            self.get_logger().warn(str(exc), throttle_duration_sec=2.0)
            return None

    def receive_target(self, msg):
        if msg.header.frame_id == "base_link":
            x, y = msg.pose.position.x, msg.pose.position.y
            self.target = ((x, y), seconds(msg.header.stamp)) if np.isfinite((x, y)).all() else None

    def receive_odom(self, msg):
        self.odom = msg if (msg.header.frame_id, msg.child_frame_id) == ("odom", "base_link") else None

    def receive_global(self, msg):
        self.global_odom = msg if msg.header.frame_id == "map" else None

    def receive_fix(self, msg):
        self.fix = seconds(msg.header.stamp)

    def receive_projected(self, msg):
        if msg.header.frame_id == "map":
            self.projected_fix = seconds(msg.header.stamp)

    def receive_imu(self, msg):
        self.imu_stamp = seconds(msg.header.stamp)

    def receive_drive(self, msg):
        self.drive = msg.data, time.monotonic()

    def receive_command(self, msg):
        self.request = msg, time.monotonic()

    def aligned_lane(self, now):
        return (self.raw is not None and self.lane is not None and self.target is not None
                and self.raw[2] == self.lane[2] == self.target[1]
                and time_fresh(now, self.lane[2], self.image_age))

    def platform_healthy(self, now):
        return (self.drive[0] and time_fresh(time.monotonic(), self.drive[1], 0.18)
                and self.odom is not None and time_fresh(now, seconds(self.odom.header.stamp), 0.26)
                and time_fresh(now, self.imu_stamp, 0.30))

    def global_position(self, now):
        msg = self.global_odom
        if (msg is None or not time_fresh(now, seconds(msg.header.stamp), 0.28)
                or not time_fresh(now, self.fix, 0.9)
                or not time_fresh(now, self.projected_fix, 0.9)
                or not all(0 < msg.pose.covariance[i] <= self.covariance for i in (0, 7))):
            return None
        position = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y])
        return position if np.isfinite(position).all() else None

    def bench_start(self, _, result):
        result.success = self.allow_service_start and self.start()
        result.message = "Started" if result.success else "Service disabled or vehicle not ready"
        return result

    def stop(self, _, result):
        self.fail("operator stop")
        result.success = True
        result.message = "Motion disabled"
        return result

    def start(self):
        now = self.now()
        free_space_ready = self.raw is not None and time_fresh(now, self.raw[2], self.image_age)
        if (not self.platform_healthy(now) or not free_space_ready
                or (not self.qualification and not self.aligned_lane(now))
                or len(self.course) != len(self.geographic) or self.global_position(now) is None
                or not self.client.server_is_ready()):
            self.get_logger().warn("Start ignored: route, camera, odometry, GPS, drive and Nav2 must be ready")
            return False
        if not self.mission.start(qualification=self.qualification):
            return False
        self.started_at = time.monotonic()
        return True

    def fail(self, reason):
        self.mission.fault()
        self.hold()
        self.get_logger().warn(reason, throttle_duration_sec=2.0)

    def hold(self):
        self.active_grid = None
        self.request = None
        if self.goal is not None or self.pending_goal is not None:
            self.generation += 1
            if self.goal is not None:
                self.goal.cancel_goal_async()
            self.goal = None
        self.publish_velocity()

    def convert_course(self, now):
        if (self.route_error or self.pending_fix is not None or len(self.course) == len(self.geographic)
                or self.global_position(now) is None or not self.converter.service_is_ready()):
            return
        lat, lon = self.geographic[len(self.course)]
        request = FromLL.Request()
        request.ll_point = GeoPoint(latitude=float(lat), longitude=float(lon), altitude=0.0)
        self.pending_fix = self.converter.call_async(request)
        self.pending_fix.add_done_callback(self.accept_point)

    def accept_point(self, future):
        self.pending_fix = None
        try:
            point = future.result().map_point
            xy = np.array((point.x, point.y))
        except Exception as exc:
            self.get_logger().warn(f"Waypoint projection unavailable: {exc}", throttle_duration_sec=2.0)
            return
        if (not np.isfinite(xy).all()
                or any(np.linalg.norm(xy-p) <= 2*self.arrival for p in self.course)):
            self.route_error = True
            self.get_logger().error("Projected course points are invalid or arrival regions overlap")
            return
        self.course.append(xy)

    def tick(self):
        now = self.now()
        if self.ros_now_previous is not None and now < self.ros_now_previous:
            self.fail("ROS clock went backwards")
        self.ros_now_previous = now
        self.convert_course(now)
        self.state.publish(String(data=self.mission.mode.name))
        self.active.publish(Bool(data=self.mission.mode in ACTIVE))
        if self.mission.mode not in ACTIVE:
            return
        if self.started_at is None or time.monotonic()-self.started_at > 360.0:
            self.fail("AutoNav time limit reached")
            return
        if not self.platform_healthy(now):
            self.fail("IMU, visual odometry or drive status became stale")
            return
        if self.raw is None or not time_fresh(now, self.raw[2], self.image_age):
            self.fail("Missing fresh metric ground observation")
            return
        position = self.global_position(now)
        if position is None and self.mission.mode is Mode.GPS:
            self.fail("GNSS solution became invalid during waypoint mode")
            return
        aligned = self.aligned_lane(now)
        new_frame = self.last_progress != self.raw[2]
        self.last_progress = self.raw[2]
        advance = position is not None and self.projected_fix != self.last_fix_processed
        if advance:
            self.last_fix_processed = self.projected_fix
            if self.mission.mode in (Mode.LANE, Mode.GPS):
                expected = (self.course[-1] if self.mission.crossed else self.course[0])
                if self.mission.mode is Mode.GPS:
                    expected = self.course[self.mission.index]
                self.arrival_count = (self.arrival_count + 1 if np.linalg.norm(position-expected)
                                      <= self.arrival else 0)
        if self.mission.mode is Mode.REACQUIRE:
            self.mission.update(np.zeros(2), self.course[:-1], self.course[-1], aligned, new_frame)
        elif advance and self.arrival_count >= 2:
            route = self.course if self.qualification else self.course[:-1]
            self.mission.update(position, route, self.course[-1], aligned, new_frame)
        mode = self.mission.mode
        if mode is not self.last_mode:
            self.hold()
            self.arrival_count = 0
            self.last_mode = mode
            self.mode_since = time.monotonic()
            self.path_stamp = None
            return
        if mode is Mode.REACQUIRE:
            self.hold()
            if time.monotonic() - self.mode_since > 4.0:
                self.fail("Lane could not be reacquired from the GPS exit")
            return
        if mode not in (Mode.LANE, Mode.GPS):
            self.hold()
            return
        if mode is Mode.LANE and not aligned:
            self.no_path("Lane observation unavailable")
            return
        snapshot = self.lane if mode is Mode.LANE else self.raw
        grid, stamp, stamp_sec = snapshot
        try:
            captured = self.pose_at(Time.from_msg(stamp))
            current = self.pose_at(Time.from_msg(self.odom.header.stamp))
            relative = pose_relative(captured, current)
            if mode is Mode.GPS:
                map_to_odom = self.tf.lookup_transform("odom", "map", Time()).transform
                waypoint = pose_from_transform(map_to_odom).apply(self.course[self.mission.index])
                target = captured.inverse(waypoint)
            else:
                target = self.target[0]
        except (TransformException, ValueError):
            self.no_path("TF unavailable for the camera observation")
            return

        if self.pending_goal is not None:
            return
        if self.path_stamp is not None and stamp_sec - self.path_stamp < 0.24 and self.goal is not None:
            return
        if not self.client.server_is_ready():
            self.no_path("Nav2 FollowPath unavailable")
            return
        path = plan(grid, self.chassis, relative, target, self.curvature, horizon=2.30)
        if path is None:
            self.no_path("No path with a clear swept chassis")
            return
        self.failed_since = None
        self.active_grid = snapshot
        self.path_stamp = stamp_sec
        self.submit(path, captured)

    def no_path(self, reason):
        self.hold()
        if self.failed_since is None:
            self.failed_since = time.monotonic()
        elif time.monotonic() - self.failed_since > 3.5:
            self.fail(reason)

    def pose_at(self, stamp):
        transform = self.tf.lookup_transform("odom", "base_link", stamp).transform
        return pose_from_transform(transform)

    def submit(self, poses, frame):
        goal = FollowPath.Goal()
        goal.controller_id = "FollowPath"
        goal.goal_checker_id = "goal_checker"
        path = RosPath()
        path.header.frame_id = "odom"
        path.header.stamp = self.get_clock().now().to_msg()
        for row in poses:
            pose = frame.compose(Pose(*row))
            message = PoseStamped()
            message.header = path.header
            message.pose.position.x, message.pose.position.y = pose.x, pose.y
            o = message.pose.orientation
            o.x, o.y, o.z, o.w = quaternion(pose.yaw)
            path.poses.append(message)
        goal.path = path
        generation = self.generation
        self.pending_goal = self.client.send_goal_async(goal)
        self.pending_goal.add_done_callback(lambda future: self.accept_goal(future, generation))

    def accept_goal(self, future, generation):
        self.pending_goal = None
        try:
            handle = future.result()
        except Exception as exc:
            self.fail(f"FollowPath failed: {exc}")
            return
        if generation != self.generation or self.mission.mode not in ACTIVE:
            if handle.accepted:
                handle.cancel_goal_async()
        elif handle.accepted:
            self.goal = handle
            handle.get_result_async().add_done_callback(lambda result: self.finish_goal(handle, result))
        else:
            self.fail("Nav2 rejected the path")

    def finish_goal(self, handle, future):
        if self.goal != handle:
            return
        self.goal = None
        self.request = None
        try:
            status = future.result().status
        except Exception as exc:
            self.fail(f"FollowPath result failed: {exc}")
            return
        if status != GoalStatus.STATUS_SUCCEEDED and self.pending_goal is None:
            self.no_path("Controller ended the path before reaching it")

    def gate(self):
        now = self.now()
        mode = self.mission.mode
        if (mode not in (Mode.LANE, Mode.GPS) or self.active_grid is None or self.goal is None
                or self.request is None or not self.platform_healthy(now)
                or not time_fresh(time.monotonic(), self.request[1], 0.16)
                or not time_fresh(now, self.active_grid[2], self.image_age)
                or (mode is Mode.GPS and self.global_position(now) is None)
                or (mode is Mode.LANE and not self.aligned_lane(now))):
            self.publish_velocity()
            return
        snapshot = self.lane if mode is Mode.LANE else self.raw
        if snapshot is None or not time_fresh(now, snapshot[2], self.image_age):
            self.publish_velocity()
            return
        grid, stamp, _ = snapshot
        request = self.request[0]
        if not math.isfinite(request.linear.x) or not math.isfinite(request.angular.z):
            self.fail("Controller returned an invalid command")
            return
        speed = min(self.speed, max(0.0, request.linear.x))
        angular = max(-speed*self.curvature, min(speed*self.curvature, request.angular.z))
        try:
            relative = pose_relative(self.pose_at(Time.from_msg(stamp)),
                                     self.pose_at(Time.from_msg(self.odom.header.stamp)))
        except (TransformException, ValueError):
            self.publish_velocity()
            return
        measured = self.odom.twist.twist
        if not all(map(math.isfinite, (measured.linear.x, measured.linear.y, measured.angular.z))):
            self.fail("Visual odometry returned invalid motion")
            return
        if abs(measured.linear.y) > .18 or abs(measured.angular.z) > 1.4:
            self.publish_velocity()
            return
        # Include time already spent since the obstacle observation.
        if command_clear(grid, self.chassis, relative, speed, angular, measured.linear.x,
                         self.reaction + (now - snapshot[2]), self.braking, measured.angular.z):
            self.publish_velocity(speed, angular)
        else:
            self.publish_velocity()

    def publish_velocity(self, speed=0.0, angular=0.0):
        msg = TwistStamped()
        msg.header.frame_id = "base_link"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.twist.linear.x = speed
        msg.twist.angular.z = angular
        self.gated.publish(msg)


def pose_relative(reference, pose):
    xy = reference.inverse((pose.x, pose.y))
    return Pose(float(xy[0]), float(xy[1]), pose.yaw-reference.yaw)


def main():
    rclpy.init()
    node = None
    try:
        node = AutoNav()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            if rclpy.ok():
                node.hold()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
