"""IGVC course state and local motion planning in the camera ground frame."""

from enum import Enum, auto
import math

import numpy as np

from pathfinder import Pathfinder, PathfinderConfig
from vehicle import PurePursuit, Twist


class CourseMode(Enum):
    LANE = auto()
    WAYPOINT = auto()
    REACQUIRE_LANE = auto()


def waypoint_in_body(east, north, state, start_heading_enu):
    """Convert an ENU waypoint to metres right and forward of the robot."""
    heading = state.heading
    if state.heading_reference == "relative":
        heading += start_heading_enu
    de, dn = east - state.east, north - state.north
    c, s = math.cos(heading), math.sin(heading)
    return s * de - c * dn, c * de + s * dn


class AutoNav:
    def __init__(self, vehicle_config, *, route=None, start_heading_enu=None,
                 arrival_radius_m=1.0):
        self.route = route
        self.start_heading_enu = start_heading_enu
        self.arrival_radius_m = arrival_radius_m
        self.mode = CourseMode.LANE
        self.target_index = 0
        self.enu_waypoints = None
        self.follower = PurePursuit(vehicle_config)
        self.gps_planner = Pathfinder(PathfinderConfig(
            x_min_m=-3.05, x_max_m=3.05, y_min_m=-0.05, y_max_m=4.05,
            cell_m=0.10, start_clear_radius_m=0.0,
        ))

    def _target(self, state, origin):
        if self.enu_waypoints is None:
            self.enu_waypoints = [origin.convert(lat, lon, 0.0)[:2]
                                  for lat, lon in self.route]
        x, y = waypoint_in_body(
            *self.enu_waypoints[self.target_index], state, self.start_heading_enu
        )
        if math.hypot(x, y) > self.arrival_radius_m:
            return x, y
        if self.mode is CourseMode.LANE:
            self.mode = CourseMode.WAYPOINT
        self.target_index += 1
        if self.target_index == len(self.enu_waypoints):
            self.mode = CourseMode.REACQUIRE_LANE
            return None
        return waypoint_in_body(
            *self.enu_waypoints[self.target_index], state, self.start_heading_enu
        )

    def _waypoint_path(self, target, hazards, hfov):
        planner = self.gps_planner
        x, y = target
        slope = math.tan(min(hfov * 0.40, math.radians(35)))
        if y <= 0 or abs(x) > y * slope:
            return None, None
        scale = min(1.0, 3.8 / math.hypot(x, y))
        goal = x * scale, y * scale
        cfg = planner.cfg
        xs = cfg.x_min_m + (np.arange(planner.nx) + 0.5) * cfg.cell_m
        ys = cfg.y_min_m + (np.arange(planner.ny) + 0.5) * cfg.cell_m
        mask = abs(xs[None, :]) <= np.maximum(0.15, ys[:, None] * slope)
        return planner.plan((0.0, 0.0), goal, hazards, lane_mask=mask), mask

    def step(self, lane_path, lane_planner, lane_mask, hazards, hfov,
             state=None, origin=None):
        if self.route is not None:
            if (state is None or origin is None or not state.ready
                    or not state.gps_fresh or not state.imu_fresh
                    or not all(map(math.isfinite, (state.east, state.north, state.heading)))
                    or state.heading_reference not in ("relative", "geographical_enu")
                    or (state.heading_reference == "relative" and self.start_heading_enu is None)):
                return None, "WAITING FOR GPS/IMU", Twist()
            target = None
            if self.mode in (CourseMode.LANE, CourseMode.WAYPOINT) and (
                    self.target_index < len(self.route)):
                target = self._target(state, origin)
            if self.mode is CourseMode.WAYPOINT:
                path, mask = self._waypoint_path(target, hazards, hfov)
                return self._follow(path, self.gps_planner, mask, hazards, state, "GPS WAYPOINT")

        if self.mode is CourseMode.REACQUIRE_LANE:
            if lane_path is None or lane_path.blocked:
                return lane_path, "WAITING TO REACQUIRE LANE", Twist()
            self.mode = CourseMode.LANE
        return self._follow(lane_path, lane_planner, lane_mask, hazards, state, "LANE")

    def _follow(self, path, planner, mask, hazards, state, label):
        if path is None or path.blocked or len(path.points) < 2:
            return path, f"{label}: BLOCKED OR OUT OF VIEW", Twist()

        start = path.points[0]
        if not planner.line_free((0.0, 0.0), start, hazards):
            return path, f"{label}: APPROACH BLOCKED", Twist()
        points = path.points if start == (0.0, 0.0) else [(0.0, 0.0), *path.points]
        speed = state.speed if state is not None and state.ready else None
        command = self.follower.compute(points, hazards, measured_speed_m_s=speed)
        if not self._command_clear(command, planner, mask, start[1], hazards):
            return path, f"{label}: STEERING ARC BLOCKED", Twist()
        status = "TRACKING" if command.linear_m_s > 0 else "HOLD"
        return path, f"{label}: {status}", command

    @staticmethod
    def _command_clear(command, planner, mask, first_observed_y, hazards):
        """Check the first second of pursuit against the current allowed grid."""
        if command.linear_m_s <= 0:
            return command.angular_rad_s == 0
        previous = (0.0, 0.0)
        x = y = heading = 0.0
        for _ in range(20):
            step = 0.05
            midpoint = heading + command.angular_rad_s * step / 2
            x += command.linear_m_s * step * math.sin(midpoint)
            y += command.linear_m_s * step * math.cos(midpoint)
            heading += command.angular_rad_s * step
            if not planner.line_free(previous, (x, y), hazards):
                return False
            # Before the first visible lane row, keep within that row's corridor.
            ix, iy = planner.world_to_cell(x, max(y, first_observed_y))
            if not planner._in_bounds(ix, iy) or not mask[iy, ix]:
                return False
            previous = x, y
        return True
