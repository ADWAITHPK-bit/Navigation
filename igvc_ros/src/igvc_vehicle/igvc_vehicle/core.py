"""Planar geometry, short-horizon planning and course state independent of ROS."""

from dataclasses import dataclass
from enum import Enum, auto
import math
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Pose:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    def apply(self, points):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.asarray(points) @ np.array([[c, s], [-s, c]]) + (self.x, self.y)

    def inverse(self, points):
        return Pose(yaw=-self.yaw).apply(np.asarray(points) - (self.x, self.y))

    def compose(self, pose):
        x, y = self.apply((pose.x, pose.y))
        return Pose(float(x), float(y), wrap(self.yaw + pose.yaw))


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def quaternion(yaw):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def euler(q):
    x, y, z, w = (q.x, q.y, q.z, q.w)
    norm = math.sqrt(x*x + y*y + z*z + w*w)
    if not math.isfinite(norm) or abs(norm - 1.0) > 0.05:
        raise ValueError("Invalid orientation quaternion")
    x, y, z, w = (x/norm, y/norm, z/norm, w/norm)
    return (
        math.atan2(2*(w*x + y*z), 1 - 2*(x*x + y*y)),
        math.asin(max(-1.0, min(1.0, 2*(w*y - z*x)))),
        math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)),
    )


def body_tilt(orientation, mount):
    def rotation(angles):
        cr, cp, cy = np.cos(angles)
        sr, sp, sy = np.sin(angles)
        return np.array([
            [cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
            [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
            [-sp, cp*sr, cp*cr],
        ])
    body = rotation(euler(orientation)) @ rotation(mount).T
    return math.atan2(body[2, 1], body[2, 2]), math.asin(float(np.clip(-body[2, 0], -1, 1)))


def load_course(filename):
    data = json.loads(Path(filename).read_text(encoding="utf-8-sig"))
    if set(data) == {"qualification_waypoint"}:
        points = [data["qualification_waypoint"]]
    else:
        crossing = data.get("crossing")
        if not isinstance(crossing, list) or len(crossing) != 4:
            raise ValueError("Specify GPS entry, two crossing waypoints and exit in travel order")
        points = [*crossing, data["finish"]]
    for point in points:
        if (not isinstance(point, list) or len(point) != 2
                or not all(type(v) in (int, float) and math.isfinite(v) for v in point)
                or not -90 <= point[0] <= 90 or not -180 <= point[1] <= 180):
            raise ValueError("Course points must be [latitude, longitude]")
    if len({tuple(point) for point in points}) != len(points):
        raise ValueError("Course points must be distinct")
    return points


def time_fresh(now, stamp, limit):
    return math.isfinite(stamp) and 0.0 <= now - stamp <= limit


def arc(start, distance, curvature):
    distance = np.asarray(distance)
    turn = distance * curvature
    # Stable at zero curvature.
    x = distance * np.sinc(turn / np.pi)
    y = distance * np.sin(turn / 2) * np.sinc(turn / (2*np.pi))
    positions = start.apply(np.column_stack((x, y)))
    return np.column_stack((positions, start.yaw + turn))


@dataclass(frozen=True)
class Chassis:
    front: float
    rear: float
    half_width: float
    margin: float

    def __post_init__(self):
        if not all(math.isfinite(v) and 0 < v <= 2 for v in vars(self).values()):
            raise ValueError("Chassis dimensions and margin must be positive metres")

    def samples(self, step, padded):
        pad = self.margin if padded else 0.0
        x = np.linspace(-self.rear-pad, self.front+pad,
                        math.ceil((self.front+self.rear+2*pad)/step)+1)
        y = np.linspace(-self.half_width-pad, self.half_width+pad,
                        math.ceil(2*(self.half_width+pad)/step)+1)
        return np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)


@dataclass
class Grid:
    """ROS row-major XY layout, with -1 unknown, 0 free and 100 blocked."""

    cells: np.ndarray
    resolution: float
    origin: tuple

    def __post_init__(self):
        if self.cells.ndim != 2 or not self.cells.size or (
                not math.isfinite(self.resolution) or self.resolution <= 0):
            raise ValueError("Invalid occupancy grid")

    def sample(self, points):
        xy = np.floor((points - np.asarray(self.origin)) / self.resolution).astype(int)
        x, y = xy[..., 0], xy[..., 1]
        h, w = self.cells.shape
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        values = self.cells[np.clip(y, 0, h-1), np.clip(x, 0, w-1)]
        return np.where(inside, values, -1)

    def centers(self):
        y, x = np.indices(self.cells.shape)
        return (np.stack((x, y), axis=-1) + 0.5) * self.resolution + self.origin


def clear_poses(grid, poses, chassis, current):
    """Exempt the current envelope from unknown checks only; never exempt hits."""
    offsets = chassis.samples(grid.resolution * 0.65, True)
    c, s = np.cos(poses[:, 2:3]), np.sin(poses[:, 2:3])
    x, y = offsets.T
    points = np.stack((poses[:, 0:1] + c*x - s*y, poses[:, 1:2] + s*x + c*y), axis=-1)
    values = grid.sample(points)
    relative = current.inverse(points)
    epsilon = 1e-8
    already_occupied = ((relative[..., 0] >= -chassis.rear-chassis.margin-epsilon)
                        & (relative[..., 0] <= chassis.front+chassis.margin+epsilon)
                        & (np.abs(relative[..., 1]) <= chassis.half_width+chassis.margin+epsilon))
    return np.all((values == 0) | ((values == -1) & already_occupied), axis=1)


def command_clear(grid, chassis, current, speed, angular, measured_speed,
                  reaction, braking, measured_angular=0.0):
    if not all(map(math.isfinite, (speed, angular, measured_speed, reaction, braking,
                                   measured_angular))):
        return False
    if speed <= 0 or measured_speed < -0.04 or braking <= 0 or reaction <= 0:
        return False
    v = max(speed, measured_speed)
    distance = v*reaction + v*v/(2*braking)
    samples = np.linspace(0.0, distance, max(2, math.ceil(distance/(grid.resolution*0.45))+1))
    # Check commanded and conservative straight braking envelopes.
    curvatures = (angular/speed, 0.0)
    if measured_speed > 0.15:
        curvatures += (measured_angular/measured_speed,)
    return all(np.all(clear_poses(grid, arc(current, samples, k), chassis, current))
               for k in curvatures)


def plan(grid, chassis, current, target, max_curvature, horizon):
    """Evaluate forward bends and turn/counterturn paths. Retain clear prefixes."""
    if horizon < 0.35 or max_curvature <= 0:
        return None
    step = min(0.10, grid.resolution * 0.65)
    count = math.ceil(horizon/step)
    distance = horizon/count
    first = max(1, round(count*0.30))
    segment_counts = (first, first, count-2*first)
    profiles = [(0., 0., 0.)]
    for direction in (-1, 1):
        profiles.extend(tuple(direction*k for k in profile) for profile in [
            (.25, .25, .25), (.50, .50, .50), (.75, .75, .75), (1., 1., 1.),
            (.50, .25, -.50), (.75, -.25, -.75), (.75, .25, -.75),
            (.75, .50, -.75), (1., -.75, -.25), (1., -.25, -.50),
            (1., 0., -.75), (.75, -.75, 0.),
        ])
    paths = []
    for profile in profiles:
        pose = current
        segments = [np.array([[pose.x, pose.y, pose.yaw]])]
        for fraction, steps in zip(profile, segment_counts):
            segment = arc(pose, np.arange(1, steps+1)*distance, fraction*max_curvature)
            segments.append(segment)
            pose = Pose(*segment[-1])
        paths.append(np.vstack(segments))
    all_paths = np.asarray(paths)
    valid = clear_poses(grid, all_paths.reshape(-1, 3), chassis, current)
    longest = np.cumprod(valid.reshape(all_paths.shape[:2]), axis=1).sum(axis=1)
    best = None
    best_score = -math.inf
    initial_distance = np.linalg.norm(np.asarray(target) - (current.x, current.y))
    for path, length in zip(paths, longest):
        if length < 2 or distance * (length-1) < 0.40:
            continue
        candidate = path[:length]
        goal_distance = np.linalg.norm(candidate[-1, :2] - target)
        progress = initial_distance - goal_distance
        if progress <= 0.05:
            continue
        turns = np.abs(np.diff(candidate[:, 2])).sum()
        score = progress - 0.20*turns
        if score > best_score:
            best, best_score = candidate, score
    return best


class Mode(Enum):
    DISARMED = auto()
    LANE = auto()
    GPS = auto()
    REACQUIRE = auto()
    FINISHED = auto()
    FAULT = auto()


class Mission:
    def __init__(self, arrival, acquire_frames):
        self.arrival = arrival
        self.acquire_frames = acquire_frames
        self.mode = Mode.DISARMED
        self.index = 0
        self.reacquired = 0
        self.crossed = False
        self.qualification = False

    def start(self, qualification=False):
        if self.mode is not Mode.DISARMED:
            return False
        self.qualification = qualification
        self.mode = Mode.GPS if qualification else Mode.LANE
        return True

    def fault(self):
        if self.mode not in (Mode.DISARMED, Mode.FINISHED):
            self.mode = Mode.FAULT

    def update(self, position, route, finish, lane_ready, new_frame):
        if self.mode is Mode.LANE:
            if self.crossed:
                if np.linalg.norm(position - finish) <= self.arrival:
                    self.mode = Mode.FINISHED
            elif np.linalg.norm(position - route[0]) <= self.arrival:
                self.mode = Mode.GPS
                self.index = 1
        elif self.mode is Mode.GPS:
            if np.linalg.norm(position - route[self.index]) <= self.arrival:
                self.index += 1
                if self.index == len(route):
                    self.mode = Mode.FINISHED if self.qualification else Mode.REACQUIRE
        elif self.mode is Mode.REACQUIRE and new_frame:
            self.reacquired = self.reacquired + 1 if lane_ready else 0
            if self.reacquired >= self.acquire_frames:
                self.crossed = True
                self.mode = Mode.LANE
        return self.mode
