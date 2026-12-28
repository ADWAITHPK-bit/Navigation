"""ROS message adapters shared by perception and navigation."""

import numpy as np
from nav_msgs.msg import OccupancyGrid

from .core import Grid, Pose, euler


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def pose_from_transform(transform):
    return Pose(transform.translation.x, transform.translation.y, euler(transform.rotation)[2])


def encode_grid(grid, frame, stamp):
    msg = OccupancyGrid()
    msg.header.frame_id = frame
    msg.header.stamp = stamp
    msg.info.resolution = grid.resolution
    msg.info.height, msg.info.width = grid.cells.shape
    msg.info.origin.position.x, msg.info.origin.position.y = (float(x) for x in grid.origin)
    msg.info.origin.orientation.w = 1.0
    msg.data = grid.cells.reshape(-1).tolist()
    return msg


def decode_grid(msg):
    height, width = msg.info.height, msg.info.width
    if not (0 < height <= 256 and 0 < width <= 256 and height*width == len(msg.data)):
        raise ValueError("Occupancy grid dimensions differ from its payload")
    cells = np.asarray(msg.data, dtype=np.int8).reshape(height, width)
    if not np.isin(cells, (-1, 0, 100)).all():
        raise ValueError("Unexpected occupancy data")
    p = msg.info.origin.position
    if not np.isfinite((p.x, p.y)).all() or not 0.015 <= msg.info.resolution <= 0.15:
        raise ValueError("Invalid grid geometry")
    return Grid(cells, msg.info.resolution, (p.x, p.y))
