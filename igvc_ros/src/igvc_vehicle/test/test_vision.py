import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from igvc_vehicle.vision import CameraGeometry, LaneInference, VisualOdom


@pytest.fixture
def calibration(tmp_path):
    file = tmp_path / "test.json"
    config = {
        "image_size": [128, 128],
        "intrinsics": [[100, 0, 64], [0, 100, 64], [0, 0, 1]],
        "distortion": [0]*5,
        "image_to_ground": [[.05, 0, .025], [0, .05, -3.175], [0, 0, 1]],
        "resolution_m": .05, "grid_origin_m": [0.0, -3.2], "grid_shape": [128, 128],
        "max_tilt_rad": .15, "hood_roi": [0, 0, 0, 0], "validated_for_motion": False,
        "floor_lab_ranges": [[[32, 125, 125], [114, 131, 131]]],
    }
    file.write_text(json.dumps(config))
    return CameraGeometry(file)


def test_painted_hazard_and_occlusion(calibration):
    ground = np.full((128, 128, 3), 64, dtype=np.uint8)
    cv2.circle(ground, (30, 64), 6, (255, 255, 255), -1)
    grid, _ = calibration.occupancy(ground)
    assert grid.cells[64, 25] == 100
    assert grid.cells[64, 15] == 0
    assert grid.cells[64, 45] == -1


def test_two_projected_boundaries(calibration):
    grid, _ = calibration.occupancy(np.full((128, 128, 3), 64, dtype=np.uint8))
    left = {"nodes": [(94, column) for column in range(10, 95, 10)]}
    right = {"nodes": [(32, column) for column in range(10, 95, 10)]}
    corridor, target = calibration.lane_grid(grid, left, right)
    assert abs(target[1]) < 0.1
    assert corridor.cells[64, 50] == 0
    assert corridor.cells[104, 50] == 100
    assert calibration.lane_grid(grid, left, None) is None
    assert calibration.lane_grid(grid, right, left) is None
    sparse_left = {"nodes": left["nodes"][::4]}
    sparse_right = {"nodes": right["nodes"][::4]}
    assert calibration.lane_grid(grid, sparse_left, sparse_right) is not None


def test_visual_odometry_sign_and_loss(calibration):
    old = np.random.default_rng(22).integers(4, 250, (128, 128), dtype=np.uint8)
    old = cv2.GaussianBlur(old, (3, 3), 0)
    moved = cv2.warpAffine(old, np.float32([[1, 0, -2], [0, 1, 0]]), (128, 128))
    floor = np.ones(old.shape, dtype=bool)
    odom = VisualOdom(calibration)
    assert odom.update(old, floor, 1.0) is None
    pose, twist = odom.update(moved, floor, 1.2)
    assert pose.x == pytest.approx(.10, abs=.02)
    assert twist[0] == pytest.approx(.50, abs=.08)
    assert odom.update(moved, floor, 2.1) is None
    assert odom.update(moved, floor, 2.3) is None
    assert odom.lost


def test_packaged_lane_model_loads():
    model = Path(__file__).resolve().parents[1] / "igvc_vehicle/model/v2_best.onnx"
    detector = LaneInference(model, threads=2)
    assert detector.process(np.zeros((480, 640, 3), np.uint8), (0, 0, 0, 0)) == (None, None)
