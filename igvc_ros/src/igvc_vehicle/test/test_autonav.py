import json
import math

import numpy as np
import pytest

from igvc_vehicle.core import Chassis, Grid, Mission, Mode, Pose, arc, clear_poses
from igvc_vehicle.core import command_clear, load_course, plan, time_fresh


def world():
    return Grid(np.zeros((140, 140), dtype=np.int8), .05, (-1.0, -3.5))


def set_area(grid, x0, x1, y0, y1, value):
    x, y = grid.centers().transpose(2, 0, 1)
    grid.cells[(x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)] = value


def test_coordinate_conventions_and_arc():
    pose = Pose(4, 2, math.pi/2)
    np.testing.assert_allclose(pose.apply([(1, 0), (0, 1)]), [[4, 3], [3, 2]], atol=1e-8)
    np.testing.assert_allclose(pose.inverse(pose.apply([[3, 2]])), [[3, 2]], atol=1e-8)
    np.testing.assert_allclose(arc(Pose(), [0, math.pi/2], 1)[-1], [1, 1, math.pi/2])
    np.testing.assert_allclose(arc(pose, [1], 0)[0], [4, 3, math.pi/2])


def test_lane_constraints_around_barrel_and_blocked_path():
    grid = world()
    chassis = Chassis(.34, .32, .22, .08)
    set_area(grid, -1, 6, 1.25, 4, 100)
    set_area(grid, -1, 6, -4, -1.25, 100)
    set_area(grid, 1.4, 1.8, -.23, .23, 100)
    result = plan(grid, chassis, Pose(), (3.0, 0.0), 1.05, 2.30)
    assert result[-1, 0] > 1.55
    assert np.all(clear_poses(grid, result, chassis, Pose()))
    set_area(grid, .35, .75, -1.25, 1.25, 100)
    assert plan(grid, chassis, Pose(), (3.0, 0.0), 1.05, 2.30) is None


def test_unknown_and_full_footprint_braking():
    grid = world()
    chassis = Chassis(.38, .32, .28, .06)
    set_area(grid, -1, 0, -4, 4, -1)
    assert command_clear(grid, chassis, Pose(), .52, 0, .50, .30, .75)
    set_area(grid, .60, .80, .26, .34, 100)
    assert not command_clear(grid, chassis, Pose(), .52, 0, .50, .30, .75)
    set_area(grid, .60, .80, .26, .34, -1)
    assert not command_clear(grid, chassis, Pose(), .52, 0, .50, .30, .75)
    assert not command_clear(grid, chassis, Pose(), 0, .4, .0, .30, .75)


def test_handoff_requires_ordered_waypoints_and_consecutive_frames():
    mission = Mission(0.35, acquire_frames=3)
    route = np.array([[2, 0], [4, 0], [6, 0], [8, 0]])
    finish = np.array([12, 0])
    assert mission.start()
    assert mission.update(route[0], route, finish, True, True) is Mode.GPS
    assert mission.update(route[2], route, finish, False, True) is Mode.GPS
    assert mission.index == 1
    for point in route[1:]:
        mission.update(point, route, finish, False, True)
    assert mission.mode is Mode.REACQUIRE
    for ready, fresh in [(True, True), (True, False), (False, True), (True, True), (True, True)]:
        assert mission.update(route[-1], route, finish, ready, fresh) is Mode.REACQUIRE
    assert mission.update(route[-1], route, finish, True, True) is Mode.LANE
    assert mission.update(finish, route, finish, True, True) is Mode.FINISHED
    assert not mission.start()


def test_fault_latches_and_input_freshness():
    mission = Mission(.5, 3)
    assert mission.start()
    mission.fault()
    assert not mission.start()
    assert not time_fresh(8, 9, .5)
    assert not time_fresh(8, float("nan"), .5)
    assert not time_fresh(8, 7.49, .5)
    assert time_fresh(8, 7.50, .5)


def test_invalid_and_reversed_route(tmp_path):
    course = tmp_path / "course.json"
    points = [[42.0+i/10000, -83.0] for i in range(5)]
    course.write_text(json.dumps({"crossing": list(reversed(points[:4])), "finish": points[4]}))
    assert load_course(course)[0] == points[3]
    course.write_text(json.dumps({"crossing": points[:4], "finish": points[2]}))
    with pytest.raises(ValueError, match="distinct"):
        load_course(course)


def test_single_qualification_waypoint_uses_gps_mode(tmp_path):
    course = tmp_path / "qualification.json"
    course.write_text(json.dumps({"qualification_waypoint": [42.0, -83.0]}))
    assert load_course(course) == [[42.0, -83.0]]
    mission = Mission(.5, 3)
    assert mission.start(qualification=True)
    target = np.array([4.0, 0.0])
    assert mission.update(np.array([0.0, 0.0]), [target], target, False, True) is Mode.GPS
    assert mission.update(target, [target], target, False, True) is Mode.FINISHED
