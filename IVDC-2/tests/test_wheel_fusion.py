import json
import math

import numpy as np
import pytest

from localisation.core.config import Config
from localisation.core.manager import Manager
from localisation.core.models import SensorEvent


def manager(heading=0, offset=0, mode='relative'):
    options = dict(mode=mode, wheel_enabled=True, wheel_heading_offset_rad=offset,
                   auto_calibrate=False, initial_heading_enu_deg=0 if mode=='full' else None,
                   mounting_confirmed=mode=='full')
    result = Manager(Config(**options))
    result.position_initialized = True
    result.filter_time = 1.0
    result.ekf.x[4] = heading
    result.last_gps_update = result.last_imu_time = 1.0
    # Explicitly seed the readiness gate without running stationary hardware calibration.
    result.calibration.ready = True
    return result


def wheel(timestamp, speed=0.5, distance=0.1):
    return SensorEvent('wheel', timestamp, json.dumps(dict(speed_m_s=speed,
        yaw_rate_enu_rad_s=0, distance_m=distance)))


@pytest.mark.parametrize('heading,offset,expected', [(0,0,(0.5,0)),
    (0,math.pi/2,(0,0.5)), (math.pi/2,0,(0,0.5))])
def test_wheel_velocity_rotates_into_enu_and_reduces_uncertainty(heading, offset, expected):
    m = manager(heading, offset)
    old = m.ekf.P[2:4,2:4].trace()
    assert m.process(wheel(1.05))
    m._pending_updates(1.1, np.zeros(2), 0, False)
    assert m.ekf.x[2:4] == pytest.approx(expected, abs=0.005)
    assert m.ekf.P[2:4,2:4].trace() < old
    assert m.snapshot(1.1).wheel_fresh
    assert m.snapshot(1.1).ready
    assert not m.snapshot(1.5).ready


def test_wheel_correction_changes_travel_not_commanded_pose():
    m = manager()
    m.process(wheel(1.05, 0.6))
    m._pending_updates(1.1, np.zeros(2), 0, False)
    m._advance(1.1, np.zeros(2), 0, False)
    start = m.ekf.x[0]
    m._advance(1.3, np.zeros(2), 0, False)
    assert m.ekf.x[0] - start == pytest.approx(0.12, abs=0.005)


def test_stationary_wheels_report_zero_even_if_vehicle_was_commanded():
    m = manager()
    m.process(wheel(1.05, 0))
    m._pending_updates(1.1, np.zeros(2), 0, False)
    assert np.linalg.norm(m.ekf.x[2:4]) == 0


def test_wheel_outlier_does_not_refresh_accepted_data():
    m = manager()
    m.ekf.P = np.eye(5) * 0.01
    m.process(wheel(1.05, 1000))
    m._pending_updates(1.1, np.zeros(2), 0, False)
    assert m.last_wheel_update is None
    assert not m.snapshot(1.1).ready


def test_relative_wheels_require_geographical_alignment():
    with pytest.raises(ValueError, match='heading offset'):
        Config(wheel_enabled=True)


def test_future_wheels_are_queued_and_old_wheels_not_applied():
    m = manager()
    m.process(wheel(1.2))
    m._pending_updates(1.1, np.zeros(2), 0, False)
    assert m.last_wheel_update is None
    assert len(m.pending_wheels) == 1
    m._pending_updates(1.3, np.zeros(2), 0, False)
    assert m.last_wheel_update == 1.2


def test_invalid_wheel_json_rejected():
    m = manager()
    assert not m.process(SensorEvent('wheel',1.1,'{"speed_m_s":NaN}'))
