import json
import math
from types import SimpleNamespace

import pytest

from hardware.serial_drive import DriveConfig, SerialDrive, WheelOdometry, wheel_targets


def config(**values):
    return DriveConfig(**(dict(port='test', wheel_radius_m=0.1, track_width_m=0.5,
                              ticks_per_wheel_revolution=1000, max_wheel_rad_s=10.0) | values))


class Transport:
    def __init__(self):
        self.writes = []
        self.closed = False

    def write(self, value):
        self.writes.append(value.decode())
        return len(value)

    def close(self):
        self.closed = True


def drive():
    now = [1.0]
    transport = Transport()
    adapter = SerialDrive(config(), transport=transport, clock=lambda: now[0], start_reader=False)
    return adapter, transport, now


def ready(adapter):
    adapter.process_feedback(f'E,{adapter._seq},1000,0,0,0,1')
    adapter.process_feedback(f'E,{adapter._seq},1050,0,0,0,1')


def test_forward_and_right_turn_signs_and_saturation():
    assert wheel_targets(0.5, 0, config()) == (5, 5)
    left, right = wheel_targets(0.5, 0.8, config())
    assert left > right > 0
    assert wheel_targets(2, 0, config()) == (10, 10)
    left, right = wheel_targets(2, 1, config())
    assert left == 10 and right / left == pytest.approx(1.75 / 2.25)


@pytest.mark.parametrize('values', [dict(wheel_radius_m=None), dict(track_width_m=0),
    dict(ticks_per_wheel_revolution=True), dict(command_timeout_s=1),
    dict(left_encoder_sign=0), dict(max_wheel_rad_s=float('nan'))])
def test_invalid_hardware_config(values):
    with pytest.raises(ValueError):
        config(**values)


def test_measured_speed_distance_and_right_yaw():
    odom = WheelOdometry(config())
    assert odom.update(1000, 0, 0) is None
    observation = odom.update(1100, 100, 50)
    assert observation['speed_m_s'] == pytest.approx(0.075 * 2 * math.pi)
    assert observation['distance_m'] == pytest.approx(0.0075 * 2 * math.pi)
    assert observation['yaw_rate_enu_rad_s'] < 0


def test_tick_and_controller_time_wrap():
    odom = WheelOdometry(config())
    odom.update(2**32 - 50, 2**31 - 5, 2**31 - 5)
    result = odom.update(50, -2**31 + 5, -2**31 + 5)
    assert result['speed_m_s'] == pytest.approx(10 * 2 * math.pi * 0.1 / 1000 / 0.1)


@pytest.mark.parametrize('sample', [(1000, 0, 0), (900, 0, 0), (1400, 0, 0), (1050, 100000, 0)])
def test_encoder_reset_stale_repeat_and_jump_rejected(sample):
    odom = WheelOdometry(config())
    odom.update(1000, 0, 0)
    with pytest.raises(ValueError):
        odom.update(*sample)


def test_startup_zero_fresh_feedback_movement_and_shutdown():
    adapter, transport, now = drive()
    assert ',0.000000,0.000000,200\n' in transport.writes[0]
    assert not adapter.health()[0]
    ready(adapter)
    observations = []
    adapter.set_feedback_callback(lambda raw: observations.append(json.loads(raw)))
    adapter.send(SimpleNamespace(linear_m_s=0.5, angular_rad_s=0.8))
    assert ',7.000000,3.000000,200\n' in transport.writes[-1]
    adapter.process_feedback(f'E,{adapter._seq},1100,5,3,0,1')
    assert observations[0]['speed_m_s'] > 0
    adapter.close()
    assert transport.closed
    assert ',0.000000,0.000000,200\n' in transport.writes[-1]


def test_stale_feedback_blocks_motion_and_latches_zero():
    adapter, transport, now = drive()
    ready(adapter)
    now[0] += 0.31
    with pytest.raises(RuntimeError, match='stale'):
        adapter.send(SimpleNamespace(linear_m_s=0.4, angular_rad_s=0))
    assert ',0.000000,0.000000,200\n' in transport.writes[-1]
    ready(adapter)
    assert not adapter.health()[0]


def test_telemetry_without_ack_is_not_healthy():
    adapter, transport, now = drive()
    ready(adapter)
    adapter.send(SimpleNamespace(linear_m_s=0.5, angular_rad_s=0))
    now[0] += 0.31
    adapter.process_feedback('E,1,1100,5,5,0,1')
    assert adapter.health() == (False, 'motor command acknowledgement stale')


@pytest.mark.parametrize('line', ['garbage', 'E,1,1100,0,0,2,1', 'E,1,1100,0,0,0,2',
                                  'E,999,1100,0,0,0,1'])
def test_faults_and_bad_feedback_latch_stop(line):
    adapter, transport, now = drive()
    ready(adapter)
    adapter.process_feedback(line)
    assert not adapter.health()[0]
    assert ',0.000000,0.000000,200\n' in transport.writes[-1]


def test_nonfinite_command_stops():
    adapter, transport, now = drive()
    ready(adapter)
    with pytest.raises(ValueError):
        adapter.send(SimpleNamespace(linear_m_s=float('nan'), angular_rad_s=0))
    assert ',0.000000,0.000000,200\n' in transport.writes[-1]


def test_close_releases_serial_even_if_zero_write_fails():
    adapter, transport, now = drive()
    def broken_write(value):
        raise OSError('cable unplugged')
    transport.write = broken_write
    with pytest.raises(OSError):
        adapter.close()
    assert transport.closed


def test_finite_inputs_cannot_overflow_into_nonfinite_wheel_commands():
    with pytest.raises(ValueError, match='overflow'):
        wheel_targets(1e308, 1e308, config())
