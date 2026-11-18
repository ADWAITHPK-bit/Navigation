"""Strict GGA parser, independent of hardware. A checksum is required."""
import math
import re
from .models import GPSMeasurement

def nmea_checksum(payload):
    checksum = 0
    for char in payload:
        checksum ^= ord(char)
    return f'${payload}*{checksum:02X}'

def _coordinate(value, hemisphere, latitude):
    width = 2 if latitude else 3
    if not re.fullmatch('\\d{' + str(width + 2) + '}(?:\\.\\d+)?', value):
        raise ValueError('Invalid NMEA coordinate')
    degrees, minutes = (int(value[:width]), float(value[width:]))
    limit = 90 if latitude else 180
    if minutes >= 60 or degrees > limit or (degrees == limit and minutes != 0):
        raise ValueError('Coordinate outside limits')
    if hemisphere not in (('N', 'S') if latitude else ('E', 'W')):
        raise ValueError('Missing hemisphere')
    result = degrees + minutes / 60
    return -result if hemisphere in ('S', 'W') else result

def parse_gga(line, timestamp, config):
    try:
        if not math.isfinite(timestamp) or not line.startswith('$'):
            return None
        payload, check = line.strip()[1:].split('*')
        if len(check) != 2 or nmea_checksum(payload)[-2:] != check.upper():
            return None
        p = payload.split(',')
        if len(p) < 15 or not re.fullmatch('[A-Z]{2}GGA', p[0]):
            return None
        if not re.fullmatch('\\d{6}(?:\\.\\d+)?', p[1]):
            return None
        hour, minute, second = (int(p[1][:2]), int(p[1][2:4]), float(p[1][4:]))
        if hour >= 24 or minute >= 60 or second >= 61:
            return None
        quality, satellites, hdop = (int(p[6]), int(p[7]), float(p[8]))
        lat = _coordinate(p[2], p[3], True)
        lon = _coordinate(p[4], p[5], False)
        alt = float(p[9])
        if quality not in config.allowed_fix_qualities or satellites < config.min_satellites or (not math.isfinite(hdop)) or (not 0 < hdop <= config.max_hdop) or (not math.isfinite(alt)) or (p[10] != 'M'):
            return None
        return GPSMeasurement(timestamp, lat, lon, alt, quality, satellites, hdop, p[1], line)
    except (ValueError, IndexError, OverflowError):
        return None
'Nine-field CSV parsing, stationary calibration and sensor-to-body rotation.'
from collections import deque
import math
import numpy as np
from .models import IMUMeasurement
from .coordinates import wrap

def parse_imu(line, timestamp):
    try:
        values = tuple(map(float, line.strip().split(',')))
        if len(values) != 9 or not all((math.isfinite(v) for v in values + (timestamp,))):
            return None
        yaw, roll, pitch, gx, gy, gz, ax, ay, az = values
        if abs(roll) > math.pi or abs(pitch) > math.pi / 2 + 0.05:
            return None
        return IMUMeasurement(timestamp, wrap(yaw), roll, pitch, (gx, gy, gz), (ax, ay, az), line)
    except (ValueError, OverflowError):
        return None

def attitude(yaw, roll, pitch):
    """R_reference_from_sensor = Rz(yaw) Ry(pitch) Rx(roll), SparkFun convention."""
    c, s, cp, sp, cr, sr = (math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll))
    return np.array([[c * cp, c * sp * sr - s * cr, c * sp * cr + s * sr], [s * cp, s * sp * sr + c * cr, s * sp * cr - c * sr], [-sp, cp * sr, cp * cr]])

def body_observation(m, config, calibration):
    mounting = np.asarray(config.body_from_sensor)
    r_ref_body = attitude(m.yaw, m.roll, m.pitch) @ mounting.T
    yaw = math.atan2(r_ref_body[1, 0], r_ref_body[0, 0])
    pitch = math.asin(float(np.clip(-r_ref_body[2, 0], -1, 1)))
    roll = math.atan2(r_ref_body[2, 1], r_ref_body[2, 2])
    accel = mounting @ (np.asarray(m.accel) - calibration.accel_bias)
    omega = mounting @ (np.asarray(m.gyro) - calibration.gyro_bias)
    yaw_rate = (omega[1] * math.sin(roll) + omega[2] * math.cos(roll)) / max(math.cos(pitch), 1e-06)
    return (yaw, roll, pitch, accel, yaw_rate)
