"""Immutable sensor and output records. Times are host monotonic reception seconds."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class GPSMeasurement:
    timestamp: float
    latitude: float
    longitude: float
    altitude: float
    fix_quality: int
    satellites: int
    hdop: float
    utc_time: str
    raw: str

@dataclass(frozen=True)
class IMUMeasurement:
    timestamp: float
    yaw: float
    roll: float
    pitch: float
    gyro: tuple
    accel: tuple
    raw: str

@dataclass(frozen=True)
class SensorEvent:
    sensor: str
    timestamp: float
    raw: str

@dataclass(frozen=True)
class LocalizationState:
    east: float
    north: float
    velocity_east: float
    velocity_north: float
    heading: float
    heading_reference: str
    timestamp: float
    covariance: tuple
    gps_fresh: bool
    imu_fresh: bool
    gps_status: str
    imu_status: str
    ready: bool
    wheel_fresh: bool = False
    wheel_status: str = 'not configured'
    wheel_distance_m: float = 0.0

    @property
    def speed(self):
        return math.hypot(self.velocity_east, self.velocity_north)

    def pose(self):
        """(x East, y North, heading rad, speed m/s, epoch, covariance). Check ready/reference!"""
        return (self.east, self.north, self.heading, self.speed, self.timestamp, self.covariance)
