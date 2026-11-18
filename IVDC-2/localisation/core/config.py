from dataclasses import dataclass, asdict
from pathlib import Path
import json, math
import numpy as np
ROOT = Path(__file__).resolve().parent.parent

def output(value):
    p = (ROOT / value).resolve()
    if not p.is_relative_to(ROOT) or p == ROOT:
        raise ValueError('All outputs must be new files inside the localization project')
    return p

@dataclass(frozen=True)
class Config:
    mode: str = 'relative'
    stationary: bool = False
    gps_port: str = 'COM3'
    gps_baud: int = 9600
    imu_port: str = 'COM6'
    imu_baud: int = 115200
    origin_samples: int = 8
    bias_samples: int = 30
    settle_seconds: float = 2.0
    calibration_max_accel: float = 0.8
    calibration_max_gyro: float = 0.08
    calibration_accel_std: float = 0.1
    calibration_gyro_std: float = 0.015
    calibration_yaw_span: float = 0.08
    calibration_max_gap: float = 0.5
    accel_bias: tuple = (0.0, 0.0, 0.0)
    gyro_bias: tuple = (0.0, 0.0, 0.0)
    auto_calibrate: bool = True
    initial_heading_enu_deg: float | None = None
    mounting_confirmed: bool = False
    body_from_sensor: tuple = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    max_tilt_deg: float = 15.0
    gps_std: float = 2.0
    use_hdop: bool = False
    max_hdop: float = 8.0
    min_satellites: int = 4
    allowed_fix_qualities: tuple = (1, 2, 4, 5)
    accel_noise_density: float = 0.8
    gyro_noise_density: float = 0.04
    gap_accel_noise_density: float = 2.0
    gap_gyro_noise_density: float = 0.5
    yaw_std: float = math.radians(8)
    zupt_std: float = 0.05
    initial_variances: tuple = (9.0, 9.0, 4.0, 4.0, math.radians(15) ** 2)
    gps_gate: float = -2 * math.log(0.001)
    yaw_gate: float = 25.0
    max_imu_gap: float = 0.5
    max_predict_step: float = 0.1
    gps_stale_seconds: float = 3.0
    imu_stale_seconds: float = 1.0
    max_queue_age: float = 2.0
    queue_size: int = 2048
    reconnect_seconds: float = 2.0
    anchor_enabled: bool = False
    anchor_constraint_std: float = 0.05
    anchor_interval: float = 1.0
    robust_origin: bool = True
    origin_mad_scale: float = 3.5
    origin_min_radius: float = 2.0
    calibration_seconds: float = 3.0
    midpoint: bool = True
    coupled_noise: bool = True
    gps_covariance: tuple | None = None
    adaptive: bool = False
    adaptive_rate: float = 0.05
    adaptive_min_scale: float = 1.0
    adaptive_max_scale: float = 4.0
    wheel_enabled: bool = False
    wheel_heading_offset_rad: float | None = None
    wheel_stale_seconds: float = 0.3
    wheel_speed_std_m_s: float = 0.1
    wheel_lateral_std_m_s: float = 0.25
    wheel_gate: float = 13.815510557964274

    def __post_init__(self):
        if type(self.wheel_enabled) is not bool:
            raise ValueError('wheel_enabled must be boolean')
        for name in ('wheel_stale_seconds', 'wheel_speed_std_m_s', 'wheel_lateral_std_m_s', 'wheel_gate'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError('Invalid ' + name)
        if self.wheel_enabled and self.mode == 'relative' and (
                self.wheel_heading_offset_rad is None or not math.isfinite(self.wheel_heading_offset_rad)):
            raise ValueError('Wheel fusion in relative mode needs an ENU startup heading offset')
        if self.mode not in ('relative', 'full', 'bench'):
            raise ValueError('mode must be relative, full or bench')
        for name in ('origin_samples', 'bias_samples', 'gps_baud', 'imu_baud', 'queue_size'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(name + ' must be a positive integer')
        if self.bias_samples < 2:
            raise ValueError('bias_samples must be at least 2')
        for name in ('calibration_max_accel', 'calibration_max_gyro', 'calibration_accel_std', 'calibration_gyro_std', 'calibration_yaw_span', 'calibration_max_gap', 'gps_std', 'max_hdop', 'accel_noise_density', 'gyro_noise_density', 'gap_accel_noise_density', 'gap_gyro_noise_density', 'yaw_std', 'zupt_std', 'gps_gate', 'yaw_gate', 'max_imu_gap', 'max_predict_step', 'gps_stale_seconds', 'imu_stale_seconds', 'max_queue_age', 'reconnect_seconds', 'max_tilt_deg'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(name + ' must be finite and positive')
        if not math.isfinite(self.settle_seconds) or self.settle_seconds < 0:
            raise ValueError('settle_seconds must be nonnegative')
        for name, size in (('accel_bias', 3), ('gyro_bias', 3), ('initial_variances', 5)):
            a = np.asarray(getattr(self, name), dtype=float)
            if a.shape != (size,) or not np.isfinite(a).all():
                raise ValueError('Invalid ' + name)
            if name == 'initial_variances' and np.any(a <= 0):
                raise ValueError('Initial variances must be positive')
        r = np.asarray(self.body_from_sensor, dtype=float)
        if r.shape != (3, 3) or not np.isfinite(r).all() or (not np.allclose(r @ r.T, np.eye(3), atol=1e-07)) or (not np.isclose(np.linalg.det(r), 1.0, atol=1e-07)):
            raise ValueError('body_from_sensor must be a proper orthonormal rotation')
        if self.initial_heading_enu_deg is not None and (not math.isfinite(self.initial_heading_enu_deg)):
            raise ValueError('Invalid initial geographical heading')
        if self.mode == 'full' and (self.initial_heading_enu_deg is None or not self.mounting_confirmed):
            raise ValueError('full mode requires initial_heading_enu_deg AND mounting_confirmed')
        if self.mode == 'full' and self.stationary:
            raise ValueError('Use relative/bench mode for explicit bench ZUPT')
        if not self.allowed_fix_qualities or any((q not in (1, 2, 4, 5) for q in self.allowed_fix_qualities)):
            raise ValueError('Only measured GNSS fix qualities 1, 2, 4, 5 are supported')
        if not isinstance(self.min_satellites, int) or self.min_satellites < 1:
            raise ValueError('min_satellites must be positive')
        for key in ('stationary', 'auto_calibrate', 'mounting_confirmed', 'use_hdop', 'anchor_enabled', 'robust_origin', 'midpoint', 'coupled_noise', 'adaptive'):
            if type(getattr(self, key)) is not bool:
                raise ValueError(key + ' must be a real JSON/Python boolean')
        if self.anchor_enabled and (not self.use_zupt):
            raise ValueError('Anchoring requires explicitly selected stationary/bench mode')
        for key in ('anchor_constraint_std', 'anchor_interval', 'origin_mad_scale', 'origin_min_radius', 'calibration_seconds', 'adaptive_min_scale', 'adaptive_max_scale'):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError('Invalid ' + key)
        if not 0 < self.adaptive_rate <= 1 or self.adaptive_max_scale < self.adaptive_min_scale:
            raise ValueError('Invalid adaptive bounds')
        if self.gps_covariance is not None:
            r = np.asarray(self.gps_covariance, float)
            if r.shape != (2, 2) or not np.isfinite(r).all() or (not np.allclose(r, r.T)) or (np.linalg.eigvalsh(r).min() <= 0):
                raise ValueError('gps_covariance must be a positive definite 2x2 matrix in m^2')

    @property
    def use_zupt(self):
        return self.stationary or self.mode == 'bench'

    def to_dict(self):
        return asdict(self)

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding='utf-8')))
