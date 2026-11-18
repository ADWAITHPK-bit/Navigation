from collections import deque
import math
import numpy as np
from .coordinates import LocalENU, wrap

class RobustOrigin:

    def __init__(self, config):
        self.c = config
        self.samples = []
        self.origin = None
        self.inliers = None

    def add(self, m):
        if self.origin is not None:
            return self.origin
        self.samples.append(m)
        if len(self.samples) < self.c.origin_samples:
            return None
        seed = self.samples[0]
        reference = LocalENU(seed.latitude, seed.longitude, seed.altitude)
        en = np.array([reference.convert(p.latitude, p.longitude, p.altitude)[:2] for p in self.samples])
        center = np.median(en, axis=0)
        radial = np.linalg.norm(en - center, axis=1)
        radius = max(self.c.origin_min_radius, float(np.median(radial) + self.c.origin_mad_scale * 1.4826 * np.median(abs(radial - np.median(radial)))))
        keep = radial <= radius
        if keep.sum() < max(3, math.ceil(len(keep) / 2)):
            raise ValueError('No majority cluster for stationary GPS origin')
        chosen = [p for p, k in zip(self.samples, keep) if k]
        self.inliers = int(keep.sum())
        latitude = float(np.median([p.latitude for p in chosen]))
        longitude = seed.longitude + math.degrees(float(np.median([wrap(math.radians(p.longitude - seed.longitude)) for p in chosen])))
        longitude = (longitude + 180) % 360 - 180
        self.origin = LocalENU(latitude, longitude, float(np.median([p.altitude for p in chosen])))
        return self.origin

class DurationCalibration:

    def __init__(self, c):
        self.config = c
        self.window = deque(maxlen=c.bias_samples)
        self.first_time = None
        self.last_time = None
        self.accel_bias = np.array(c.accel_bias, dtype=float)
        self.gyro_bias = np.array(c.gyro_bias, dtype=float)
        self.ready = not c.auto_calibrate
        self.window = deque()
        self.statistics = None

    def add(self, m):
        if self.ready:
            return True
        c = self.config
        if self.last_time is not None and m.timestamp <= self.last_time:
            return False
        if self.first_time is None:
            self.first_time = m.timestamp
        if self.last_time is not None and m.timestamp - self.last_time > c.calibration_max_gap:
            self.window.clear()
        self.last_time = m.timestamp
        if m.timestamp - self.first_time < c.settle_seconds:
            return False
        if np.linalg.norm(m.accel) > c.calibration_max_accel or np.linalg.norm(m.gyro) > c.calibration_max_gyro:
            self.window.clear()
            return False
        self.window.append(m)
        while len(self.window) > c.bias_samples and m.timestamp - self.window[1].timestamp >= c.calibration_seconds:
            self.window.popleft()
        if len(self.window) < c.bias_samples or m.timestamp - self.window[0].timestamp + 1e-09 < c.calibration_seconds:
            return False
        a = np.array([p.accel for p in self.window])
        g = np.array([p.gyro for p in self.window])
        y = np.unwrap([p.yaw for p in self.window])
        if np.max(a.std(axis=0)) > c.calibration_accel_std or np.max(g.std(axis=0)) > c.calibration_gyro_std or np.ptp(y) > c.calibration_yaw_span:
            return False
        self.accel_bias += a.mean(axis=0)
        self.gyro_bias += g.mean(axis=0)
        dt = np.diff([p.timestamp for p in self.window])
        self.statistics = {'samples': len(a), 'duration_s': m.timestamp - self.window[0].timestamp, 'accel_sample_std': a.std(axis=0, ddof=1).tolist(), 'gyro_sample_std': g.std(axis=0, ddof=1).tolist(), 'yaw_sample_std': float(y.std(ddof=1)), 'median_dt': float(np.median(dt)), 'accel_bias': self.accel_bias.tolist(), 'gyro_bias': self.gyro_bias.tolist()}
        self.ready = True
        return True
