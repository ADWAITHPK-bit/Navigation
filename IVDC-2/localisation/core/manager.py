from collections import deque
import math
import threading
import time
import json
import numpy as np
from .coordinates import OriginAverager, wrap
from .ekf import EKF as LocalizationEKF
from .sensors import parse_gga
from .sensors import parse_imu, body_observation, attitude
from .calibration import DurationCalibration as BiasCalibrator
from .models import LocalizationState

class _EventProcessor:

    def __init__(self, config):
        self.config = config
        self.ekf = LocalizationEKF(config)
        self.origin = OriginAverager(config.origin_samples)
        self.calibration = BiasCalibrator(config)
        self._lock = threading.RLock()
        self.filter_time = None
        self.last_event_time = None
        self.last_sensor_time = {}
        self.last_imu_time = None
        self.last_gps_update = None
        self.yaw_zero = None
        self.pending_gps = deque(maxlen=config.queue_size)
        self.pending_wheels = deque(maxlen=config.queue_size)
        self.last_wheel_update = None
        self.wheel_status = 'waiting for encoders' if config.wheel_enabled else 'not configured'
        self.wheel_distance_m = 0.0
        self.position_initialized = False
        self.gps_status = 'waiting for origin; remain stationary'
        self.imu_status = 'settling/calibrating; remain stationary'
        self.last_gps = None
        self.last_imu = None
        self.raw_en = None
        self.rejected = 0
        self.gap_count = 0

    def process(self, event):
        """Returns acceptance of parsing/queueing, not necessarily an EKF correction."""
        with self._lock:
            t = event.timestamp
            if not math.isfinite(t) or (self.last_event_time is not None and t < self.last_event_time) or (event.sensor in self.last_sensor_time and t <= self.last_sensor_time[event.sensor]):
                self.rejected += 1
                return False
            self.last_event_time = t
            self.last_sensor_time[event.sensor] = t
            if event.sensor.startswith('status_'):
                if event.sensor == 'status_gps':
                    self.gps_status = event.raw
                elif event.sensor == 'status_imu':
                    self.imu_status = event.raw
                return True
            if event.sensor == 'gps':
                return self._gps(event)
            if event.sensor == 'imu':
                return self._imu(event)
            if event.sensor == 'wheel':
                return self._wheel(event)
            self.rejected += 1
            return False

    def _gps(self, event):
        m = parse_gga(event.raw, event.timestamp, self.config)
        if m is None:
            self.gps_status = 'invalid/no fix'
            self.rejected += 1
            return False
        self.last_gps = m
        origin = self.origin.add(m)
        if origin is None:
            self.gps_status = f'averaging origin {len(self.origin.samples)}/{self.config.origin_samples}'
            return True
        en = origin.convert(m.latitude, m.longitude, m.altitude)[:2]
        self.raw_en = tuple(en)
        if len(self.pending_gps) == self.pending_gps.maxlen:
            self.gps_status = 'GPS pending queue full'
            self.rejected += 1
            return False
        self.pending_gps.append((m.timestamp, en, m.hdop))
        self.gps_status = 'queued until next valid IMU'
        return True

    def _advance(self, target, acceleration, rate, gap):
        while target - self.filter_time > 1e-10:
            dt = min(target - self.filter_time, self.config.max_predict_step)
            self.ekf.predict(dt, acceleration, rate, gap=gap)
            self.filter_time += dt
        self.filter_time = target

    def _wheel(self, event):
        if not self.config.wheel_enabled:
            return False
        try:
            observation = json.loads(event.raw)
            names = ('speed_m_s', 'yaw_rate_enu_rad_s', 'distance_m')
            if not all(type(observation[name]) in (int, float) and
                       math.isfinite(observation[name]) for name in names):
                raise ValueError('Non-finite wheel observation')
            if len(self.pending_wheels) == self.pending_wheels.maxlen:
                raise ValueError('Wheel queue full')
            self.pending_wheels.append((event.timestamp, observation))
            return True
        except (ValueError, KeyError, TypeError):
            self.rejected += 1
            self.wheel_status = 'invalid wheel observation'
            return False

    def _apply_wheel(self, sample):
        timestamp, observation = sample
        if not self.position_initialized:
            return
        c = self.config
        offset = (c.wheel_heading_offset_rad or 0.0) if c.mode == 'relative' else 0.0
        theta = self.ekf.x[4] + offset
        cosine, sine = math.cos(theta), math.sin(theta)
        ve, vn = self.ekf.x[2:4]
        predicted = np.array([cosine * ve + sine * vn, -sine * ve + cosine * vn])
        h = np.zeros((2, 5))
        h[0, 2:4], h[1, 2:4] = (cosine, sine), (-sine, cosine)
        h[0, 4], h[1, 4] = predicted[1], -predicted[0]
        # Nonlinear body-velocity observation, linearised at the current state.
        measured = np.array([observation['speed_m_s'], 0.0])
        linearised = measured - predicted + h @ self.ekf.x
        r = np.diag([c.wheel_speed_std_m_s**2, c.wheel_lateral_std_m_s**2])
        accepted = self.ekf.correct(linearised, h, r, 'wheel', c.wheel_gate)
        if accepted:
            self.last_wheel_update = timestamp
            self.wheel_distance_m = observation['distance_m']
            self.wheel_status = 'accepted (wheel speed + nonholonomic lateral constraint)'
        else:
            self.rejected += 1
            self.wheel_status = 'wheel innovation rejected; check slip/calibration'

    def _pending_updates(self, until, acceleration, rate, gap):
        # Correct wheel/GPS observations in time order between IMU predictions.
        while self.pending_gps or self.pending_wheels:
            gps_time = self.pending_gps[0][0] if self.pending_gps else math.inf
            wheel_time = self.pending_wheels[0][0] if self.pending_wheels else math.inf
            timestamp = min(gps_time, wheel_time)
            if timestamp > until:
                break
            is_gps = gps_time <= wheel_time
            sample = (self.pending_gps if is_gps else self.pending_wheels).popleft()
            if timestamp < self.filter_time:
                if is_gps and not self.position_initialized:
                    self._apply_gps(sample, bootstrap=True)
                else:
                    self.rejected += 1
                continue
            self._advance(timestamp, acceleration, rate, gap)
            if is_gps:
                self._apply_gps(sample)
            else:
                self._apply_wheel(sample)

    def _imu(self, event):
        m = parse_imu(event.raw, event.timestamp)
        if m is None:
            if not self.calibration.ready:
                self.calibration.window.clear()
            self.imu_status = 'invalid IMU row'
            self.rejected += 1
            return False
        self.last_imu = m
        if not self.calibration.add(m):
            self.imu_status = f'calibrating {len(self.calibration.window)}/{self.config.bias_samples}'
            return True
        yaw, roll, pitch, accel, rate = body_observation(m, self.config, self.calibration)
        if self.yaw_zero is None:
            self.yaw_zero = yaw
        relative_yaw = wrap(yaw - self.yaw_zero)
        geographical = self.config.mode == 'full'
        heading = wrap(relative_yaw + (math.radians(self.config.initial_heading_enu_deg) if geographical else 0.0))
        tilt_ok = max(abs(roll), abs(pitch)) <= math.radians(self.config.max_tilt_deg)
        horizontal = np.zeros(2)
        if geographical and tilt_ok:
            horizontal = (attitude(0.0, roll, pitch) @ accel)[:2]
        if not tilt_ok:
            rate = 0.0
        self.imu_status = 'accepted' if tilt_ok else 'tilt exceeded; acceleration disabled'
        if self.filter_time is None:
            self.filter_time = m.timestamp
            self.ekf.x[4] = heading
            if self.pending_gps:
                self._apply_gps(self.pending_gps[-1], bootstrap=True)
                self.pending_gps.clear()
            self.pending_wheels.clear()
        else:
            gap = m.timestamp - self.filter_time > self.config.max_imu_gap
            if gap:
                self.gap_count += 1
                horizontal, rate = (np.zeros(2), 0.0)
                self.imu_status = 'gap: CV propagation with inflated uncertainty'
            self._pending_updates(m.timestamp, horizontal, rate, gap)
            self._advance(m.timestamp, horizontal, rate, gap)
            if not self.ekf.update_yaw(heading):
                self.imu_status = 'yaw innovation rejected; check reset/alignment'
                self.rejected += 1
        if self.config.use_zupt:
            self.ekf.zero_velocity_update()
        self.last_imu_time = m.timestamp
        return True

    def snapshot(self, now=None):
        """Thread-safe immutable copy; navigation MUST inspect ready/freshness/reference."""
        with self._lock:
            now = time.monotonic() if now is None else now
            gps_fresh = self.last_gps_update is not None and 0 <= now - self.last_gps_update <= self.config.gps_stale_seconds
            imu_fresh = self.last_imu_time is not None and 0 <= now - self.last_imu_time <= self.config.imu_stale_seconds
            x = self.ekf.x
            ready = self.position_initialized and self.calibration.ready and gps_fresh and imu_fresh
            return LocalizationState(*map(float, x[:4]), float(x[4]), 'geographical_enu' if self.config.mode == 'full' else 'relative', self.filter_time if self.filter_time is not None else float('nan'), tuple((tuple(map(float, row)) for row in self.ekf.P)), gps_fresh, imu_fresh, self.gps_status, self.imu_status, ready)

    def get_pose(self, now=None):
        state = self.snapshot(now)
        if not state.ready:
            raise RuntimeError('Localization not ready or sensors stale')
        return state.pose()
import math
import numpy as np
from .coordinates import OriginAverager
from .sensors import parse_gga
from .ekf import EKF
from .calibration import RobustOrigin, DurationCalibration

class Manager(_EventProcessor):

    def __init__(self, c):
        super().__init__(c)
        self.ekf = EKF(c)
        self.origin = RobustOrigin(c) if c.robust_origin else OriginAverager(c.origin_samples)
        self.calibration = DurationCalibration(c)
        self.gps_diagnostics = []
        self.adaptive_scale = 1.0
        self.anchor_time = None
        self.last_utc = None

    def _gps(self, event):
        m = parse_gga(event.raw, event.timestamp, self.config)
        if m is not None and self.last_utc == m.utc_time:
            self.gps_status = 'duplicate GPS UTC fix rejected'
            self.rejected += 1
            return False
        if m is not None:
            self.last_utc = m.utc_time
        return super()._gps(event)

    def _apply_gps(self, fix, bootstrap=False):
        t, en, hdop = fix
        c = self.config
        base = np.array(c.gps_covariance, float) if c.gps_covariance is not None else np.eye(2) * c.gps_std ** 2
        r = base * self.adaptive_scale * (max(1.0, hdop) ** 2 if c.use_hdop else 1.0)
        if bootstrap or not self.position_initialized:
            self.ekf.x[:2] = en
            self.ekf.x[2:4] = 0.0
            self.ekf.P[:4, :] = 0.0
            self.ekf.P[:, :4] = 0.0
            self.ekf.P[:2, :2] = r
            self.ekf.P[2, 2] = c.initial_variances[2]
            self.ekf.P[3, 3] = c.initial_variances[3]
            self.position_initialized = True
            accepted = True
            detail = {'nis': None, 'accepted': True, 'innovation': [0.0, 0.0], 'S': r.tolist(), 'R': r.tolist(), 'bootstrap': True}
            if c.anchor_enabled:
                self.ekf.set_anchor()
                self.anchor_time = t
        else:
            accepted = self.ekf.gps(en, r)
            detail = dict(self.ekf.last_detail['gps'])
            if c.adaptive and accepted:
                residual = np.array(detail['innovation'])
                estimated = float((residual @ residual - np.trace(np.array(detail['S']) - r)) / np.trace(base))
                proposed = (1 - c.adaptive_rate) * self.adaptive_scale + c.adaptive_rate * estimated
                self.adaptive_scale = float(np.clip(proposed, c.adaptive_min_scale, c.adaptive_max_scale))
        detail.update(timestamp=t, east=float(en[0]), north=float(en[1]), adaptive_scale=self.adaptive_scale)
        self.gps_diagnostics.append(detail)
        if accepted:
            self.last_gps_update = t
            self.gps_status = 'accepted'
        else:
            self.rejected += 1
            self.gps_status = 'GPS NIS rejected'

    def _imu(self, event):
        accepted = super()._imu(event)
        if accepted and self.last_imu_time == event.timestamp and self.config.anchor_enabled and self.position_initialized and (self.anchor_time is None or event.timestamp - self.anchor_time >= self.config.anchor_interval):
            self.ekf.constrain_position()
            self.anchor_time = event.timestamp
        return accepted

    def snapshot(self, now=None):
        from dataclasses import replace
        with self._lock:
            state = super().snapshot(now)
            covariance = self.ekf.reported_covariance()
            current_time = time.monotonic() if now is None else now
            fresh = self.last_wheel_update is not None and 0 <= current_time - self.last_wheel_update <= self.config.wheel_stale_seconds
            return replace(state, covariance=tuple((tuple(map(float, row)) for row in covariance)),
                           wheel_fresh=fresh, wheel_status=self.wheel_status,
                           wheel_distance_m=self.wheel_distance_m,
                           ready=state.ready and (fresh or not self.config.wheel_enabled))
