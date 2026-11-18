"""Five public states plus optional Schmidt nuisance reference for stationarity."""
import math
import numpy as np
from .coordinates import wrap

def transition(x, dt, acceleration, rate):
    mid = x[4] + 0.5 * rate * dt
    c, s = (math.cos(mid), math.sin(mid))
    ax, ay = acceleration
    ae, an = (c * ax - s * ay, s * ax + c * ay)
    result = np.array(x, float, copy=True)
    result[:2] += x[2:4] * dt + 0.5 * np.array([ae, an]) * dt ** 2
    result[2:4] += np.array([ae, an]) * dt
    result[4] = wrap(x[4] + rate * dt)
    f = np.eye(5)
    f[0, 2] = f[1, 3] = dt
    f[:2, 4] = np.array([-an, ae]) * 0.5 * dt ** 2
    f[2:4, 4] = np.array([-an, ae]) * dt
    return (result, f, np.array([ae, an]))

def process_covariance(dt, nav_accel, qa, qg):
    a = np.zeros((5, 5))
    a[0, 2] = a[1, 3] = 1.0
    a[2:4, 4] = [-nav_accel[1], nav_accel[0]]
    density = np.diag([0.0, 0.0, qa, qa, qg])
    nodes = (-math.sqrt(3 / 5), 0.0, math.sqrt(3 / 5))
    weights = (5 / 9, 8 / 9, 5 / 9)
    q = np.zeros((5, 5))
    for node, weight in zip(nodes, weights):
        tau = dt * (node + 1) / 2
        phi = np.eye(5) + a * tau + 0.5 * (a @ a) * tau * tau
        q += weight * dt / 2 * (phi @ density @ phi.T)
    return q

def original_transition(x, dt, acceleration, yaw_rate):
    """Piecewise constant body acceleration, evaluated at start heading."""
    if not math.isfinite(dt) or dt <= 0 or (not np.isfinite([*x, *acceleration, yaw_rate]).all()):
        raise ValueError('Invalid prediction input')
    theta = x[4]
    c, s = (math.cos(theta), math.sin(theta))
    ax, ay = acceleration
    ae, an = (c * ax - s * ay, s * ax + c * ay)
    result = np.array(x, dtype=float, copy=True)
    result[:2] += x[2:4] * dt + 0.5 * np.array([ae, an]) * dt * dt
    result[2:4] += np.array([ae, an]) * dt
    result[4] = wrap(theta + yaw_rate * dt)
    f = np.eye(5)
    f[0, 2] = f[1, 3] = dt
    f[0, 4], f[1, 4] = (-0.5 * an * dt * dt, 0.5 * ae * dt * dt)
    f[2, 4], f[3, 4] = (-an * dt, ae * dt)
    return (result, f)

class EKF:

    def __init__(self, c):
        self.config = c
        self.x = np.zeros(5)
        self.P = np.diag(c.initial_variances).astype(float)
        self.last_nis = {}
        self.anchor = None
        self.joint = None
        self.last_detail = {}

    def predict(self, dt, acceleration=(0.0, 0.0), yaw_rate=0.0, gap=False):
        if not math.isfinite(dt) or dt <= 0 or (not np.isfinite([*acceleration, yaw_rate]).all()):
            raise ValueError('Invalid dynamics input')
        c = self.config
        if c.midpoint:
            result, f, nav = transition(self.x, dt, acceleration, yaw_rate)
        else:
            result, f = original_transition(self.x, dt, acceleration, yaw_rate)
            theta = self.x[4]
            ax, ay = acceleration
            nav = np.array([math.cos(theta) * ax - math.sin(theta) * ay, math.sin(theta) * ax + math.cos(theta) * ay])
        q = process_covariance(dt, nav if c.coupled_noise else np.zeros(2), (c.gap_accel_noise_density if gap else c.accel_noise_density) ** 2, (c.gap_gyro_noise_density if gap else c.gyro_noise_density) ** 2)
        self.x = result
        self.P = f @ self.P @ f.T + q
        self.P = (self.P + self.P.T) / 2
        if self.joint is not None:
            cross = f @ self.joint[:5, 5:]
            self.joint[:5, :5] = self.P
            self.joint[:5, 5:] = cross
            self.joint[5:, :5] = cross.T

    def set_anchor(self):
        if self.anchor is not None:
            return
        self.anchor = self.x[:2].copy()
        reference_cov = self.P[:2, :2].copy()
        self.P[:2, :] = 0.0
        self.P[:, :2] = 0.0
        self.P[:2, :2] = np.eye(2) * self.config.anchor_constraint_std ** 2
        self.joint = np.zeros((7, 7))
        self.joint[:5, :5] = self.P
        self.joint[5:, 5:] = reference_cov

    def reported_covariance(self):
        if self.joint is None:
            return self.P.copy()
        transform = np.column_stack((np.eye(5), np.vstack((np.eye(2), np.zeros((3, 2))))))
        return transform @ self.joint @ transform.T

    def _update(self, z, h, r, kind, gate=None, angle=False, relative_anchor=False):
        z, h, r = (np.asarray(z, float), np.asarray(h, float), np.asarray(r, float))
        if not np.isfinite(z).all() or not np.isfinite(r).all():
            return False
        if np.linalg.eigvalsh(r).min() <= 0:
            raise ValueError('R must be positive definite')
        joint = self.joint is not None
        cov = self.joint if joint else self.P
        if joint:
            hh = np.column_stack((h, np.eye(2) if kind == 'gps' else np.zeros((len(z), 2))))
            estimate = np.r_[self.x, np.zeros(2)]
        else:
            hh = h
            estimate = self.x
        residual = z - hh @ estimate
        if angle:
            residual[0] = wrap(residual[0])
        s = hh @ cov @ hh.T + r
        nis = float(residual @ np.linalg.solve(s, residual))
        accepted = gate is None or nis <= gate
        self.last_nis[kind] = nis
        self.last_detail[kind] = {'innovation': residual.tolist(), 'S': s.tolist(), 'R': r.tolist(), 'nis': nis, 'accepted': accepted}
        if not accepted:
            return False
        k = np.linalg.solve(s, hh @ cov).T
        if joint:
            k[5:, :] = 0.0
        self.x += k[:5] @ residual
        self.x[4] = wrap(self.x[4])
        transform = np.eye(len(cov)) - k @ hh
        updated = transform @ cov @ transform.T + k @ r @ k.T
        updated = (updated + updated.T) / 2
        if joint:
            self.joint = updated
            self.P = updated[:5, :5].copy()
        else:
            self.P = updated
        self.last_detail[kind]['gain_position'] = k[:2].tolist()
        return True

    def correct(self, z, h, r, kind, gate=None, angle=False):
        return self._update(z, h, r, kind, gate, angle)

    def gps(self, en, r):
        h = np.zeros((2, 5))
        h[0, 0] = h[1, 1] = 1.0
        return self._update(en, h, r, 'gps', self.config.gps_gate)

    def constrain_position(self):
        if self.anchor is None:
            raise RuntimeError('No stationary reference')
        h = np.zeros((2, 5))
        h[0, 0] = h[1, 1] = 1.0
        return self._update(self.anchor, h, np.eye(2) * self.config.anchor_constraint_std ** 2, 'anchor', relative_anchor=False)

    def update_yaw(self, yaw):
        h = np.zeros((1, 5))
        h[0, 4] = 1
        return self.correct([yaw], h, [[self.config.yaw_std ** 2]], 'yaw', self.config.yaw_gate, angle=True)

    def zero_velocity_update(self):
        h = np.zeros((2, 5))
        h[0, 2] = h[1, 3] = 1
        return self.correct([0.0, 0.0], h, np.eye(2) * self.config.zupt_std ** 2, 'zupt')
