"""Differential-drive serial bridge with measured encoder feedback.

Protocol (ASCII lines):
  host -> MCU: D,sequence,left_rad_s,right_rad_s,ttl_ms
  MCU -> host: E,applied_sequence,millis,left_ticks,right_ticks,fault_bits,1
Ticks are signed cumulative int32 counts AFTER quadrature and gearing.
Positive angular commands in this project mean RIGHT; ENU yaw is LEFT-positive.
The MCU MUST enforce ttl independently. See PROTOCOL.md.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import threading
import time


@dataclass(frozen=True)
class DriveConfig:
    port: str
    wheel_radius_m: float
    track_width_m: float
    ticks_per_wheel_revolution: int
    max_wheel_rad_s: float
    baud: int = 115200
    left_encoder_sign: int = 1
    right_encoder_sign: int = 1
    command_timeout_s: float = 0.2
    feedback_timeout_s: float = 0.3
    ack_timeout_s: float = 0.3
    wheel_speed_std_m_s: float = 0.1
    lateral_speed_std_m_s: float = 0.25

    def __post_init__(self):
        if not isinstance(self.port, str) or not self.port or "REPLACE" in self.port:
            raise ValueError("Set the motor bridge port")
        for name in ("wheel_radius_m", "track_width_m", "max_wheel_rad_s",
                     "command_timeout_s", "feedback_timeout_s", "ack_timeout_s",
                     "wheel_speed_std_m_s", "lateral_speed_std_m_s"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Measure and set positive {name}")
        for name in ("baud", "ticks_per_wheel_revolution"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"Set a positive integer {name}")
        for name in ("left_encoder_sign", "right_encoder_sign"):
            if type(getattr(self, name)) is not int or getattr(self, name) not in (-1, 1):
                raise ValueError(f"{name} must be -1 or 1")
        if not 0.05 <= self.command_timeout_s <= 0.25:
            raise ValueError("command_timeout_s must be in [0.05, 0.25]")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8-sig")))


def wheel_targets(linear, angular_right, cfg):
    if not all(math.isfinite(v) for v in (linear, angular_right)):
        raise ValueError("Non-finite motor command")
    left = (linear + angular_right * cfg.track_width_m / 2) / cfg.wheel_radius_m
    right = (linear - angular_right * cfg.track_width_m / 2) / cfg.wheel_radius_m
    if not all(math.isfinite(v) for v in (left, right)):
        raise ValueError("Wheel target overflow")
    scale = max(1.0, abs(left) / cfg.max_wheel_rad_s, abs(right) / cfg.max_wheel_rad_s)
    return left / scale, right / scale  # preserve curvature at saturation


def signed_delta(current, previous):
    return (current - previous + 2**31) % 2**32 - 2**31


class WheelOdometry:
    """Use MCU time for tick deltas; reject resets, jumps and stale intervals."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.previous = None
        self.distance_m = 0.0
        self.yaw_right_rad = 0.0

    def update(self, millis, left, right):
        for value in (millis, left, right):
            if type(value) is not int:
                raise ValueError("Encoder counters must be integers")
        if not 0 <= millis < 2**32 or not all(-2**31 <= v < 2**31 for v in (left, right)):
            raise ValueError("Encoder counter outside protocol range")
        sample = millis, left, right
        if self.previous is None:
            self.previous = sample
            return None
        old_ms, old_l, old_r = self.previous
        dt = ((millis - old_ms) % 2**32) / 1000.0
        if dt == 0:
            raise ValueError("Repeated controller timestamp")
        if dt > self.cfg.feedback_timeout_s:
            raise ValueError("Controller reset or encoder interval too old")
        metres_per_tick = 2 * math.pi * self.cfg.wheel_radius_m / self.cfg.ticks_per_wheel_revolution
        dl = signed_delta(left, old_l) * metres_per_tick * self.cfg.left_encoder_sign
        dr = signed_delta(right, old_r) * metres_per_tick * self.cfg.right_encoder_sign
        limit = self.cfg.max_wheel_rad_s * self.cfg.wheel_radius_m * dt * 1.5 + 2 * metres_per_tick
        if max(abs(dl), abs(dr)) > limit:
            raise ValueError("Implausible encoder jump; check counts, signs or controller reset")
        self.previous = sample
        distance = (dl + dr) / 2
        yaw_right = (dl - dr) / self.cfg.track_width_m
        self.distance_m += distance
        self.yaw_right_rad += yaw_right
        return dict(speed_m_s=distance / dt, yaw_rate_enu_rad_s=-yaw_right / dt,
                    speed_std_m_s=self.cfg.wheel_speed_std_m_s,
                    lateral_std_m_s=self.cfg.lateral_speed_std_m_s,
                    distance_m=self.distance_m, yaw_right_rad=self.yaw_right_rad)


class SerialDrive:
    def __init__(self, cfg, *, transport=None, clock=time.monotonic, start_reader=True):
        self.cfg, self.clock = cfg, clock
        if transport is None:
            import serial
            transport = serial.Serial(cfg.port, cfg.baud, timeout=0.05, write_timeout=0.05)
        self.transport = transport
        self.odometry = WheelOdometry(cfg)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._callback = None
        self._failure = None
        self._feedback_at = None
        self._ack = 0
        self._seq = 0
        self._pending = []
        self._moving = False
        self._closed = False
        self._thread = None
        try:
            self._write_command(0.0, 0.0)
        except Exception:
            self.transport.close()
            raise
        if start_reader:
            self._thread = threading.Thread(target=self._read_loop, daemon=True, name="wheel-feedback")
            self._thread.start()

    def set_feedback_callback(self, callback):
        with self._lock:
            self._callback = callback

    def health(self):
        with self._lock:
            now = self.clock()
            if self._failure:
                return False, self._failure
            if self._feedback_at is None or now - self._feedback_at > self.cfg.feedback_timeout_s:
                return False, "encoder feedback missing/stale"
            if self._pending and now - self._pending[0][1] > self.cfg.ack_timeout_s:
                return False, "motor command acknowledgement stale"
            return True, "ready"

    def _write_command(self, left, right):
        with self._lock:
            self._seq += 1
            line = f"D,{self._seq},{left:.6f},{right:.6f},{round(self.cfg.command_timeout_s * 1000)}\n".encode("ascii")
            if self.transport.write(line) != len(line):
                raise OSError("Incomplete motor command write")
            self._pending.append((self._seq, self.clock()))
            if len(self._pending) > 1024:
                raise RuntimeError("Motor acknowledgement queue overflow")

    def send(self, twist):
        with self._lock:
            if self._closed:
                raise RuntimeError("Drive adapter closed")
            try:
                left, right = wheel_targets(twist.linear_m_s, twist.angular_rad_s, self.cfg)
                moving = abs(left) + abs(right) > 0
                if moving:
                    healthy, reason = self.health()
                    if not healthy:
                        raise RuntimeError(reason)
                self._write_command(left, right)
                self._moving = moving
            except Exception as exc:
                self._fail(str(exc))
                raise

    def _fail(self, reason):
        with self._lock:
            self._failure = self._failure or reason
            self._moving = False
            try:
                self._write_command(0.0, 0.0)
            except Exception:
                pass  # MCU watchdog is independent of this transport

    def process_feedback(self, raw):
        try:
            fields = raw.strip().split(",")
            if len(fields) != 7 or fields[0] != "E":
                raise ValueError("Malformed encoder feedback")
            ack, millis, left, right, faults, version = map(int, fields[1:])
            # Protocol version is last; rejects incompatible firmware explicitly.
            if version != 1 or faults < 0:
                raise ValueError("Unsupported motor bridge protocol")
            with self._lock:
                if ack < self._ack or ack > self._seq:
                    raise ValueError("Controller reset or invalid command acknowledgement")
                if faults & ~1 or (faults & 1 and self._moving):
                    raise RuntimeError(f"Motor controller fault bits {faults}")
                observation = self.odometry.update(millis, left, right)
                self._ack = ack
                self._pending = [(seq, t) for seq, t in self._pending if seq > ack]
                if observation is not None:
                    self._feedback_at = self.clock()
                    callback = self._callback
                    if callback:
                        callback(json.dumps(observation))
                return observation
        except Exception as exc:
            self._fail(str(exc))
            return None

    def _read_loop(self):
        try:
            while not self._stop.is_set():
                raw = self.transport.read_until(b"\n", size=512)
                if raw:
                    if not raw.endswith(b"\n"):
                        raise ValueError("Partial or oversized encoder feedback")
                    self.process_feedback(raw.decode("ascii"))
                healthy, reason = self.health()
                if self._moving and not healthy:
                    self._fail(reason)
        except Exception as exc:
            if not self._stop.is_set():
                self._fail(f"Motor serial failure: {exc}")

    def close(self):
        if self._closed:
            return
        try:
            with self._lock:
                try:
                    self._write_command(0.0, 0.0)
                finally:
                    self._closed = True
                    self._stop.set()
        finally:
            if self._thread is not None:
                self._thread.join(timeout=1.0)
            self.transport.close()
