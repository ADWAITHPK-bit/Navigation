"""Serial motor bridge protocol and differential wheel conversion."""

import binascii
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class BridgeStatus:
    session: int
    ack: int
    healthy: bool
    start_pressed: bool
    enabled: bool

    @classmethod
    def parse(cls, line):
        record, crc = line.strip().rsplit(b",", 1)
        if len(crc) != 4 or int(crc, 16) != binascii.crc_hqx(record, 0xFFFF):
            raise ValueError("Invalid status checksum")
        header, session, ack, healthy, start, enabled = record.decode("ascii").split(",")
        if header != "S" or any(item not in ("0", "1") for item in (healthy, start, enabled)):
            raise ValueError("Invalid bridge status")
        session, ack = int(session), int(ack)
        if not (0 <= session <= 0xFFFFFFFF and 0 <= ack <= 0xFFFFFFFF):
            raise ValueError("Invalid session or acknowledgement")
        return cls(session, ack, healthy == "1", start == "1", enabled == "1")


def packet(record):
    payload = record.encode("ascii")
    return payload + f",{binascii.crc_hqx(payload, 0xFFFF):04X}\n".encode("ascii")


def wheel_pwm(linear, yaw_rate, track, maximum, maximum_pwm):
    if (not all(map(math.isfinite, (linear, yaw_rate, track, maximum)))
            or not 0 < track <= 2 or not 0 < maximum <= 2.2352
            or not 1 <= maximum_pwm <= 255 or not 0 <= linear <= maximum + 1e-6):
        raise ValueError("Invalid drive command or calibration")
    left = linear - yaw_rate*track/2
    right = linear + yaw_rate*track/2
    if min(left, right) < -1e-6:
        raise ValueError("Reverse and in-place rotation are disabled")
    scale = maximum_pwm/max(maximum, left, right)
    return tuple(round(max(0.0, value)*scale) for value in (left, right))
