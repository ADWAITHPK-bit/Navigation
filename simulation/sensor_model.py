"""True WGS84 reference plus explicit reproducible sensor-noise parameters."""
from dataclasses import dataclass, asdict
import math

import numpy as np


@dataclass(frozen=True)
class NoiseConfig:
    gps_white_std_m: float = .18
    gps_bias_walk_std_m: float = .025
    gps_bias_decay: float = .997
    imu_yaw_white_std_deg: float = .12
    imu_yaw_walk_std_deg_sqrt_s: float = .012
    gyro_white_std_rad_s: float = .0015
    gyro_bias_rad_s: float = .001
    accel_white_std_m_s2: float = .025

    def to_dict(self):
        return asdict(self)


class GeoReference:
    """ECEF/ENU inverse: route GPS and sensor GPS share an exact WGS84 datum."""
    def __init__(self,latitude=42.67,longitude=-83.22,altitude=0):
        from localisation.core.coordinates import LocalENU
        self.local=LocalENU(latitude,longitude,altitude)

    def to_geodetic(self,east,north,up=0):
        from localisation.core.coordinates import A,E2
        x,y,z=self.local.origin+self.local.rotation.T@np.array([east,north,up])
        longitude=math.atan2(y,x)
        p=math.hypot(x,y)
        latitude=math.atan2(z,p*(1-E2))
        for _ in range(8):
            n=A/math.sqrt(1-E2*math.sin(latitude)**2)
            altitude=p/math.cos(latitude)-n
            latitude=math.atan2(z,p*(1-E2*n/(n+altitude)))
        n=A/math.sqrt(1-E2*math.sin(latitude)**2)
        altitude=p/math.cos(latitude)-n
        return math.degrees(latitude),math.degrees(longitude),altitude
