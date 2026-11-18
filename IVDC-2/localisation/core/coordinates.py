"""WGS84 geodetic -> ECEF -> fixed local ENU tangent plane, metres."""
import math
import numpy as np
A = 6378137.0
E2 = 0.0066943799901413165

def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))

def ecef(latitude, longitude, altitude=0.0):
    if not all((math.isfinite(v) for v in (latitude, longitude, altitude))):
        raise ValueError('Nonfinite coordinates')
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError('Coordinates out of range')
    lat, lon = map(math.radians, (latitude, longitude))
    c, s = (math.cos(lat), math.sin(lat))
    n = A / math.sqrt(1 - E2 * s * s)
    return np.array([(n + altitude) * c * math.cos(lon), (n + altitude) * c * math.sin(lon), (n * (1 - E2) + altitude) * s])

class LocalENU:

    def __init__(self, latitude, longitude, altitude=0.0):
        self.latitude, self.longitude, self.altitude = (latitude, longitude, altitude)
        self.origin = ecef(latitude, longitude, altitude)
        lat, lon = map(math.radians, (latitude, longitude))
        sl, cl, sp, cp = (math.sin(lon), math.cos(lon), math.sin(lat), math.cos(lat))
        self.rotation = np.array([[-sl, cl, 0], [-sp * cl, -sp * sl, cp], [cp * cl, cp * sl, sp]])

    def convert(self, latitude, longitude, altitude=0.0):
        return self.rotation @ (ecef(latitude, longitude, altitude) - self.origin)

class OriginAverager:

    def __init__(self, count):
        self.count, self.samples, self.origin = (count, [], None)

    def add(self, measurement):
        if self.origin is not None:
            return self.origin
        self.samples.append(measurement)
        if len(self.samples) >= self.count:
            lat = sum((m.latitude for m in self.samples)) / len(self.samples)
            lon = math.degrees(math.atan2(sum((math.sin(math.radians(m.longitude)) for m in self.samples)), sum((math.cos(math.radians(m.longitude)) for m in self.samples))))
            alt = sum((m.altitude for m in self.samples)) / len(self.samples)
            self.origin = LocalENU(lat, lon, alt)
        return self.origin
