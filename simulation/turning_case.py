"""Surveyed simulation route, supplied as GPS targets rather than steering truth."""
import json
from pathlib import Path

from sensor_model import GeoReference


def world_route():
    # Marked right approach -> two genuine turns -> unmarked crossing -> left lane.
    return [(17.9,10.6),(17.9,11.7),(17.6,12.5),(17.0,13.0),(16.1,13.1),
            (14.8,13.0),(12.5,13.0),(10.0,13.0),(7.5,13.0),(5.0,13.0),
            (2.5,13.0),(0.0,13.0),(-2.5,13.0),(-5.0,13.0),(-7.5,13.0),
            (-10.0,13.0),(-12.5,13.0),(-14.5,13.0),(-15.8,13.1),
            (-16.9,12.7),(-17.5,11.8),(-17.7,10.5),(-17.5,8.5),
            (-17.0,7.0),(-16.2,5.5),(-15.0,4.0),(-14.1,2.5),(-14.6,.5),(-14.6,-2.0)]


def save_route(folder):
    geo=GeoReference()
    points=[list(geo.to_geodetic(x,y)[:2]) for x,y in world_route()]
    route=dict(entry=points[0],waypoints=points[1:-1],exit=points[-1])
    Path(folder,'route.json').write_text(json.dumps(route,indent=2),encoding='utf-8')
    Path(folder,'route_world_reference.json').write_text(json.dumps(dict(
        points_m=world_route(),note='Scenario survey/evaluation only; controller receives route.json GPS coordinates'),indent=2),encoding='utf-8')
    return points
