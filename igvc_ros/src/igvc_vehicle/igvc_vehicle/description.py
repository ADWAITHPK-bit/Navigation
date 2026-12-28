"""Build the fixed vehicle description from measured mounting geometry."""

import math
import re
from xml.etree.ElementTree import Element, SubElement, tostring


def robot_description(mounts, camera_frame):
    if mounts.get("measured") is not True:
        raise ValueError("Measure the chassis and sensor transforms first")
    names = ("imu_link", "gps_link", camera_frame, "left_wheel_link",
             "right_wheel_link", "caster_link")
    if (len(set(names)) != len(names)
            or camera_frame in ("base_link", "map", "odom")
            or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", camera_frame)):
        raise ValueError("Camera frame needs a unique, valid name")
    robot = Element("robot", name="igvc_vehicle")
    SubElement(robot, "link", name="base_link")
    for name in names:
        mount = mounts[name]
        xyz, rpy = mount["xyz"], mount["rpy"]
        if len(xyz) != 3 or len(rpy) != 3 or not all(math.isfinite(n) for n in [*xyz, *rpy]):
            raise ValueError(f"Invalid mounting transform for {name}")
        SubElement(robot, "link", name=name)
        joint = SubElement(robot, "joint", name=f"base_to_{name}", type="fixed")
        SubElement(joint, "parent", link="base_link")
        SubElement(joint, "child", link=name)
        SubElement(joint, "origin", xyz=" ".join(map(str, xyz)), rpy=" ".join(map(str, rpy)))
    return tostring(robot, encoding="unicode")
