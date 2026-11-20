from glob import glob
from setuptools import find_packages, setup

setup(
    name="igvc_vehicle",
    version="0.1.0",
    packages=find_packages(),
    package_data={"igvc_vehicle.model": ["v2_best.pth", "v2_best.onnx"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/igvc_vehicle"]),
        ("share/igvc_vehicle", ["package.xml"]),
        ("share/igvc_vehicle/config", glob("config/*")),
        ("share/igvc_vehicle/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=False,
    entry_points={"console_scripts": [
        "perception = igvc_vehicle.perception_node:main",
        "autonav = igvc_vehicle.navigation_node:main",
        "drive_bridge = igvc_vehicle.drive_node:main",
        "imu_gate = igvc_vehicle.imu_node:main",
    ]},
)
