"""Offline wiring test: calibrated boundaries -> plan -> command -> ticks -> EKF.

Uses deterministic boundary nodes and a fake serial cable, not physical sensors.
The real neural checkpoint is exercised separately by check_lane_model.py.
"""
import json
import time

import numpy as np
import pytest

from autonav import AutoNav
from hardware.serial_drive import SerialDrive
from localisation.core.config import Config
from localisation.core.manager import Manager
from localisation.core.models import SensorEvent
from localisation.core.serial_io import SerialHub
from pathfinder import Pathfinder, PathfinderConfig
import perception_main as perception
from vehicle import Vehicle, VehicleConfig

from test_drive import Transport, config as drive_config, ready
from test_lane_integration import fixture


def test_pipeline_uses_measured_ticks_and_stops_on_encoder_loss():
    bev,image,H,detector = fixture()
    lane_state = detector.process(image,H)
    planner = Pathfinder(PathfinderConfig(x_min_m=-2,x_max_m=2,y_min_m=.4,y_max_m=3.1,
                                          cell_m=.05,start_clear_radius_m=0))
    lane_path,mask = perception.plan_lane(lane_state,planner,bev,[],.35)
    cfg=Config(wheel_enabled=True,wheel_heading_offset_rad=0,auto_calibrate=False)
    manager=Manager(cfg)
    manager.position_initialized=True
    start=time.monotonic()
    manager.filter_time=start
    manager.last_gps_update=manager.last_imu_time=start
    hub=SerialHub(cfg)
    now=[start]
    cable=Transport()
    drive=SerialDrive(drive_config(),transport=cable,clock=lambda:now[0],start_reader=False)
    ready(drive)
    drive.set_feedback_callback(hub.publish_encoder)
    drive.process_feedback(f'E,{drive._seq},1100,20,20,0,1')
    event=hub.events.get_nowait()
    assert manager.process(event)
    # A real IMU record drives the normal queued-measurement processing path.
    imu_t=max(time.monotonic(),event.timestamp+0.0001)
    assert manager.process(SensorEvent('imu',imu_t,'0,0,0,0,0,0,0,0,0'))
    state=manager.snapshot(imu_t)
    assert state.ready and state.speed>0
    mission=AutoNav(VehicleConfig(track_pose=False))
    path,status,command=mission.step(lane_path,planner,mask,[],1.5,state)
    assert command.linear_m_s>0 and 'TRACKING' in status
    vehicle=Vehicle(VehicleConfig(track_pose=False),send_twist=drive.send)
    vehicle.drive(command.linear_m_s,command.angular_rad_s)
    assert float(cable.writes[-1].split(',')[2])>0
    now[0]+=0.4
    with pytest.raises(RuntimeError,match='stale'):
        vehicle.drive(command.linear_m_s,command.angular_rad_s)
    assert ',0.000000,0.000000,200\n' in cable.writes[-1]
    assert not manager.snapshot(imu_t+0.4).ready
    drive.close()
