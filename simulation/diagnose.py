"""Replay recorded simulated serial sensor rows through the unchanged EKF."""
import argparse
import csv
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'IVDC-2'))
from localisation.core.config import Config
from localisation.core.manager import Manager
from localisation.core.models import SensorEvent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    saved=args.run/'localisation_config.json'
    config=Config(**json.loads(saved.read_text())) if saved.exists() else Config(mode='relative',stationary=False,wheel_enabled=True,
                          wheel_heading_offset_rad=0,gps_std=2,robust_origin=True,
                          anchor_enabled=False,auto_calibrate=True,calibration_seconds=3,settle_seconds=2)
    manager=Manager(config)
    transitions=[];last=None;states=[]
    with (args.run/'sensor_events.csv').open(newline='',encoding='utf-8') as f:
        for row in csv.DictReader(f):
            t=float(row['simulation_time'])
            manager.process(SensorEvent(row['sensor'],t,row['raw']))
            if row['sensor']!='imu':continue
            state=manager.snapshot(t)
            status=(state.ready,state.gps_fresh,state.imu_fresh,state.wheel_fresh,state.gps_status,state.wheel_status)
            if status!=last and t>=10:
                transitions.append(dict(t=t-10,ready=state.ready,gps_fresh=state.gps_fresh,
                    imu_fresh=state.imu_fresh,wheel_fresh=state.wheel_fresh,
                    gps_status=state.gps_status,imu_status=state.imu_status,wheel_status=state.wheel_status,
                    latest_gps=manager.gps_diagnostics[-1] if manager.gps_diagnostics else {},
                    latest_wheel=manager.ekf.last_detail.get('wheel',{})))
            last=status
    (args.run/'localisation_diagnostics.json').write_text(json.dumps(transitions,indent=2),encoding='utf-8')
    unready=[p for p in transitions if not p['ready']]
    if unready:print(json.dumps(unready[0],indent=2))
    else:print('No unready transition after warm-up')


if __name__=='__main__':main()
