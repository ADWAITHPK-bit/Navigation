"""Run the shared IVDC-2 algorithms against MuJoCo sensor/actuator adapters."""
import argparse
from collections import Counter,deque
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent/'IVDC-2'
sys.path[:0]=[str(PROJECT),str(PROJECT/'perception'),str(PROJECT/'navigation')]

import cv2
import mujoco
import numpy as np

import perception_main as perception
from lane_detection.neural_lane import LaneDetector
from lane_detection import lane_detector_V1 as lane
from hazard_detector import HazardConfig,HazardDetector
from pathfinder import Pathfinder,PathfinderConfig
from autonav import AutoNav
from vehicle import Vehicle,VehicleConfig,Twist
from hardware.serial_drive import SerialDrive,DriveConfig
from localisation.core.config import Config
from localisation.core.manager import Manager

from adapters import Camera,Controller,SensorWorld,heading
from scene import make_scene,calibration,CAM_HEIGHT,CAM_TILT,RADIUS,TRACK,HALF_X,HALF_Y
from video import Recording
from turning_case import save_route,world_route


SOURCE_FILES=['perception/perception_main.py','perception/lane_detection/neural_lane.py',
 'perception/lane_detection/upstream/vision_pipeline.py','perception/lane_detection/upstream/model.py',
 'perception/lane_detection/upstream/stable_tracker.py','perception/lane_detection/upstream/checkpoints/v2_best.pth',
 'perception/igvc-not-ivdc/hazard_detector.py','perception/igvc-not-ivdc/pathfinder.py',
 'navigation/autonav.py','navigation/vehicle.py','hardware/serial_drive.py',
 'localisation/core/manager.py','localisation/core/ekf.py','localisation/core/sensors.py']


def json_scalar(value):
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError(f'Unsupported JSON value: {type(value).__name__}')


def run(args):
    out=args.output/args.case
    out.mkdir(parents=True,exist_ok=True)
    hashes={name:hashlib.sha256((PROJECT/name).read_bytes()).hexdigest() for name in SOURCE_FILES}
    (out/'source_hashes.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
    (out/'simulation_hashes.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [HERE/'run.py',HERE/'scene.py',HERE/'adapters.py',HERE/'video.py']},indent=2),encoding='utf-8')
    xml=make_scene(args.case,friction=args.friction)
    (out/'world.xml').write_text(xml,encoding='utf-8')
    model=mujoco.MjModel.from_xml_string(xml)
    data=mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    controller=Controller(model,data)
    start_heading=heading(model,data)
    turning=args.case=='turning_handoff'
    drive_config=DriveConfig(port='simulated_bridge',wheel_radius_m=RADIUS,track_width_m=TRACK,
                            ticks_per_wheel_revolution=2048,max_wheel_rad_s=6,
                            command_timeout_s=.2,wheel_speed_std_m_s=.1,lateral_speed_std_m_s=.25)
    drive=SerialDrive(drive_config,transport=controller,clock=lambda:float(data.time),start_reader=False)
    config=Config(mode='relative',stationary=False,wheel_enabled=True,wheel_heading_offset_rad=start_heading,
                  gps_std=2,robust_origin=True,anchor_enabled=False,auto_calibrate=True,
                  calibration_seconds=3,settle_seconds=2)
    manager=Manager(config)
    sensors=SensorWorld(model,data,manager,drive,controller,args.seed)
    camera=Camera(model,data,args.seed+100)
    vehicle_cfg=VehicleConfig(track_pose=False,robot_radius_m=.42 if turning else .35,
                              max_linear_m_s=.55 if turning else .60)
    vehicle=Vehicle(vehicle_cfg,send_twist=drive.send)
    route=save_route(out) if turning else None
    mission=AutoNav(vehicle_cfg,route=route,start_heading_enu=start_heading,
                    arrival_radius_m=.75 if turning else 1.0,allow_gps_pivot=turning,
                    gps_handoff_distance_m=3.0,reacquire_extension_m=3.0 if turning else 0.0)
    bev=lane.Bev(x_min=.5,x_max=4 if turning else 3,y_max=2.5,res=.02)
    detector=LaneDetector(bev)
    hazard=HazardDetector(HazardConfig(cam_height_m=CAM_HEIGHT,cam_tilt_deg=CAM_TILT,
                                      safety_margin_m=vehicle_cfg.robot_radius_m,confirm_frames=1),camera.intrinsics)
    planner=Pathfinder(PathfinderConfig(x_min_m=-bev.y_max,x_max_m=bev.y_max,
        y_min_m=bev.x_min-.1,y_max_m=bev.x_max+.1,cell_m=.05,extra_clearance_m=.05,start_clear_radius_m=0))
    H=calibration()
    (out/'sensor_calibration.json').write_text(json.dumps(dict(H_img_to_ground=H.tolist(),
        image_size=[640,480],bev=dict(x_min=bev.x_min,x_max=bev.x_max,y_max=bev.y_max,res=bev.res),
        camera_height_m=CAM_HEIGHT,camera_pitch_deg=CAM_TILT,simulated_mount=True),indent=2))
    recorder=Recording(model,data,out,HERE/'assets/course_asphalt.png',H,args.case)
    if turning:recorder.route_world=world_route()
    recorder.intro()
    dt=float(model.opt.timestep)
    obstacle_geoms={i for i in range(model.ngeom) if any((mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,i) or '').startswith(s)
                    for s in ('cone','barrier','blocked'))}
    robot_geoms={i for i in range(model.ngeom) if model.geom_group[i]==1}
    contacts=set()
    def advance(duration):
        steps=max(1,round(duration/dt))
        for _ in range(steps):
            controller.tick(dt)
            mujoco.mj_step(model,data)
            sensors.tick()
            for i in range(data.ncon):
                c=data.contact[i]
                if ((c.geom1 in robot_geoms and c.geom2 in obstacle_geoms) or
                    (c.geom2 in robot_geoms and c.geom1 in obstacle_geoms)):
                    contacts.add(tuple(sorted((int(c.geom1),int(c.geom2)))))

    # Calibration uses the same stationary readiness logic as the vehicle.
    vehicle.stop('warmup')
    warm_until=10.0
    while data.time<warm_until-1e-6:
        vehicle.stop('warmup')
        advance(.1)
    state=manager.snapshot(float(data.time))
    print(f'[{args.case}] sensors ready={state.ready}, imu={state.imu_status}, wheel={state.wheel_status}',flush=True)
    rows=[];history=deque();lastpos=data.qpos[:2].copy();travel=0
    transitions=[];previous_mission=None;reacquired_travel=None
    live_trace=(out/'live_trace.csv').open('w',newline='',encoding='utf-8')
    live_writer=None
    start=float(data.time);last_print=-5;reason='duration limit'
    last_image=None;last_lane=None;last_path=None
    # Evaluation mask is never supplied to perception/navigation.
    texture=cv2.imread(str(HERE/'assets/course_asphalt.png'))
    gray=cv2.cvtColor(texture,cv2.COLOR_BGR2GRAY)
    paint=(gray>205).astype(np.uint8)
    distance=cv2.distanceTransform(1-paint,cv2.DIST_L2,5)/(texture.shape[1]/(2*HALF_X))
    armed=True
    try:
        while data.time-start<args.duration:
            elapsed=float(data.time)-start
            sensors.drop_encoders=args.case=='encoder_dropout' and elapsed>=8
            sensors.drop_gps=args.case=='gps_dropout' and elapsed>=8
            dropout=args.case=='camera_dropout' and elapsed>=8
            processing=time.perf_counter()
            if dropout:
                image=last_image.copy()
                lane_state=last_lane;path=last_path;mask=None;hazards=[]
            else:
                image,depth=camera.capture()
                received=float(data.time)
                processing=time.perf_counter()
                lane_state=detector.process(image,H)
                depth_hazards=hazard.update(depth)
                hazards=perception.planning_hazards(depth_hazards,lane_state.potholes,vehicle_cfg.robot_radius_m)
                path,mask=perception.plan_lane(lane_state,planner,bev,hazards,vehicle_cfg.robot_radius_m)
                last_image,last_lane,last_path=image,lane_state,path
            processing_s=time.perf_counter()-processing
            # Explicit deterministic processing latency: vehicle moves while
            # software works; wall-clock runtime is also reported separately.
            advance(.2 if dropout else args.processing_delay)
            state=manager.snapshot(float(data.time))
            healthy,drive_reason=drive.health()
            if dropout:
                status='STOPPED: CAMERA TIMEOUT (DISARMED)';command=Twist();armed=False
            elif args.localisation=='fused' and not state.ready:
                status='WAITING: GPS/IMU/ENCODERS (DISARMED)';command=Twist();armed=False
            elif not healthy:
                status=f'STOPPED: {drive_reason}';command=Twist();armed=False
            elif not armed:
                status='DISARMED AFTER SENSOR FAULT';command=Twist()
            elif args.processing_delay>.25:
                status='STOPPED: STALE PLAN';command=Twist();armed=False
            else:
                navigation_state=state if args.localisation=='fused' else None
                path,status,command=mission.step(path,planner,mask,hazards,hazard.hfov,navigation_state,manager.origin.origin)
            vehicle.drive(command.linear_m_s,command.angular_rad_s)
            advance(max(.02,.1-args.processing_delay))
            position=data.qpos[:2].copy()
            travel+=float(np.linalg.norm(position-lastpos));lastpos=position
            elapsed=float(data.time)-start
            true_heading=heading(model,data)
            history.append((elapsed,position.copy(),true_heading))
            while history and elapsed-history[0][0]>6:history.popleft()
            col=int(np.clip((position[0]+HALF_X)/(2*HALF_X)*texture.shape[1],0,texture.shape[1]-1))
            pixelrow=int(np.clip((HALF_Y-position[1])/(2*HALF_Y)*texture.shape[0],0,texture.shape[0]-1))
            boundary_margin=float(distance[pixelrow,col])-.35
            estimated_heading=state.heading+start_heading
            heading_error=math.atan2(math.sin(estimated_heading-true_heading),math.cos(estimated_heading-true_heading))
            truth_gps=sensors.geo.to_geodetic(*position)
            truth_enu=manager.origin.origin.convert(*truth_gps) if manager.origin.origin else (0,0,0)
            row=dict(t=elapsed,x=float(position[0]),y=float(position[1]),heading=true_heading,
              speed=float(np.linalg.norm(data.qvel[:2])),fused_speed=state.speed,
              cmd_v=command.linear_m_s,cmd_w=command.angular_rad_s,status=status,
              lane_status=lane_state.status if lane_state else 'NO FRAME',hazards=len(hazards),
              potholes=len(lane_state.potholes) if lane_state else 0,ready=state.ready,
              wheel_fresh=state.wheel_fresh,wheel_distance=state.wheel_distance_m,
              travel=travel,contacts=len(contacts),boundary_margin=boundary_margin,
              processing_ms=processing_s*1000,mode=mission.mode.name,
              gps_error=sensors.gps_errors[-1] if sensors.gps_errors else None,
              imu_error_deg=math.degrees(sensors.imu_errors[-1]) if sensors.imu_errors else None,
              gps_fresh=state.gps_fresh,imu_fresh=state.imu_fresh,
              gps_status=state.gps_status,imu_status=state.imu_status,wheel_status=state.wheel_status,
              target_index=mission.target_index,target_count=len(route) if route else 0,
              estimated_east=state.east,estimated_north=state.north,
              true_east=float(truth_enu[0]),true_north=float(truth_enu[1]),
              estimated_heading=estimated_heading,heading_error_deg=math.degrees(heading_error),
              position_error_m=math.hypot(state.east-truth_enu[0],state.north-truth_enu[1]),
              covariance=json.dumps(state.covariance),
              unmarked_zone=bool(turning and abs(position[0])<12.7 and 10.05<position[1]<17.15))
            rows.append(row)
            if live_writer is None:
                live_writer=csv.DictWriter(live_trace,fieldnames=row.keys());live_writer.writeheader()
            live_writer.writerow(row)
            mission_marker=(mission.mode.name,mission.target_index)
            if mission_marker!=previous_mission:
                transitions.append(dict(t=elapsed,mode=mission.mode.name,target_index=mission.target_index,
                                        status=status,estimated_east=state.east,estimated_north=state.north))
                previous_mission=mission_marker
                print(f'[{args.case}] MISSION {mission_marker} at {elapsed:.1f}s {status}',flush=True)
                (out/'mission_transitions.json').write_text(json.dumps(transitions,indent=2),encoding='utf-8')
            recorder.frame(image,lane_state,detector,path,row)
            if elapsed-last_print>=5:
                print(f'[{args.case}] t={elapsed:.1f}s travel={travel:.2f}m v={row["speed"]:.2f} '
                      f'lanes={row["lane_status"]} hazards={len(hazards)} {status}',flush=True)
                last_print=elapsed
                live_trace.flush()
                (out/'progress.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
            recent_travel=sum(float(np.linalg.norm(b[1]-a[1])) for a,b in zip(history,list(history)[1:]))
            recent_turn=sum(abs(math.atan2(math.sin(b[2]-a[2]),math.cos(b[2]-a[2])))
                            for a,b in zip(history,list(history)[1:]))
            if turning and mission.target_index==len(route) and mission.mode.name=='LANE':
                if reacquired_travel is None:reacquired_travel=travel
                if travel-reacquired_travel>=3 and command.linear_m_s>0:
                    reason='GPS route complete; lane reacquired and followed for three metres'
                    break
            if elapsed>=8 and history and elapsed-history[0][0]>=5.8 and recent_travel<.04 and recent_turn<.05:
                reason='stopped/no progress for six seconds'
                break
            if contacts:
                reason='obstacle contact; stopped recording'
                break
        vehicle.stop('end of scenario')
        advance(.7)
    finally:
        live_trace.close()
        recorder.close();camera.close();drive.close()
    with (out/'trace.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)
    with (out/'sensor_events.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['sensor','simulation_time','raw']);writer.writerows(sensors.raw_events)
    for sensor in ('gps','imu','wheel'):
        with (out/f'{sensor}_raw.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.writer(f);writer.writerow(['sensor','simulation_time','raw'])
            writer.writerows(event for event in sensors.raw_events if event[0]==sensor)
    with (out/'sensor_truth.jsonl').open('w',encoding='utf-8') as f:
        for event in sensors.truth_events:f.write(json.dumps(event)+'\n')
    for name,events in (('motor_commands',controller.command_log),('encoder_feedback',controller.feedback_log)):
        with (out/f'{name}.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.writer(f);writer.writerow(['simulation_time','raw']);writer.writerows(events)
    (out/'noise_config.json').write_text(json.dumps(sensors.noise.to_dict(),indent=2),encoding='utf-8')
    (out/'localisation_config.json').write_text(json.dumps(config.to_dict(),indent=2),encoding='utf-8')
    summary=dict(case=args.case,localisation_mode=args.localisation,seed=args.seed,simulation_duration_s=rows[-1]['t'],
       stop_reason=reason,travel_m=travel,peak_speed_m_s=max(r['speed'] for r in rows),
       final_status=rows[-1]['status'],final_lane_status=rows[-1]['lane_status'],
       obstacle_contact_pairs=len(contacts),minimum_painted_boundary_margin_m=min(r['boundary_margin'] for r in rows),
       tracking_frames=sum(r['cmd_v']>0 for r in rows),frames=len(rows),
       lane_status_counts=dict(Counter(r['lane_status'] for r in rows)),
       navigation_status_counts=dict(Counter(r['status'] for r in rows)),
       depth_hazards_max=max(r['hazards'] for r in rows),painted_potholes_max=max(r['potholes'] for r in rows),
       gps_error_max_m=max(sensors.gps_errors),imu_heading_error_max_deg=math.degrees(max(sensors.imu_errors)),
       processing_p50_ms=float(np.median([r['processing_ms'] for r in rows])),
       processing_p95_ms=float(np.percentile([r['processing_ms'] for r in rows],95)),
       processing_over_250ms_frames=sum(r['processing_ms']>250 for r in rows),
       modeled_processing_delay_s=args.processing_delay,controller_delay_s=controller.delay,
       sensor_clock='unrounded MuJoCo simulation time; shared by sensor events and freshness checks',
       motor_watchdog_stops=controller.watchdog_stops,friction=args.friction,
       production_source_unchanged=all(hashlib.sha256((PROJECT/name).read_bytes()).hexdigest()==digest for name,digest in hashes.items()),
       ground_truth_used_for_steering=False,physical_vehicle_validated=False)
    if turning:
        headings=np.unwrap([r['heading'] for r in rows])
        summary.update(targets_reached=mission.target_index,target_count=len(route),
            lane_reacquired=reacquired_travel is not None,
            lane_following_after_gps_m=travel-reacquired_travel if reacquired_travel is not None else 0,
            mission_completed=reason.startswith('GPS route complete'),
            heading_change_deg=math.degrees(float(headings[-1]-headings[0])),
            nonzero_steering_frames=sum(abs(r['cmd_w'])>.01 for r in rows),
            gps_driving_without_lane_frames=sum(r['mode']=='WAYPOINT' and r['cmd_v']>0 and r['lane_status']!='TRACKING (2 lines)' for r in rows),
            driving_in_unmarked_zone_frames=sum(r['unmarked_zone'] and r['cmd_v']>0 for r in rows),
            estimated_position_error_p95_m=float(np.percentile([r['position_error_m'] for r in rows],95)),
            estimated_heading_error_p95_deg=float(np.percentile([abs(r['heading_error_deg']) for r in rows],95)),
            mission_modes=list(dict.fromkeys(r['mode'] for r in rows)))
    (out/'summary.json').write_text(json.dumps(summary,indent=2,default=json_scalar),encoding='utf-8')
    print(json.dumps(summary,indent=2,default=json_scalar),flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=['course','clear','blocked','camera_dropout','encoder_dropout','gps_dropout','turning_handoff'],default='course')
    parser.add_argument('--duration',type=float,default=90)
    parser.add_argument('--seed',type=int,default=7)
    parser.add_argument('--friction',type=float,default=.8)
    parser.add_argument('--processing-delay',type=float,default=.10)
    parser.add_argument('--localisation',choices=['fused','off'],default='fused',
                        help='off isolates perception/navigation, matching vehicle operation without localisation config')
    parser.add_argument('--output',type=Path,default=HERE/'results')
    args=parser.parse_args()
    if not math.isfinite(args.duration) or args.duration<=0:parser.error('duration must be positive')
    if not .005<=args.processing_delay<=1:parser.error('processing-delay must be in [.005,1]')
    if not .05<=args.friction<=2:parser.error('friction must be in [.05,2]')
    cv2.setNumThreads(1)
    run(args)


if __name__=='__main__':
    main()
