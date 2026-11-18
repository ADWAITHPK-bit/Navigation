"""Simulation-only camera, motor transport and sensor adapters.

Real IVDC-2 SerialDrive, GPS/IMU parsers and EKF are used unchanged.
"""
import json
import math
from types import SimpleNamespace

import cv2
import mujoco
import numpy as np

from scene import WIDTH, HEIGHT, FOCAL, RADIUS, TRACK


class Controller:
    """MCU bridge emulator: finite torque, PI speed servo, latency and watchdog."""
    def __init__(self, model, data, *, delay=.025):
        self.model,self.data=model,data
        self.delay=delay
        self.pending=[]
        self.targets=np.zeros(2)
        self.integral=np.zeros(2)
        self.torque=np.zeros(2)
        self.seq=0
        self.expires=0
        self.faults=0
        self.watchdog_stops=0
        self.closed=False
        self.command_log=[]
        self.feedback_log=[]
        self.indices=[model.joint(name).dofadr[0] for name in ('left','right')]
        self.qindices=[model.joint(name).qposadr[0] for name in ('left','right')]
        self.next_servo=0

    def write(self, raw):
        self.command_log.append((float(self.data.time),raw.decode('ascii').strip()))
        fields=raw.decode('ascii').strip().split(',')
        if len(fields)!=5 or fields[0]!='D':
            raise ValueError('Bad bridge command')
        seq=int(fields[1]); left,right=map(float,fields[2:4]); ttl=int(fields[4])/1000
        self.pending.append((float(self.data.time)+self.delay,seq,np.array([left,right]),ttl))
        return len(raw)

    def tick(self, dt):
        now=float(self.data.time)
        while self.pending and self.pending[0][0] <= now+1e-9:
            _,sequence,targets,ttl=self.pending.pop(0)
            # Match the reference firmware: a timeout needs a zero command
            # before a further nonzero command can be accepted.
            if self.faults and np.any(targets):
                continue
            self.seq,self.targets=sequence,targets
            self.expires=now+ttl
            self.faults=0
        if now>self.expires and np.any(self.targets):
            self.targets[:]=0
            self.integral[:]=0
            self.faults=1
            self.watchdog_stops+=1
        rates=self.data.qvel[self.indices]
        if now>=self.next_servo-1e-9:
            error=self.targets-rates
            self.integral=np.clip(self.integral+.02*error,-2,2)
            self.integral[np.abs(self.targets)<1e-6]=0 # reference firmware clears PI on zero
            desired=np.clip(3.0*error+4.0*self.integral,-8,8)
            # The reference bridge now regulates a requested zero speed while
            # commands are fresh. Fault/watchdog shutdown still disables torque.
            zero=np.abs(self.targets)<1e-6
            desired[zero]=np.clip(-3.0*rates[zero],-8,8)
            if self.faults:desired[:]=0
            self.desired=desired
            self.next_servo=now+.02
        self.torque+=(getattr(self,'desired',np.zeros(2))-self.torque)*min(1,dt/.035)
        self.data.ctrl[:]=self.torque

    def feedback(self):
        ticks=[round(float(self.data.qpos[i])/(2*math.pi)*2048) for i in self.qindices]
        ticks=[(v+2**31)%2**32-2**31 for v in ticks]
        raw=f'E,{self.seq},{round(float(self.data.time)*1000)%2**32},{ticks[0]},{ticks[1]},{self.faults},1'
        self.feedback_log.append((float(self.data.time),raw))
        return raw

    def close(self):
        self.closed=True
        self.targets[:]=0


def heading(model,data):
    rotation=data.body('rover').xmat.reshape(3,3)
    forward=rotation[:,1]
    return math.atan2(forward[1],forward[0])


class SensorWorld:
    def __init__(self,model,data,manager,drive,controller,seed):
        from sensor_model import GeoReference,NoiseConfig
        self.model,self.data=model,data
        self.manager,self.drive,self.controller=manager,drive,controller
        self.rng=np.random.default_rng(seed)
        self.next_imu=.02;self.next_gps=.2;self.next_encoder=.05
        self.gps_bias=np.array([.35,-.25])
        self.yaw_bias=math.radians(.35)
        self.gps_errors=[];self.imu_errors=[]
        self.last_velocity=np.zeros(3)
        self.last_imu_t=0
        self.drop_encoders=False;self.drop_gps=False
        self.raw_events=[]
        self.truth_events=[]
        self.geo=GeoReference()
        self.noise=NoiseConfig()
        self.drive.set_feedback_callback(self.encoder)

    def event(self,sensor,raw):
        from localisation.core.models import SensorEvent
        timestamp=float(self.data.time) # same clock as snapshot(); never round into the future
        self.manager.process(SensorEvent(sensor,timestamp,raw))
        self.raw_events.append((sensor,timestamp,raw))

    def encoder(self,raw):
        self.event('wheel',raw)

    def gps(self):
        from localisation.core.sensors import nmea_checksum
        x,y=self.data.qpos[:2]
        self.gps_bias=self.noise.gps_bias_decay*self.gps_bias+self.rng.normal(0,self.noise.gps_bias_walk_std_m,2)
        error=self.gps_bias+self.rng.normal(0,self.noise.gps_white_std_m,2)
        self.gps_errors.append(float(np.linalg.norm(error)))
        latitude,longitude,altitude=self.geo.to_geodetic(x+error[0],y+error[1])
        truth=self.geo.to_geodetic(x,y)
        self.truth_events.append(dict(sensor='gps',t=float(self.data.time),true_lat=truth[0],true_lon=truth[1],
            noisy_lat=latitude,noisy_lon=longitude,east_error_m=float(error[0]),north_error_m=float(error[1])))
        def degrees(value,width):
            whole=int(abs(value))
            return f'{whole:0{width}d}{(abs(value)-whole)*60:010.7f}'
        seconds=float(self.data.time)+12*3600
        hh=int(seconds//3600);mm=int(seconds%3600//60);ss=seconds%60
        payload=(f'GPGGA,{hh:02d}{mm:02d}{ss:05.2f},{degrees(latitude,2)},N,'
                 f'{degrees(longitude,3)},W,1,10,1.2,{altitude:.4f},M,0.0,M,,')
        self.event('gps',nmea_checksum(payload))

    def imu(self):
        rotation=self.data.body('rover').xmat.reshape(3,3)
        # Sensor convention: x forward, y left, z up, same as real parser.
        frame=np.column_stack((rotation[:,1],-rotation[:,0],rotation[:,2]))
        yaw=math.atan2(frame[1,0],frame[0,0])
        pitch=math.asin(float(np.clip(-frame[2,0],-1,1)))
        roll=math.atan2(frame[2,1],frame[2,2])
        dt=max(.01,float(self.data.time)-self.last_imu_t)
        self.yaw_bias+=self.rng.normal(0,math.radians(self.noise.imu_yaw_walk_std_deg_sqrt_s)*math.sqrt(dt))
        observed_yaw=yaw+self.yaw_bias+self.rng.normal(0,math.radians(self.noise.imu_yaw_white_std_deg))
        self.imu_errors.append(abs(observed_yaw-yaw))
        velocity=self.data.qvel[:3].copy()
        acceleration=frame.T@((velocity-self.last_velocity)/dt)
        self.last_velocity=velocity;self.last_imu_t=float(self.data.time)
        acceleration+=self.rng.normal(0,self.noise.accel_white_std_m_s2,3)
        rate=float(self.data.qvel[5])+self.noise.gyro_bias_rad_s+self.rng.normal(0,self.noise.gyro_white_std_rad_s)
        self.truth_events.append(dict(sensor='imu',t=float(self.data.time),true_heading_rad=yaw,
                                     observed_heading_rad=observed_yaw,yaw_bias_rad=self.yaw_bias))
        values=(observed_yaw,roll,pitch,0,0,rate,*acceleration)
        self.event('imu',','.join(f'{v:.9f}' for v in values))

    def tick(self):
        now=float(self.data.time)
        if now>=self.next_encoder-1e-9:
            if not self.drop_encoders:
                self.drive.process_feedback(self.controller.feedback())
            self.next_encoder=now+.05
        if now>=self.next_gps-1e-9:
            if not self.drop_gps:self.gps()
            self.next_gps=now+1.0
        if now>=self.next_imu-1e-9:
            self.imu()
            self.next_imu=now+.02


class Camera:
    def __init__(self,model,data,seed):
        self.model,self.data=model,data
        self.renderer=mujoco.Renderer(model,height=HEIGHT,width=WIDTH)
        self.rng=np.random.default_rng(seed)
        self.intrinsics=SimpleNamespace(width=WIDTH,height=HEIGHT,fx=FOCAL,fy=FOCAL,
                                       ppx=WIDTH/2,ppy=HEIGHT/2)
        self.option=mujoco.MjvOption()
        self.option.geomgroup[1]=0 # camera sees course, not its own camera housing

    def capture(self):
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data,camera='front',scene_option=self.option)
        rgb=self.renderer.render().copy()
        exposure=1.0+.025*math.sin(float(self.data.time)*.13)
        rgb=np.clip(rgb.astype(np.float32)*exposure+self.rng.normal(0,1.2,rgb.shape),0,255).astype(np.uint8)
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data,camera='front',scene_option=self.option)
        depth=self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        depth+=self.rng.normal(0,1,depth.shape)*(.002+.0008*np.minimum(depth,10)**2)
        depth=np.round(depth/.001)*.001
        invalid=(depth<.3)|(depth>8)|(self.rng.random(depth.shape)<.012)
        depth[invalid]=0
        return cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),depth.astype(np.float32)

    def close(self):
        self.renderer.close()
