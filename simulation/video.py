"""Recorded sensor view, MuJoCo chase view and evaluation-only telemetry."""
from pathlib import Path
import math

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from scene import HALF_X, HALF_Y


def label(image,text,xy=(12,26),color=(245,245,245),scale=.6):
    cv2.putText(image,text,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,(0,0,0),3,cv2.LINE_AA)
    cv2.putText(image,text,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)


class Recording:
    def __init__(self,model,data,out,texture,homography,case):
        self.model,self.data,self.out=model,data,Path(out)
        self.case=case
        self.renderer=mujoco.Renderer(model,height=480,width=640)
        self.writer=imageio.get_writer(str(self.out/'simulation.mp4'),fps=10,codec='libx264',
                                      quality=8,macro_block_size=16,ffmpeg_log_level='error')
        self.map=cv2.imread(str(texture))
        self.homography=homography
        self.frames=0
        self.first_time=None
        self.trace=[]
        self.last_frame=None
        self.route_world=[]

    def intro(self):
        # High-resolution course image with the vehicle hidden.
        renderer=mujoco.Renderer(self.model,height=960,width=1280)
        options=mujoco.MjvOption();options.geomgroup[1]=0
        renderer.update_scene(self.data,camera='overview',scene_option=options)
        cv2.imwrite(str(self.out/'course_with_obstacles.png'),cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR))
        camera=mujoco.MjvCamera()
        camera.lookat[:]=self.data.qpos[:3]+[0,0,.3]
        camera.distance=3;camera.azimuth=135;camera.elevation=-25
        renderer.update_scene(self.data,camera=camera)
        cv2.imwrite(str(self.out/'robot_model.png'),cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR))
        renderer.close()

    def frame(self,image,lane,detector,path,row):
        sensor=image.copy()
        # Projection uses only lane/path outputs and the fixed camera calibration.
        inv=np.linalg.inv(self.homography)
        def pixels(ground):
            return cv2.perspectiveTransform(np.asarray(ground,np.float32).reshape(-1,1,2),inv).reshape(-1,2).astype(np.int32)
        if lane is not None and lane.centre is not None:
            forward=np.linspace(lane.observed_forward_min,lane.observed_forward_max,40)
            for polynomial,color in ((lane.left,(255,160,0)),(lane.right,(0,255,255))):
                pts=pixels(np.column_stack((forward,np.polyval(polynomial,forward))))
                cv2.polylines(sensor,[pts],False,color,3,cv2.LINE_AA)
        if path is not None and not path.blocked and len(path.points)>1:
            pts=pixels([(y,-x) for x,y in path.points])
            cv2.polylines(sensor,[pts],False,(70,255,70),3,cv2.LINE_AA)
        label(sensor,'ACTUAL IVDC-2 RGB / NEURAL LANES / A*')
        label(sensor,row['lane_status'][:55],(12,454),color=(70,255,110) if lane is not None and lane.centre is not None else (70,120,255),scale=.48)
        camera=mujoco.MjvCamera()
        camera.lookat[:]=self.data.qpos[:3]+[0,.0,.2]
        camera.distance=5.5;camera.azimuth=math.degrees(row['heading'])-125;camera.elevation=-35
        self.renderer.update_scene(self.data,camera=camera)
        chase=cv2.cvtColor(self.renderer.render(),cv2.COLOR_RGB2BGR)
        label(chase,'MUJOCO: TWO MOTORS + PASSIVE SWIVEL CASTER')
        canvas=np.full((720,1280,3),(25,24,22),np.uint8)
        canvas[:480,:640]=sensor;canvas[:480,640:]=chase
        miniature=cv2.resize(self.map,(280,240))
        self.trace.append((row['x'],row['y']))
        def map_pixel(x,y):
            return int((x+HALF_X)/(2*HALF_X)*280),int((HALF_Y-y)/(2*HALF_Y)*240)
        if self.route_world:
            cv2.rectangle(miniature,map_pixel(-12.7,17.15),map_pixel(12.7,10.05),(110,110,105),-1)
            route_pixels=np.array([map_pixel(x,y) for x,y in self.route_world],np.int32)
            cv2.polylines(miniature,[route_pixels],False,(255,210,70),1)
            for i,point in enumerate(route_pixels):
                cv2.circle(miniature,tuple(point),2,(100,240,100) if i<row.get('target_index',0) else (255,210,70),-1)
        pts=np.array([map_pixel(x,y) for x,y in self.trace],np.int32)
        if len(pts)>1:cv2.polylines(miniature,[pts],False,(0,220,255),2)
        cv2.circle(miniature,map_pixel(row['x'],row['y']),4,(0,0,255),-1)
        label(miniature,'EVALUATION MAP',(8,20),scale=.42)
        canvas[480:,:280]=miniature
        x=300
        phase=f'{row.get("mode","LANE")} {row.get("target_index",0)}/{row.get("target_count",0)}'
        label(canvas,f'IVDC-2 | {self.case} | t={row["t"]:.1f}s | {phase}',(x,510),scale=.6)
        label(canvas,row['status'][:90],(x,542),color=(100,230,150) if row['cmd_v']>0 else (80,170,255),scale=.58)
        label(canvas,f'Measured {row["speed"]:.2f} m/s   command v={row["cmd_v"]:.2f} m/s  w={row["cmd_w"]:+.2f} rad/s',(x,574))
        label(canvas,f'Depth hazards {row["hazards"]}   painted potholes {row["potholes"]}   EKF ready {row["ready"]}',(x,606))
        label(canvas,f'Travel {row["travel"]:.2f} m   obstacle contacts {row["contacts"]}   inference+plan {row["processing_ms"]:.0f} ms',(x,638))
        if self.route_world:
            text=f'Pose error {row["position_error_m"]:.2f} m | heading error {row["heading_error_deg"]:+.1f} deg | noisy GPS/IMU'
        else:
            text='Synthetic sensors with noise/drift. Shared vehicle code; no ground-truth steering.'
        label(canvas,text,(x,670),scale=.48)
        label(canvas,'SIMULATION EVIDENCE - not a physical vehicle test. Playback 1x simulated time.',(x,699),scale=.47)
        if self.first_time is None:self.first_time=row['t']
        target=max(1,round((row['t']-self.first_time)*10)+1)
        while self.frames<target:
            self.writer.append_data(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB))
            self.frames+=1
        self.last_frame=canvas

    def close(self):
        if self.last_frame is not None:
            cv2.imwrite(str(self.out/'final_frame.png'),self.last_frame)
        self.writer.close();self.renderer.close()
