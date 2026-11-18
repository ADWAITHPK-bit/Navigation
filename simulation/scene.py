"""Measured-unit surrogate course and a two-motor rover with a swivel caster.

Geometry is an explicit simulation assumption, not a measurement of the vehicle.
"""
from pathlib import Path
import json
import math

import numpy as np

HERE = Path(__file__).resolve().parent
HALF_X, HALF_Y = 20.0, 17.15
RADIUS, TRACK = .14, .60
CAM_HEIGHT, CAM_TILT = 1.013486, 22.078264
WIDTH, HEIGHT, FOCAL = 640, 480, 455.0


def frustum(name, r0, r1, z0, z1, segments=24):
    vertices = []
    for z, r in ((z0, r0), (z1, r1)):
        vertices.extend((r*math.cos(a), r*math.sin(a), z)
                        for a in np.linspace(0, 2*math.pi, segments, endpoint=False))
    faces = []
    for i in range(segments):
        j = (i+1) % segments
        faces.extend(((i, j, segments+j), (i, segments+j, segments+i)))
    for i in range(1, segments-1):
        faces.extend(((0,i+1,i), (segments,segments+i,segments+i+1)))
    return (f'<mesh name="{name}" vertex="' + ' '.join(f'{v:.6f}' for p in vertices for v in p) +
            '" face="' + ' '.join(str(v) for p in faces for v in p) + '"/>')


def obstacles():
    # Match reference object types, distributed around the reconstructed course.
    cones = []
    for x in (-12,-6,0,6,12):
        cones.extend(((x,-16.45),(x+1,-13.65)))
    for y in (-10,-4,2,8,13):
        cones.extend(((19.25,y),(15.9,y+1),(-19.1,y),(-15.6,y+1)))
    cones.extend(((-17,15.0),(-13,14.5),(13.6,14.5),(17.8,15.2),
                  (-7,12.1),(6,11.7)))
    # A passable intruding barricade and a second roadside barricade.
    barriers = [dict(x=3.8,y=-14.10,yaw=0.0), dict(x=17.65,y=11.8,yaw=math.pi/2)]
    potholes = [dict(x=-.2,y=-15.4,radius=.305)]
    return cones, barriers, potholes


def make_scene(case='course', friction=.8):
    bands = [(0,.22,.18,.125,'orange'),(.22,.32,.125,.100,'white'),
             (.32,.45,.100,.065,'orange'),(.45,.52,.065,.045,'white'),
             (.52,.64,.045,.008,'orange')]
    meshes=''.join(frustum(f'cone_band{i}',r0,r1,z0,z1) for i,(z0,z1,r0,r1,_) in enumerate(bands))
    cones,barriers,potholes=obstacles()
    if case=='turning_handoff':
        # Roadside barricade, not a GPS goal hidden inside a physical obstacle.
        barriers=[dict(x=19.45,y=12.0,yaw=math.pi/2)]
    objects=[]
    if case != 'clear':
        for i,(x,y) in enumerate(cones):
            parts=[f'<geom name="cone{i}_base" type="box" pos="0 0 .025" size=".22 .22 .025" material="rubber"/>']
            parts += [f'<geom name="cone{i}_band{j}" type="mesh" mesh="cone_band{j}" pos="0 0 .05" material="{color}"/>'
                      for j,(*_,color) in enumerate(bands)]
            objects.append(f'<body name="cone{i}" pos="{x} {y} 0">'+''.join(parts)+'</body>')
        for i,b in enumerate(barriers):
            # Alternating raised slats and broad feet provide real depth returns.
            parts=[f'<geom name="barrier{i}_base" type="box" pos="0 0 .13" size=".62 .25 .13" material="orange"/>',
                   f'<geom name="barrier{i}_rail" type="box" pos="0 0 .46" size=".60 .09 .28" material="orange"/>']
            for j in range(6):
                parts.append(f'<geom name="barrier{i}_stripe{j}" type="box" pos="{-.5+j*.2} -.095 .47" size=".045 .006 .24" euler="0 .3 0" material="white"/>')
            objects.append(f'<body name="barrier{i}" pos="{b["x"]} {b["y"]} 0" euler="0 0 {b["yaw"]}">'+''.join(parts)+'</body>')
        for i,p in enumerate(potholes):
            objects.append(f'<geom name="painted_pothole{i}" type="cylinder" pos="{p["x"]} {p["y"]} .0015" size="{p["radius"]} .001" rgba=".98 .98 .98 1" contype="0" conaffinity="0"/>')
    if case == 'blocked':
        objects.append('<geom name="blocked_barricade" type="box" pos="-7 -15.15 .45" size=".25 1.6 .45" material="orange"/>')
    if case=='turning_handoff':
        # Native 3D resurfaced asphalt hides middle/top paint. No software mask
        # or privileged lane-absence flag is supplied to the detector.
        objects.append('<geom name="unmarked_crossing" type="box" pos="0 13.6 .0008" size="12.7 3.55 .0008" material="unmarked_asphalt" contype="0" conaffinity="0"/>')
    start_pos='17.85 7.5 .145' if case=='turning_handoff' else '-12 -15.15 .145'
    start_yaw=0.0 if case=='turning_handoff' else -math.pi/2
    tilt=math.radians(CAM_TILT)
    fy=math.degrees(2*math.atan(HEIGHT/(2*FOCAL)))
    # Local x=right, y=forward. Yaw -90 degrees faces world +x initially.
    xml=f'''<mujoco model="IVDC-2 reference-course rover">
      <compiler angle="radian"/>
      <option timestep=".005" integrator="implicitfast" cone="elliptic" gravity="0 0 -9.81"/>
      <size njmax="3000" nconmax="500"/>
      <visual><global offwidth="1280" offheight="960"/><quality shadowsize="2048"/>
        <headlight ambient=".25 .25 .25" diffuse=".45 .45 .45" specular=".1 .1 .1"/>
        <map znear=".02" zfar="120"/></visual>
      <default><geom friction="{friction} .008 .0005" solref=".012 1" solimp=".95 .99 .001"/></default>
      <asset>
        <texture type="skybox" builtin="gradient" rgb1=".48 .65 .82" rgb2=".92 .94 .96" width="512" height="3072"/>
        <texture name="asphalt" type="2d" file="{(HERE/'assets/course_asphalt.png').as_posix()}"/>
        <texture name="unmarked_noise" type="2d" builtin="flat" rgb1=".36 .36 .35" mark="random" markrgb=".32 .32 .31" random=".35" width="512" height="512"/>
        <material name="unmarked_asphalt" texture="unmarked_noise" texrepeat="12 4" texuniform="false" specular="0"/>
        <material name="ground" texture="asphalt" texrepeat="1 1" texuniform="false" reflectance="0" specular="0" shininess=".1"/>
        <material name="orange" rgba="1 .27 .015 1" specular=".12"/>
        <material name="white" rgba=".96 .96 .94 1" specular=".1"/>
        <material name="rubber" rgba=".035 .04 .045 1"/>
        <material name="blue" rgba=".05 .28 .55 1" specular=".3"/>
        {meshes}
      </asset>
      <worldbody>
        <light name="sun" directional="true" pos="-15 -10 30" dir=".35 .2 -1" diffuse=".75 .74 .70" ambient=".25 .25 .25" castshadow="true"/>
        <geom name="apron" type="plane" pos="0 0 -.006" size="100 100 .1" rgba=".36 .37 .38 1" contype="0" conaffinity="0"/>
        <geom name="ground" type="box" pos="0 0 -.05" size="{HALF_X} {HALF_Y} .05" material="ground"/>
        <camera name="overview" pos="0 0 52" xyaxes="1 0 0 0 1 0" fovy="{math.radians(40)}"/>
        {''.join(objects)}
        <body name="rover" pos="{start_pos}" euler="0 0 {start_yaw}">
          <freejoint name="base"/>
          <geom name="chassis" type="box" pos="0 .02 .10" size=".245 .29 .075" mass="19" material="blue" group="1"/>
          <geom name="battery" type="box" pos="0 -.04 .22" size=".16 .16 .045" mass="4" rgba=".15 .15 .17 1" group="1"/>
          <geom name="mast" type="capsule" fromto="0 0 .18 0 0 {CAM_HEIGHT-.145}" size=".017" mass=".2" rgba=".22 .23 .25 1" group="1"/>
          <geom name="camera_case" type="box" pos="0 0 {CAM_HEIGHT-.145}" size=".045 .025 .018" mass=".07" rgba=".15 .15 .16 1" group="1"/>
          <camera name="front" pos="0 .035 {CAM_HEIGHT-.145}" xyaxes="1 0 0 0 {math.sin(tilt)} {math.cos(tilt)}" fovy="{math.radians(fy)}"/>
          <body name="left_wheel" pos="-.30 -.10 0">
            <joint name="left" type="hinge" axis="-1 0 0" damping=".03" armature=".015"/>
            <geom name="left_tyre" type="cylinder" size=".14 .04" euler="0 {math.pi/2} 0" mass="1.1" material="rubber" condim="6" group="1"/>
          </body>
          <body name="right_wheel" pos=".30 -.10 0">
            <joint name="right" type="hinge" axis="-1 0 0" damping=".03" armature=".015"/>
            <geom name="right_tyre" type="cylinder" size=".14 .04" euler="0 {math.pi/2} 0" mass="1.1" material="rubber" condim="6" group="1"/>
          </body>
          <body name="caster_swivel" pos="0 .31 -.015">
            <joint name="caster_yaw" type="hinge" axis="0 0 1" damping=".025" armature=".001"/>
            <geom name="caster_fork" type="capsule" fromto="0 0 0 0 -.045 -.065" size=".012" mass=".1" rgba=".4 .4 .42 1" contype="0" conaffinity="0" group="1"/>
            <body name="caster_wheel" pos="0 -.045 -.065">
              <joint name="caster_roll" type="hinge" axis="-1 0 0" damping=".001" armature=".0001"/>
              <geom name="caster_tyre" type="cylinder" size=".06 .018" euler="0 {math.pi/2} 0" mass=".12" material="rubber" friction=".55 .002 .0001" condim="6" group="1"/>
            </body>
          </body>
        </body>
      </worldbody>
      <actuator><motor name="motor_left" joint="left" ctrllimited="true" ctrlrange="-8 8"/>
                <motor name="motor_right" joint="right" ctrllimited="true" ctrlrange="-8 8"/></actuator>
      <sensor><jointpos name="left_encoder" joint="left"/><jointpos name="right_encoder" joint="right"/>
              <jointvel name="left_speed" joint="left"/><jointvel name="right_speed" joint="right"/></sensor>
    </mujoco>'''
    # MuJoCo camera fovy is always degrees, independent of compiler angle.
    xml=xml.replace(f'fovy="{math.radians(40)}"','fovy="40"')
    xml=xml.replace(f'fovy="{math.radians(fy)}"',f'fovy="{fy}"')
    return xml


def calibration():
    """Simulated mount calibration only; no lane geometry enters perception."""
    import cv2
    tilt=math.radians(CAM_TILT)
    ground=np.float32([(1.2,.6),(1.2,-.6),(3.8,-.6),(3.8,.6)])
    fwd,left=ground.T
    z=fwd*math.cos(tilt)+CAM_HEIGHT*math.sin(tilt)
    uv=np.stack((WIDTH/2-FOCAL*left/z,
                 HEIGHT/2+FOCAL*(CAM_HEIGHT*math.cos(tilt)-fwd*math.sin(tilt))/z),axis=1).astype(np.float32)
    return cv2.getPerspectiveTransform(uv,ground)


if __name__=='__main__':
    (HERE/'results/course.xml').write_text(make_scene(),encoding='utf-8')
