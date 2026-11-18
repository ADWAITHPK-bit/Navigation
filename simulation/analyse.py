"""Create a reproducible report from completed runs and verify video decoding."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent/'IVDC-2'
sys.path.insert(0,str(PROJECT/'navigation'))
from vehicle import PurePursuit,VehicleConfig


def main():
    root=HERE/'results'
    runs={
        'Perception + navigation':root/'validated/perception_navigation/course',
        'GPS/IMU/encoders fused':root/'validated/course',
        'Blocked lane':root/'validated/blocked',
        'Camera dropout':root/'validated/camera_dropout',
        '200 ms processing / watchdog':root/'validated/timing_stress/course',
    }
    records=[];video_checks=[]
    for name,path in runs.items():
        summary=json.loads((path/'summary.json').read_text())
        with (path/'trace.csv').open(newline='',encoding='utf-8') as f:
            rows=list(csv.DictReader(f))
        commands=np.array([float(r['cmd_w']) for r in rows])
        summary['label']=name
        summary['nonzero_steering_commands']=int(np.count_nonzero(np.abs(commands)>1e-8))
        summary['maximum_absolute_angular_command_rad_s']=float(np.max(np.abs(commands)))
        hashes=json.loads((path/'source_hashes.json').read_text())
        summary['source_hashes_verified_again']=all(hashlib.sha256((PROJECT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
        if not summary['source_hashes_verified_again']:raise RuntimeError('Vehicle source changed')
        first_fault=next((r for r in rows if 'TIMEOUT' in r['status'] or 'fault bits' in r['status']),None)
        if first_fault:
            summary['first_fault_time_s']=float(first_fault['t'])
            summary['travel_after_first_fault_m']=float(rows[-1]['travel'])-float(first_fault['travel'])
        records.append(summary)
        cap=cv2.VideoCapture(str(path/'simulation.mp4'))
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
        samples=[]
        for frame in (0,count//2,count-1):
            cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
            ok,image=cap.read()
            if not ok or image.shape[:2]!=(720,1280) or image.std()<5:
                raise RuntimeError(f'Video decoding failed: {path}, frame {frame}')
            samples.append(frame)
            if frame==count//2:
                cv2.imwrite(str(path/'midpoint.png'),image)
        cap.release()
        video_checks.append(dict(run=name,frames=count,fps=fps,duration_s=count/fps,
                                 decoded_samples=samples,width=1280,height=720))
    cfg=VehicleConfig()
    follower=PurePursuit(cfg)
    path=[(0,0),(0,2.1),(.6,2.7)]
    command=follower.compute(path,measured_speed_m_s=.6)
    proof=dict(path=path,lookahead_m=cfg.lookahead_m,maximum_lookahead_m=cfg.max_lookahead_m,
               speed_adjusted_lookahead_m=cfg.lookahead_m+cfg.lookahead_speed_gain_s*.6,
               linear_command=command.linear_m_s,angular_command=command.angular_rad_s,
               note='Actual follower chooses a target on the straight artificial approach, before the lateral lane path.')
    (root/'assessment.json').write_text(json.dumps(dict(runs=records,steering_diagnostic=proof),indent=2),encoding='utf-8')
    (root/'video_checks.json').write_text(json.dumps(video_checks,indent=2),encoding='utf-8')
    shutil.copy2(runs['Perception + navigation']/'simulation.mp4',root/'igvc2_simulation.mp4')
    shutil.copy2(runs['Perception + navigation']/'course_with_obstacles.png',root/'course_with_obstacles.png')
    shutil.copy2(runs['Perception + navigation']/'robot_model.png',root/'robot_model.png')
    lines=['# IVDC-2 simulation results','',
      'The production IVDC-2 algorithms were imported unchanged. The robot did **not complete the course**.',
      '', '[Watch the requested perception/navigation video](igvc2_simulation.mp4).', '',
      'The video shows real MuJoCo renders, actual neural lane outputs, the planned path and telemetry. Playback is 1x simulated time.', '',
      '| Run | Simulated time | Travel | Obstacle contacts | Outcome |',
      '|---|---:|---:|---:|---|']
    for r in records:
        lines.append(f'| {r["label"]} | {r["simulation_duration_s"]:.1f} s | {r["travel_m"]:.2f} m | {r["obstacle_contact_pairs"]} | {r["final_status"]} |')
    lines += ['', '## Findings', '',
      '1. **Steering remains zero.** Every recorded angular command in these runs was zero. The planner starts at x=0 in the first visible lane row, often about 2 m ahead. AutoNav prepends the origin; pure pursuit looks only 0.8 m ahead (about 1.1 m with speed adjustment). Its target therefore lies on that straight approach rather than the lateral lane path. The production follower diagnostic also returns zero angular velocity for `[(0,0),(0,2.1),(0.6,2.7)]`. This needs a general vehicle-code fix, then the same simulation should be rerun.',
      '2. **Lane robustness is incomplete.** Tracking works initially, but cone/boundary ambiguity and short shared coverage produce `NEURAL: INSUFFICIENT COVERAGE` / `NEURAL: NEED TWO BOUNDARIES`, commanding zero. The robot cannot recover and complete this course.',
      '3. **Depth obstacles are detected.** Up to seven hazards were reported on the main course, and the fully blocked run had no recorded obstacle contact. This does not establish successful detours: the steering commands were zero.',
      '4. **The painted marker was not reported.** All runs recorded zero painted-pothole detections despite a 0.61 m flat white marker being present. A focused rendered probe also returned no pothole with 763 accepted white pixels; the cause is not simply an entirely empty paint mask. Blob shape/fragmentation, projection and rendering need investigation before claiming detection works.',
      '5. **Processing and watchdog budgets conflict.** Main runs model 100 ms perception/planning delay plus 25 ms transport delay. A separate 200 ms processing-delay run tripped the 200 ms MCU watchdog and the real host adapter latched the fault. Actual desktop processing timings are recorded, but concurrent recording/rendering affects them; no onboard real-time qualification is claimed.',
      '6. **Zero command is not mechanical braking.** This surrogate disables torque at zero, so it coasts/creeps. Peak actual speed reached about 0.70 m/s despite a 0.60 m/s command limit. Braking and speed-loop behaviour need hardware-specific calibration; zero command alone does not establish stopping distance.',
      '', '## What was actually executed', '',
      '- `IVDC-2/perception/lane_detection/neural_lane.py` and the supplied trained GitHub checkpoint.',
      '- Existing painted-pothole functions, depth hazard detector, lane mask, A*, AutoNav, pure pursuit and Vehicle command interface.',
      '- Real SerialDrive wheel-target conversion / acknowledgements / faults, and the existing GPS/IMU parsers and wheel-fusing EKF.',
      '- Only camera acquisition, serial transport, sensor clocks, motor electronics and the physical world are simulated. This harness calls the real algorithm classes/functions; it does not run the physical RealSense driver, actual serial ports, OpenCV keyboard arming loop or Arduino binary.',
      '- Source SHA-256 manifests were checked again after the runs. No ground-truth lane/path/position was supplied to navigation. Ground truth is used for synthetic sensor generation and evaluation only.',
      '', '## Realism and limitations', '',
      'The 40.0 x 34.3 m course is an image-based reconstruction with assumed scale and obstacle placement. The approximately 25.7 kg rover uses a 0.14 m drive-wheel radius, 0.60 m track, two torque-limited motors and an unpowered swivel/rolling caster. These are surrogate dimensions, not measurements of your vehicle. Cones and barricades are rigid fixed objects. Painted-boundary clearance uses the configured 0.35 m evaluation disc rather than an exact swept chassis footprint.',
      '',
      'MuJoCo integrates gravity, tyre contacts/friction, caster motion and finite motor torque at 200 Hz. The controller runs at 50 Hz, encoders at 20 Hz, IMU at 50 Hz and GPS at 1 Hz. RGB/depth are actual MuJoCo renders with added image noise, depth noise, quantisation and invalid pixels; GNSS has correlated position drift and IMU heading has bias/random walk. The D455 optical physics, weather, sensor SDK filtering, real terrain, motor electrical behaviour and brakes are not fully reproduced.',
      '',
      'GPS/IMU noise in the corrected fused run stayed below about 0.82 m position error and 0.76 degrees heading error in the generated measurements. No organiser GPS route was invented; mission operation is lane mode, with localisation supplying readiness/speed where enabled.',
      '', '## Files', '',
      '- [Course image with physical obstacles, vehicle hidden](course_with_obstacles.png)',
      '- [Custom robot model render](robot_model.png)',
      '- [Full fused-sensor video](validated/course/simulation.mp4)',
      '- [Blocked-lane video](validated/blocked/simulation.mp4)',
      '- [Camera-dropout video](validated/camera_dropout/simulation.mp4)',
      '- [Timing/watchdog video](validated/timing_stress/course/simulation.mp4)',
      '- [Machine-readable assessment and steering diagnostic](assessment.json)',
      '- [Video decoding checks](video_checks.json)',
      '',
      'Each run folder also contains `trace.csv`, `sensor_events.csv`, `summary.json`, `source_hashes.json`, simulated camera calibration and the exact MuJoCo XML. Initial development runs outside `validated/` include a corrected simulator timestamp bug and are not the final evidence; their false localisation stop must not be attributed to the vehicle code.',
      '', '## Next changes to the shared vehicle code', '',
      'Fix the pursuit/visible-path connection first; validate nonzero steering and curved paths. Then investigate painted-marker segmentation, improve boundary confidence/coverage, reconcile compute and watchdog deadlines, and implement/controller-test braking and speed governing. Apply changes to IVDC-2 itself, not to a second simulator-only navigator. No such production fixes were applied during this testing task.'
    ]
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(runs=len(records),videos_verified=len(video_checks),primary_video=str(root/'igvc2_simulation.mp4'),
                         source_hashes_verified=all(r['source_hashes_verified_again'] for r in records),steering_diagnostic=proof),indent=2))


if __name__=='__main__':main()
