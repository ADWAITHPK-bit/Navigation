"""Package a completed turning run, sensor logs and independently checked plots."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import zipfile

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent/'IVDC-2'
sys.path.insert(0,str(PROJECT))
from sensor_model import GeoReference


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    run=args.run.resolve();out=HERE/'results/turning'
    summary=json.loads((run/'summary.json').read_text())
    with (run/'trace.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    def col(name):return np.array([float(r[name]) for r in rows])
    t=col('t');x=col('x');y=col('y');theta=np.unwrap(col('heading'))
    route=json.loads((run/'route_world_reference.json').read_text())['points_m']
    route=np.asarray(route)
    mode=np.array([r['mode'] for r in rows])
    ex=x+col('estimated_east')-col('true_east')
    ey=y+col('estimated_north')-col('true_north')
    hashes=json.loads((run/'source_hashes.json').read_text())
    verified=all(hashlib.sha256((PROJECT/name).read_bytes()).hexdigest()==h for name,h in hashes.items())
    if not verified:raise RuntimeError('Shared source changed after the run; retain the run source version')
    commands=[]
    with (run/'motor_commands.csv').open(newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f):
            fields=r['raw'].split(',');ts=float(r['simulation_time'])-10
            if ts>=0 and len(fields)==5:commands.append((ts,float(fields[2]),float(fields[3])))
    commands=np.asarray(commands)
    unequal=int(np.count_nonzero(np.abs(commands[:,1]-commands[:,2])>.01))
    # Evaluation only: remove paint that the native resurfacing geom covers.
    reference=cv2.imread(str(HERE/'assets/course_asphalt.png'))
    visible_paint=(cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY)>205).astype(np.uint8)
    h,w=visible_paint.shape
    c0,c1=round((-12.7+20)/40*w),round((12.7+20)/40*w)
    r1=round((17.15-10.05)/34.3*h)
    visible_paint[:r1,c0:c1]=0
    clearance=cv2.distanceTransform(1-visible_paint,cv2.DIST_L2,5)/(w/40)
    margins=[]
    for r in rows:
        c=int(np.clip((float(r['x'])+20)/40*w,0,w-1))
        pr=int(np.clip((17.15-float(r['y']))/34.3*h,0,h-1))
        margin=float(clearance[pr,c])-.42
        r['visible_paint_margin_m']=margin;margins.append(margin)
    with (run/'evaluated_trace.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    gps=[];geo=GeoReference()
    with (run/'sensor_truth.jsonl').open(encoding='utf-8') as f:
        for line in f:
            item=json.loads(line)
            if item['sensor']=='gps' and item['t']>=10:
                point=geo.local.convert(item['noisy_lat'],item['noisy_lon'],0)
                gps.append(point[:2])
    gps=np.asarray(gps)
    styles={'LANE':('#dff1df','Camera lane following'),'WAYPOINT':('#fff0cd','GPS waypoints'),
            'REACQUIRE_LANE':('#e9ddf6','Reacquiring lane')}
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    ax=axes[0,0]
    image=plt.imread(HERE/'assets/course_asphalt.png')
    ax.imshow(image,extent=(-20,20,-17.15,17.15),origin='upper',alpha=.65)
    ax.add_patch(Rectangle((-12.7,10.05),25.4,7.1,facecolor='#777874',alpha=.95))
    ax.plot(route[:,0],route[:,1],'o--',color='#f2a900',markersize=3,label='Surveyed GPS targets')
    ax.scatter(gps[:,0],gps[:,1],s=4,color='#76a887',alpha=.35,label='Noisy GPS fixes')
    ax.plot(x,y,color='#0063a8',linewidth=2,label='Physics ground truth')
    ax.plot(ex,ey,color='#b12f83',linewidth=1,linestyle='--',label='EKF estimate (ENU aligned)')
    ax.scatter([x[0],x[-1]],[y[0],y[-1]],c=['#0c7932','#c72b24'],s=40,zorder=5)
    ax.set(xlim=(-20,20),ylim=(-7,17),xlabel='East / world x (m)',ylabel='North / world y (m)',
           title='Actual turns and unmarked GPS crossing')
    ax.set_aspect('equal');ax.legend(fontsize=7,loc='lower right')
    ax=axes[0,1]
    ax.plot(t,np.degrees(theta),label='Actual heading',linewidth=2)
    est=np.unwrap(col('estimated_heading'))
    est+=2*math.pi*round((theta[0]-est[0])/(2*math.pi))
    ax.plot(t,np.degrees(est),'--',label='Fused heading')
    ax.set(xlabel='Simulation time (s)',ylabel='Heading (degrees, unwrapped)',title='Physical steering, not equal wheel outputs')
    ax.legend();ax.grid(alpha=.2)
    ax=axes[1,0]
    ax.plot(commands[:,0],commands[:,1],label='Left requested wheel speed',linewidth=1)
    ax.plot(commands[:,0],commands[:,2],label='Right requested wheel speed',linewidth=1)
    ax.set(xlabel='Simulation time (s)',ylabel='Wheel speed command (rad/s)',title=f'Unequal wheel commands: {unequal}')
    ax.legend(fontsize=8);ax.grid(alpha=.2)
    ax=axes[1,1]
    ax.plot(t,col('position_error_m'),color='#b12f83',label='EKF position error (m)')
    ax.plot(t,np.abs(col('heading_error_deg')),color='#0063a8',label='Absolute heading error (degrees)')
    ax.set(xlabel='Simulation time (s)',ylabel='Error (units in legend)',title='Estimated pose versus withheld ground truth')
    ax.legend(fontsize=8);ax.grid(alpha=.2)
    for ax in (axes[0,1],axes[1,0],axes[1,1]):
        begin=0
        for i in range(1,len(rows)+1):
            if i==len(rows) or mode[i]!=mode[begin]:
                ax.axvspan(t[begin],t[i-1],color=styles[mode[begin]][0],alpha=.35,zorder=-5)
                begin=i
    fig.suptitle('IVDC-2: lane → turn → noisy GPS → opposite lane',fontsize=15)
    fig.savefig(run/'turning_evidence.png',dpi=170)
    plt.close(fig)
    capture=cv2.VideoCapture(str(run/'simulation.mp4'))
    frames=int(capture.get(cv2.CAP_PROP_FRAME_COUNT));fps=capture.get(cv2.CAP_PROP_FPS)
    checks=[]
    for fraction in (0,.15,.5,.8,1):
        index=min(frames-1,round((frames-1)*fraction))
        capture.set(cv2.CAP_PROP_POS_FRAMES,index);ok,im=capture.read()
        if not ok or im.std()<5:raise RuntimeError(f'Video failed at frame {index}')
        cv2.imwrite(str(run/f'frame_{int(fraction*100):03d}.png'),im)
        checks.append(index)
    capture.release()
    summary['unequal_wheel_command_count']=unequal
    summary['source_hashes_verified_after_run']=verified
    summary['video_duration_s']=frames/fps
    summary['video_frames_verified']=checks
    summary['turning_demonstrated']=bool(abs(summary['heading_change_deg'])>=120 and unequal>20)
    summary['minimum_visible_paint_margin_m']=min(margins)
    summary['complete_acceptance_pass']=bool(summary['mission_completed'] and summary['obstacle_contact_pairs']==0 and
        summary['turning_demonstrated'] and summary['driving_in_unmarked_zone_frames']>20)
    (run/'verified_assessment.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    for source,name in ((run/'simulation.mp4','turning_simulation.mp4'),
                        (run/'turning_evidence.png','turning_evidence.png'),
                        (run/'verified_assessment.json','summary.json')):
        shutil.copy2(source,out/name)
    with zipfile.ZipFile(out/'sensor_logs.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for file in run.iterdir():
            if file.suffix.lower() in ('.csv','.json','.jsonl','.xml'):
                archive.write(file,file.name)
    status='PASS' if summary['complete_acceptance_pass'] else 'NOT COMPLETE'
    lines=['# Turning / GPS / lane-reacquisition results','',f'**Outcome: {status}.**','',
       '[Watch the full video](turning_simulation.mp4) · [Download sensor logs](sensor_logs.zip) · [Trajectory and control plots](turning_evidence.png)','',
       '| Measurement | Result |','|---|---:|',
       f'| Simulated duration | {summary["simulation_duration_s"]:.1f} s |',
       f'| Distance travelled | {summary["travel_m"]:.2f} m |',
       f'| Actual heading change | {summary["heading_change_deg"]:.1f}° |',
       f'| GPS targets reached | {summary["targets_reached"]}/{summary["target_count"]} |',
       f'| Unequal left/right requests | {unequal} |',
       f'| Nonzero steering frames | {summary["nonzero_steering_frames"]} |',
       f'| GPS driving frames with no usable lane | {summary["gps_driving_without_lane_frames"]} |',
       f'| Driving frames in physically unmarked section | {summary["driving_in_unmarked_zone_frames"]} |',
       f'| Lane following after GPS | {summary["lane_following_after_gps_m"]:.2f} m |',
       f'| Obstacle contact pairs | {summary["obstacle_contact_pairs"]} |',
       f'| Estimated position error, 95th percentile | {summary["estimated_position_error_p95_m"]:.3f} m |',
       f'| Estimated heading error, 95th percentile | {summary["estimated_heading_error_p95_deg"]:.3f}° |','',
       f'Stop reason: {summary["stop_reason"]}.','',
       '## What proves steering and handoff','',
       'The evidence uses physical heading and wheel-joint motion, not only a commanded turn. GPS/IMU/encoder messages pass through the same parsers and EKF as the vehicle. Geographic route targets enter the real AutoNav mission. Ground-truth pose is withheld from control and used only for sensor generation, logging and evaluation.', '',
       f'Mission modes observed: {", ".join(summary["mission_modes"])}. The complete acceptance condition requires all GPS targets, confirmed lane reacquisition, at least three more metres of lane following, physical turns, motion through the unmarked crossing and no obstacle contact.', '',
       '## Shared code, world and braking changes','',
       'The earlier straight-run steering fault was fixed in IVDC-2 itself: detected-centre approach, observed-path pursuit lookahead, guarded opt-in GPS pivots, bounded early GPS takeover near the surveyed entry, and optional bounded GPS continuation while reacquiring lanes. Hardware CLI flags expose the same behaviour. The lane network, depth/pothole detectors, A* and EKF were retained.', '',
       'Fresh zero-speed requests now use opposing speed-control torque in the reference firmware and its finite-torque simulator counterpart. Fault/watchdog/E-stop disable still removes drive. This braking behaviour requires compatible physical electronics, configured gains and current/energy limits; the Arduino firmware was not flashed or hardware-validated.', '',
       'A simulator-only overlapping collision-floor error was corrected: the resurfacing patch and background apron are visual surfaces, while the actual course ground is the collision floor. Surveyed approach targets were moved clear of boundary cones. These world/configuration corrections are recorded in world.xml and route.json.', '',
       'Failed attempts are retained: attempt01 encountered the duplicate-floor encoder fault; attempt02 completed both turns/crossing but contacted a cone before reacquisition with the coast model; attempt03 stopped when paint was lost before the GPS entry. These are not counted as passes.', '',
       '## Logs and reproducibility','',
       f'Full run folder: `{run.relative_to(HERE).as_posix()}`.', '',
       '`sensor_logs.zip` contains the ordered raw sensor stream, separate GPS/IMU/wheel files, true versus noisy sensors, motor requests, encoder responses, fused covariance/pose and ground-truth traces, waypoint transitions, geographic route, noise settings, simulated camera calibration, world XML and source hashes.', '',
       'The source hashes were verified after this run. Navigation Python code was imported directly from IVDC-2; there is no map-aware simulator follower. The Arduino firmware is represented by the documented controller model, not executed as a binary.', '',
       'The old `boundary_margin` column is a reference-texture metric and includes middle paint hidden by the resurfacing geom. `evaluated_trace.csv:visible_paint_margin_m` corrects that evaluation mask and uses the configured 0.42 m disc. It is not a swept-chassis boundary certification.', '',
       'This is one seeded, synthetic scenario with assumed geometry, friction, noise and 100 ms processing plus 25 ms transport delays. It is not a real GPS receiver/RF test or a qualification of actual vehicle braking, outdoor perception or real-time performance. See TURNING_README.md for model parameters and rerun commands.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(outcome=status,summary=summary,video=str(out/'turning_simulation.mp4'),logs=str(out/'sensor_logs.zip')),indent=2))


if __name__=='__main__':main()
