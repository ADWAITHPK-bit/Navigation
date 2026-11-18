# IGVC software review and actual-vehicle integration plan

Reviewed: 18 November 2026.

## Overall assessment

The repository is a useful autonomy prototype, with an integrated perception, localisation, planning and command-generation pipeline. It is suitable for subsystem development and simulated experiments. It is not yet demonstrated to be ready for autonomous operation on the actual vehicle. The most valuable next work is vehicle integration, calibration and measured validation, followed by perception and planning robustness.

This assessment comes from source inspection and the saved simulation results. No physical hardware was tested. Python was not available on PATH in this session, so I did not rerun the simulator. Existing results must not be treated as validation of every current source change.

## Folder structure and which copy to use

```text
IVDC/
  IVDC_competition/                  Integrated stack; best integration starting point
    perception/
      perception_main.py            Shared RGB/depth pipeline and lane planning
      lane_detection/               Lane detection and bird's-eye calibration
      igvc-not-ivdc/                 Depth hazards and grid A*
    localisation/
      core/                         Serial readers, parsers, calibration and EKF
      config_motion.json            Moving-vehicle configuration
    navigation/
      run.py                        Integrated entry point and optional drive adapter
      autonav.py                    Lane / GPS / lane-reacquisition mission
      vehicle.py                    Twist interface and pure pursuit
      route.json                    Unfilled route template; currently invalid JSON
      simulation/                   Separate Frozen Lake learning demo
  IGVC_simulation/                   MuJoCo surrogate-vehicle test harness and results
  perception/perception/perception/ Older/separate perception and navigation copies
  localization/localization/localization/ Separate localisation copy
  Frozen_Lake/                      Separate learning demo
```

There is no top-level folder literally named `IGVC`; the IGVC functionality is spread across these folders. I treated `IVDC_competition` as the integration candidate and inspected the separate simulation evidence. The nested `igvc-not-ivdc` folder alone is only part of the system. Frozen Lake is not an actual vehicle dynamics or hardware integration test.

Multiple copies, the `localization`/`localisation` naming difference, path injection into `sys.path`, and duplicated lane detectors make it easy to run or edit the wrong version. Consolidate these before maintaining the vehicle deployment.

## What it does well

| Capability | What is implemented | Practical value and limit |
|---|---|---|
| Shared sensor pipeline | One aligned RealSense RGB/depth stream | Lanes and depth hazards use a common camera feed. Outdoor performance remains unmeasured. |
| Lane geometry | White/yellow paint masks, metric bird's-eye projection, cubic fits, smoothing and jump rejection | An understandable, lightweight lane-following baseline with useful visual debugging. |
| Obstacle representation | Depth points transformed to ground coordinates, clustered into tracked circles | Supplies metric obstacles with vehicle-radius inflation. |
| Painted potholes | RGB blob detections become inflated planning hazards | Paint markers are included even when depth sees flat ground. This is not real drop-off detection. |
| Local planning | Grid A*, diagonal corner checks and occupancy-aware path simplification | Plans within the inset detected lane corridor. |
| Detour fallback | Current `plan_lane()` tries reachable alternative endpoints when the centre goal fails | Addresses the immediate fixed-goal weakness identified by the old simulation report; needs fresh closed-loop validation. |
| Tracking control | Pure pursuit, curvature-dependent slowing, speed-dependent lookahead | Produces linear/angular commands and checks a one-second steering arc. |
| Mission sequencing | Lane following, ordered GPS targets and lane reacquisition | A useful skeleton for a mixed lane/GPS course. |
| Localisation hygiene | NMEA checksum checks, fix filtering, stationary bias calibration, robust origin, EKF innovation gates and freshness flags | More disciplined than simply steering from raw GPS coordinates. |
| Fault handling | Dry run by default, hardware mode starts disarmed, zero commands for several sensor/planning faults, shutdown stop | Good software foundations; actual braking and independent emergency stopping remain external responsibilities. |
| Diagnostics | Camera overlays, depth views, localisation CSV logs, simulation traces and replay | Helps isolate errors between perception, planning and motion. |

## Main weaknesses and their consequences

### 1. Motor commands are not connected to a supplied hardware driver

`navigation/run.py` accepts a `module:factory` adapter with `send(Twist)` and `close()`, but no implementation for the actual controller is provided. Without an adapter, commands stay inside the process. There is no integrated encoder input, wheel-speed feedback, motor fault status or controller acknowledgement.

The motion model is differential drive. If the real vehicle uses car-like steering, converting a twist into wheel commands is insufficient: steering limits, wheelbase and feasible turning trajectories must be incorporated into control and planning.

### 2. Lane settings do not match the saved wide-lane test

The active detector sets `LANE_WIDTH_M = 1.2` and accepts widths of only 1.0â€“1.6 m. Its comment mentions 10 ft, which does not match 1.2 m. The saved simulation uses a 3.05 m lane and fails with the stock gate. Seven other scenarios change the gate inside the harness.

The detector can estimate a centreline from one boundary, but integrated `build_lane_mask()` requires `TRACKING (2 lines)`. Thus one-line tracking in the detector does not mean the integrated vehicle can keep driving with one visible boundary. Both fits can also coast for up to 15 missed frames, without navigation receiving a separate per-boundary observation age.

### 3. Obstacle avoidance needs current validation and better continuity

The current source already contains alternative-goal detours. The saved README and summary report failures from the earlier fixed-centre-goal behaviour, so they do not establish the performance of this fallback. The fallback can run A* for many candidate endpoints; worst-case processing time on the onboard computer is unknown.

Planning is local and frame based. There is no persistent world-frame obstacle map, explicit unknown-space policy, moving-object prediction or committed detour side. Hazard smoothing/coasting is in the camera frame without ego-motion compensation, which can distort positions during vehicle turns or missed detections.

### 4. Camera geometry is fragile on a moving vehicle

The saved lane projection assumes a fixed flat ground plane. Depth geometry uses fixed height and pitch. The saved hazard calibration includes about 1.89 degrees of roll, but the active depth transform does not apply roll. Suspension motion, ramps and uneven ground can invalidate these assumptions.

Planning starts in the camera ground frame, not an explicitly calibrated chassis/control frame. The saved bird's-eye view begins 0.5 m ahead; the steering check extrapolates the first observed lane corridor through this near-field gap. Camera offset, front overhang and swept vehicle footprint need explicit treatment.

### 5. Terrain and visibility coverage are limited

Paint detection uses brightness, colour and blob-shape thresholds. Faded paint, shadows, glare and unusual ground textures therefore need field testing. The depth detector accepts an above-ground height band; it does not implement reliable negative-obstacle/drop-off detection or terrain traversability.

The integrated validity check only requires 25% nonzero depth in a central image region. It does not prove that the intended path is observed and clear. Invalid pixels elsewhere are not represented as unknown occupied/cautious regions in the planner.

### 6. Localisation lacks motion feedback and uncertainty-based motion gating

The supplied relative-mode configuration uses GPS position corrections and IMU heading, with horizontal inertial acceleration disabled in that mode. There is no wheel-odometry fusion. GPS noise is configured at 2 m standard deviation, while waypoint arrival defaults to a 1 m radius; these values require measured tuning and do not establish one-metre arrival accuracy.

Navigation checks freshness/readiness but does not gate motion on the EKF covariance. Fresh IMU data can still leave the manager reporting readiness after a rejected yaw correction or excessive tilt. These quality conditions should become explicit navigation health constraints. Serial timestamps are host reception times, which do not account for sensor or transport latency.

### 7. Mission coverage is incomplete

GPS targets behind the robot or outside the narrow forward planning sector cause a stop; there is no recovery-turn behaviour. Finish-line/mission-complete stopping is absent from integrated navigation. The lane detector produces `stop_line_m`, but the integrated planner/mission does not consume it. A detector output alone is not a stopping behaviour.

The supplied `navigation/route.json` contains bare `latitude` and `longitude` identifiers and is invalid JSON. It must be replaced with real numeric coordinates before route loading can succeed.

### 8. Safety remains dependent on the unfinished drive integration

Software zero commands do not establish braking distance or disable propulsion if Python freezes or the computer loses power. The repository does not implement the hardware emergency-stop chain, independent motor watchdog or measured braking model. Acceleration and jerk limits are absent from the integrated command path.

Transient camera/depth faults stop the software output but generally leave the system armed, allowing automatic resumption when data returns. Define which faults require a latched stop and deliberate rearming. Frame age is measured from host receipt, not from the camera exposure timestamp, so buffered old frames need separate detection.

### 9. Deployment and verification need engineering work

Dependencies are largely unpinned, no complete runtime environment is declared, and old setup guidance mentions Python 3.6/3.8 even though the integrated source uses newer Python features, including modern type annotations and `Path.is_relative_to`. Select and test a compatible interpreter and camera SDK on the actual computer rather than relying on the old instructions. The integrated runner depends on OpenCV windows and keyboard arming; it lacks a headless vehicle-operation interface. No dedicated automated test suite for the integrated stack was found.

## What the saved simulation actually establishes

The saved summary records five passes from eight scenarios:

| Scenario | Saved result | Interpretation |
|---|---|---|
| Stock wide-lane gate | Fail | Vehicle remains stopped with incompatible lane-width settings. |
| Clear straight lane | Pass | About 6.01 m progress in an idealised lane. |
| Avoidable barrel | Fail | Hazard detected; earlier centre-goal planning remains stopped. |
| Painted pothole | Fail | Marker detected; earlier centre-goal planning remains stopped. |
| Fully blocked lane | Pass | Appropriate stop in this test. |
| Lane â†’ GPS â†’ lane | Pass | Straight/simple handoff works with simulated localisation. |
| Camera dropout on low grip | Pass | Emulated timeout produces zero; approximately 0.17 m travel after zero. |
| GPS dropout | Pass | Zero when the last accepted fix expires; approximately 0.05 m travel after zero. |

These use a surrogate differential-drive vehicle, idealised rendering and low-noise GPS. They do not measure physical driver behaviour, outdoor detection, actual braking, curved-course completion or current detour performance. Five of eight is scenario coverage evidence, not a general reliability percentage.

## Prioritised upgrade plan

| Priority | Upgrade | Completion evidence |
|---|---|---|
| P0 | Record actual drive type, dimensions, wheel radius/track or wheelbase, payload, camera/IMU/GNSS offsets and controller protocol | One measured vehicle configuration, with consistent coordinate frames and units. |
| P0 | Implement the drive adapter and embedded wheel-speed control; add encoder feedback, controller health and communication watchdog | Correct signed motion and measured speed on raised wheels; controller stops when commands cease or the host disconnects. |
| P0 | Integrate independent emergency stops, manual takeover, braking and fault latching | Demonstrated stop without relying on the navigation process, followed by deliberate restart. |
| P0 | Correct lane-width settings, replace route placeholders and recalibrate sensors on the mounted vehicle | Dry-run output matches measured lane geometry, distances, heading and obstacle positions. |
| P0 | Rerun the current source in simulation, including the detour fallback | Closed-loop barrel/pothole detours succeed; fully blocked lanes still stop; deadline overruns are measured. |
| P1 | Fuse wheel odometry, IMU and GNSS; add covariance and heading-quality motion gates | Quantified position/heading errors during straight motion, turns and dropouts. |
| P1 | Calibrate camera-to-body transforms and model actual footprint/swept volume; handle pitch and roll | Measured clearance around turns, ramps and close obstacles with the real payload. |
| P1 | Make speed limits depend on measured braking, latency, curvature and visibility | Demonstrated stopping envelope on representative surfaces, with acceleration limits and immediate emergency braking. |
| P1 | Add observation confidence/age, unknown-space handling and ego-motion-compensated obstacle persistence | Occlusion and partial-depth tests do not silently become clear paths. |
| P1 | Complete finish/stop behaviour, waypoint-turn recovery and mission fault states | End-to-end course tests terminate correctly and recover only under defined conditions. |
| P1 | Consolidate packages, pin the tested environment, add headless operation and synchronised recording | Repeatable deployment and replay on the onboard computer. |
| P2 | Improve paint segmentation or add learned segmentation after collecting labelled outdoor failures | Measured improvement on a held-out dataset, with latency within budget. |
| P2 | Consider complementary sensing and higher-accuracy GNSS if measured coverage/accuracy requires them | Added sensors resolve a documented failure mode; integration is validated. |
| P2 | Consider ROS 2 interfaces and standard controller/localisation components | Clearer frame transforms, sensor timing, recording and hardware interfaces; migration is optional. |

For a differential-drive base using this project's positive-right angular convention, wheel linear targets are `v_left = v + omega * track/2` and `v_right = v - omega * track/2`. Convert these to wheel angular speed with measured wheel radius, then verify wiring signs and effective track experimentally. Do not directly map desired vehicle speed to raw PWM without a calibrated feedback loop.

For braking design, begin with `distance = speed * total_latency + speed^2 / (2 * measured_deceleration) + margin`, then validate against measured stops. This is a planning estimate, not a substitute for vehicle testing, slope effects or controller fault analysis.

## Recommended order for physical validation

1. Record/replay sensor data while stationary and manually driven; verify axes, units, timestamps, paint and obstacle geometry.
2. Test raised-wheel motor mapping, encoder signs, watchdog, controller faults and emergency stops.
3. Test controlled low-speed straight motion and turns in a clear area; measure speed tracking and stopping distances.
4. Test lane following, partial lane loss and offset obstacles; include genuinely blocked lanes and missing depth.
5. Test GPS handoff, angled/out-of-view targets, localisation faults and finish behaviour.
6. Repeat outdoors on curves and ramps with the actual payload, logging commands and measured motion together.

Before choosing hardware or writing the final adapter, the remaining vehicle facts are drive type, controller model/protocol, encoder availability, measured dimensions, onboard computer/runtime, exact GPS/IMU devices and existing emergency-stop/brake wiring.

## External reference checks

- ROS 2's differential-drive controller documents wheel feedback, wheel geometry, command timeouts and velocity/acceleration limits: https://control.ros.org/master/doc/ros2_controllers/diff_drive_controller/doc/userdoc.html
- The official `robot_localization` navigation-satellite transform documentation describes combining odometry, heading and GNSS in a common frame: https://github.com/cra-ros-pkg/robot_localization/blob/rolling-devel/doc/navsat_transform_node.rst
- RealSense documents D455 RGB colour problems in bright sunlight, relevant to the current colour-threshold detector: https://support.realsenseai.com/hc/en-us/articles/360058987613-Intel-RealSense-Depth-Camera-D455-shows-reddish-color-in-RGB-image-when-there-is-bright-sunlight

No source code or calibration was changed during this review.

