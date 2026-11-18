# Turning, noisy geographic navigation and lane reacquisition

This test starts on the marked right-hand approach, steers around the top-right
bend, follows surveyed GPS waypoints across a physically unmarked section, then
turns onto the marked left side and attempts to resume camera lane following.
The controller receives noisy GPS/IMU and measured wheel ticks, not the simulator
pose. Ground truth is recorded separately for evaluation.

## Run

From the workspace root:

```powershell
.\IVDC-2\.venv\Scripts\python.exe .\simulation\run.py --case turning_handoff --duration 240 --output .\simulation\results\turning\new_run
```

Use a new output directory to preserve existing recordings. Watch `progress.json`,
`live_trace.csv` and `mission_transitions.json` in the run folder during execution.
The finished run writes `simulation.mp4` and the logs below.

## Shared vehicle-code improvements

The four pre-change files are preserved in `baselines/pre_turn_upgrade/`.
Changes were applied to the actual `IVDC-2` files, not a simulator-only follower:

- Lane planning approaches the detected centre at the first visible row.
- Pure pursuit can aim beyond the artificial approach into the observed path;
  otherwise a short lookahead produced zero steering even for curved paths.
- GPS targets outside the forward sector can use an opt-in pivot, checked against
  inflated hazards. The configured circle must contain the full rotating body.
  The simulated rover uses a 0.42 m radius. The hardware CLI exposes
  `--allow-gps-pivot`; it remains disabled by default.
- Reacquisition requires three consecutive usable lane paths, rather than one
  potentially spurious frame.
- When paint becomes unusable within 3 m of the surveyed entry, GPS can navigate
  to that entry without waiting for the vehicle to coast into its arrival radius.
  This is exposed as `--gps-handoff-distance-m` in the hardware runner.
- `--reacquire-extension-m` optionally continues a bounded GPS approach beyond
  the exit in the direction of the final route segment while seeking lanes. The
  simulation uses 3 m; hardware defaults to zero. It stops if the extension is
  exhausted without usable lanes, and keeps the same depth/obstacle checks.
- Fresh zero-speed requests regulate wheel speed to zero in both the reference
  firmware and its finite-torque controller model. This requires compatible
  motor electronics; E-stop/fault/watchdog disable is still independent.

Depth hazards, painted-pothole extraction, A*, localisation and the trained lane
network were not replaced. The simulator provides a camera calibration with a
4 m bird's-eye extent for the wider opposite-side view; it is not calibration
for a physical camera mount.

## Noise and geographic coordinates

`sensor_model.py` defines a WGS84 ENU/ECEF/geodetic reference and `NoiseConfig`.
`adapters.py:SensorWorld` is the runtime generator:

- GPS at 1 Hz: correlated position bias/random walk plus 0.18 m standard-deviation
  white noise. It emits checksum-valid NMEA GGA in latitude/longitude.
- IMU at 50 Hz: yaw bias, 0.12 degree white yaw noise, bias random walk, gyro bias
  and noise, and noisy body acceleration.
- Encoders at 20 Hz: quantised cumulative wheel ticks from the physics joints.

The exact configured parameters are saved in `noise_config.json`.
`route.json` contains surveyed geographic targets in the same format accepted by
the real vehicle runner. `route_world_reference.json` is for scenario inspection
and plotting only. The controller does not read those world-coordinate points.
These are synthetic GPS measurements; satellite RF, multipath and correction
services are not physically reproduced.

## Saved video and sensor logs

| File | Contents |
|---|---|
| `simulation.mp4` | RGB/perception, physical rover, route map and mission telemetry |
| `sensor_events.csv` | All raw GPS, IMU and wheel messages in time order |
| `gps_raw.csv` | NMEA GGA fixes with simulated reception timestamps |
| `imu_raw.csv` | Nine-field IMU rows, angles/rates in radians and SI acceleration |
| `wheel_raw.csv` | Encoder-derived speed, yaw rate and wheel distance observations |
| `sensor_truth.jsonl` | True and noisy GPS/heading values, explicitly evaluation-only |
| `motor_commands.csv` | Actual serial left/right wheel requests |
| `encoder_feedback.csv` | MCU acknowledgements, counters and controller timestamps |
| `trace.csv` / `live_trace.csv` | Fused/true pose, commands, covariance, sensor health and lane/GPS phase |
| `mission_transitions.json` | Entry, waypoint advancement and lane-reacquisition events |
| `route.json` | GPS entry, interior waypoints and exit |
| `source_hashes.json` | Vehicle-module and checkpoint versions used by this run |
| `world.xml` | Exact custom MuJoCo robot/course model |
| `sensor_calibration.json` | Simulated camera mount/homography and bird's-eye geometry |
| `summary.json` | Completion, steering, contact and pose-error metrics |

`diagnose.py RUN_FOLDER` replays the raw stream through the saved localisation
configuration. It loads the startup heading offset from `localisation_config.json`.

## What constitutes success

Success requires an actual physical heading change and unequal wheel commands,
GPS-controlled translation while usable lane boundaries are absent, all route
targets accepted, lane reacquisition, and at least three further metres of lane
following without obstacle contact. A straight trace or a mission-mode label by
itself is insufficient. `summary.json:mission_completed` records the complete
criterion; failures and partial attempts are retained.

The simulation uses assumed vehicle dimensions, tyre friction, control gains and
processing/transport delays. A successful run demonstrates this configured
scenario; it does not qualify physical braking, hardware timing or outdoor safety.
