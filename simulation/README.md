# MuJoCo simulation of the actual IVDC-2 stack

Latest: [turning/GPS/lane-reacquisition results](results/turning/REPORT.md),
[turning video](https://github.com/ADWAITHPK-bit/Navigation/releases/download/igvc-fullpipeline-2026-11-18/turning_simulation.mp4),
[sensor logs](results/turning/sensor_logs.zip) and
[turning test guide](TURNING_README.md). The earlier straight/obstacle results
below are historical baselines; shared navigation and braking have since been
upgraded in IVDC-2 itself.

Start with [the results report](results/REPORT.md) and
[the recorded perception/navigation run](results/igvc2_simulation.mp4).

The supplied course images were used to reconstruct the asphalt/lane surface and
the cone/barricade style. Cones and barricades are physical 3D objects; the rover
has one motor per drive wheel and a passive caster with swivel and roll joints.

This folder contains only simulation/adaptation/reporting code. The detector,
checkpoint, hazard extraction, A*, mission, follower, vehicle interface, serial
adapter and localisation classes are imported directly from `../IVDC-2`.
Production source hashes are captured and verified. There is no map-aware
steering shortcut and no separate hand-written lane follower.

Final verification: **48 tests passed in 1.61 seconds**; five videos had their
first, midpoint and final frames decoded successfully. Test output is recorded
in `results/pytest-results.xml`; video checks are in `results/video_checks.json`.

## Install and run

From the workspace root, using the IVDC-2 environment already created:

```powershell
.\IVDC-2\.venv\Scripts\python.exe -m pip install -r .\simulation\requirements.txt

# Requested perception/navigation-only run:
.\IVDC-2\.venv\Scripts\python.exe .\simulation\run.py --case course --localisation off --duration 45 --output .\simulation\results\validated\perception_navigation

# Same course with noisy GPS/IMU and encoder EKF enabled:
.\IVDC-2\.venv\Scripts\python.exe .\simulation\run.py --case course --duration 90 --output .\simulation\results\validated

# Obstruction and sensor fault cases:
.\IVDC-2\.venv\Scripts\python.exe .\simulation\run.py --case blocked --duration 30 --output .\simulation\results\validated
.\IVDC-2\.venv\Scripts\python.exe .\simulation\run.py --case camera_dropout --duration 20 --output .\simulation\results\validated

# Delay close to the measured desktop compute time:
.\IVDC-2\.venv\Scripts\python.exe .\simulation\run.py --case course --duration 12 --processing-delay .20 --output .\simulation\results\validated\timing_stress

# Rebuild combined report and verify video decoding after all runs:
.\IVDC-2\.venv\Scripts\python.exe .\simulation\analyse.py

# Tests: simulation adapters plus the existing vehicle stack:
.\IVDC-2\.venv\Scripts\python.exe -m pytest .\simulation\tests .\IVDC-2\tests -q
```

Additional supported cases: `clear`, `encoder_dropout`, `gps_dropout`. These are
available for further experiments; not every available case was executed in the
reported run set. `--seed`, `--friction`, `--duration` and `--processing-delay`
control repeatable simulation assumptions. No hardware ports are opened.

## Implementation

- `scene.py`: generated MuJoCo XML, physical geometry and simulated-mount camera
  calibration. Course scale and vehicle dimensions are assumptions.
- `adapters.py`: rendered RGB/depth, noisy GPS/IMU, wheel ticks and a finite-torque
  PI-controlled motor/serial bridge with latency and watchdog.
- `run.py`: connects those adapters to unchanged IVDC-2 algorithms, gates motion
  on readiness/faults, measures outcome and writes logs/videos.
- `video.py`: sensor view, chase view, evaluation map and telemetry at 1x simulated
  playback speed. It does not replace sensor input with the overview map.
- `diagnose.py`: replays recorded sensor messages through the unchanged EKF.
- `analyse.py`: validates source manifests/video decoding and writes the report.

The default simulation models a deterministic 100 ms processing delay and 25 ms
command transport delay. Actual desktop inference/planning wall times are logged
separately. This is an offline physics test, not an assertion that the entire
onboard loop meets real-time deadlines. The 200 ms delay case exposes the current
watchdog incompatibility rather than silently increasing the timeout.

The physical RealSense/serial drivers and Arduino binary are not run. The vehicle
GUI's arming/fault handling is represented by the harness supervisor; its core
navigation/control functions are the production ones. In perception/navigation
mode, localisation is not a steering/readiness input, matching operation without
a localisation configuration. The optional fused mode uses actual simulated
sensor messages through the production parsers/EKF, with no invented GPS route.

## Artifacts and image provenance

- `assets/course_asphalt.png`: image-generation edit of the supplied reference;
  see [the exact prompt and provenance](assets/GENERATION.md).
- `results/course_with_obstacles.png`: actual MuJoCo render with vehicle hidden.
- `results/robot_model.png`: custom rover render.
- `results/igvc2_simulation.mp4`: primary perception/navigation video.
- `results/validated/`: final runs, XML, calibration, source hashes, CSV sensor
  messages, control traces, summaries and individual videos.

This is a synthetic reconstruction of the reference environment. It cannot
establish outdoor reliability, actual braking or actual vehicle dimensions.
The robot did not complete the course; the report explains the observed failures.

