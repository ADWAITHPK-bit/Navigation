# IGVC Full Pipeline — IVDC-2

**Shared vehicle software + MuJoCo validation · Development snapshot**

This branch contains the complete Python autonomy pipeline: neural lane detection,
preserved depth/pothole detection, GPS/IMU/encoder localisation, local A*, pursuit
control, a motor/encoder bridge, and a custom two-motor rover simulation.

The recorded test demonstrates turns and a GPS crossing. **Sustained lane
following after reacquisition is still incomplete.** This is simulation evidence,
not a physically qualified vehicle release.

![Reconstructed IGVC course with physical cones and barricade](docs/figures/course.png)

**[Watch/download the full turning video](https://github.com/ADWAITHPK-bit/Navigation/releases/download/igvc-fullpipeline-2026-11-18/turning_simulation.mp4)**
 · **[Sensor logs](simulation/results/turning/sensor_logs.zip)**
 · **[Detailed results](simulation/results/turning/REPORT.md)**
 · **[Vehicle run guide](IVDC-2/README.md)**

## Recorded result

| Measurement | Result |
|---|---:|
| Simulated duration | 133.6 s |
| Distance travelled | 55.31 m |
| Physical heading change | 181.3° |
| GPS targets reached | 29 / 29 |
| Unequal left/right wheel requests | 854 |
| Nonzero steering frames | 570 |
| Obstacle contacts | 0 |
| Estimated position error, 95th percentile | 0.500 m |
| Estimated heading error, 95th percentile | 0.436° |
| Lane following after GPS | **0.72 m, then a safe stop** |
| Complete acceptance criterion | **Not passed** |

The robot followed the right-hand approach, turned onto a physically unmarked
crossing, used noisy geographic sensor readings to follow the GPS route, turned
onto the opposite side, and reacquired the lane. It then lost usable boundary
coverage. The full acceptance criterion required at least another 3 m of lane
following, so the result is explicitly recorded as incomplete.

![Ground truth, GPS route, steering commands and estimation errors](simulation/results/turning/turning_evidence.png)

The plot shows physical heading change and different wheel requests. Ground-truth
pose is used for synthetic sensor generation and evaluation; it is withheld from
navigation control. The vehicle and simulator import the same navigation code.

## Architecture

```mermaid
flowchart TD
    RGB[RGB camera] --> Neural[MobileNetV2 U-Net + boundary tracker]
    RGB --> Paint[Preserved painted pothole extraction]
    Depth[Aligned depth] --> Hazards[Preserved depth hazards]
    Neural --> Metric[Calibrated metric lane corridor]
    GPS[GPS GGA] --> EKF[GPS / IMU / wheel EKF]
    IMU[IMU measurements] --> EKF
    Encoders[Measured wheel ticks] --> EKF
    Route[Surveyed GPS route] --> Mission[Lane / GPS / reacquire mission]
    EKF --> Mission
    Metric --> Planner[Local A* and clearance checks]
    Paint --> Planner
    Hazards --> Planner
    Mission --> Planner
    Planner --> Control[Pure pursuit + steering-arc check]
    Control --> Gate[Arming, freshness and fault gates]
    Gate --> Bridge[Serial motor / encoder adapter]
    Bridge --> Motors[Independent left and right motors]
    Motors --> Encoders
```

### Perception

- The lane network and supplied checkpoint come from
  [IGVC_lane_detector](https://github.com/sahoopiyushkumar15-cloud/IGVC_lane_detector).
  Both are included, with [commit provenance](IVDC-2/perception/lane_detection/upstream/PROVENANCE.md).
- Image-space boundary nodes are converted into metres using the mounted-camera
  homography. Shared visibility, fit quality and lane width are checked.
- The original depth hazard extraction and painted-pothole functions are retained.
- Obstacles are inflated by the configured robot radius before local planning.

### Localisation and navigation

- Strict NMEA GGA and IMU parsing, stationary calibration and GPS/IMU/encoder EKF.
- Wheel speed feedback, uncertainty and freshness tracking, with raw CSV logging.
- Ordered GPS targets, bounded takeover near the entry, optional guarded pivots,
  confirmed lane reacquisition and optional bounded GPS approach continuation.
- Lane-constrained or forward-sector A*, observed-path pursuit and steering checks.

### Motor interface

- Concrete serial adapter for the documented MCU bridge protocol.
- Wheel-speed requests, command acknowledgements, encoder counters and fault gates.
- Finite command timeouts and reference zero-speed braking behaviour.
- [Reference Arduino Mega firmware](IVDC-2/hardware/firmware/serial_bridge/serial_bridge.ino),
  intentionally disabled until hardware pins, geometry, limits and gains are set.

The actual motor-controller model and braking electronics still require mapping
and qualification. The firmware was not flashed or validated on the vehicle.

## Custom robot and camera view

The simulated rover has **one motor per drive wheel**, plus an unpowered caster
with swivel and rolling joints. Assumed geometry: 0.14 m drive-wheel radius,
0.60 m track and approximately 25.7 kg total mass. These are surrogate dimensions.

![Two independently driven wheels and a passive caster](docs/figures/robot.png)

![Actual perception output beside MuJoCo vehicle view and telemetry](docs/figures/perception.png)

MuJoCo integrates gravity, tyre contacts/friction and finite torque at 200 Hz.
The sensor adapter supplies noisy RGB/depth, quantised encoders, checksum-valid
geographic GPS fixes, IMU bias/noise and heading drift. The optional GPS crossing
has a real resurfaced area in the rendered world; paint is not simply hidden from
the controller by a software flag.

## Repository layout

```text
IVDC-2/
  perception/             Neural lane adapter + preserved depth/paint hazards
  localisation/           GPS / IMU / encoder EKF and diagnostics
  navigation/             Integrated runner, mission, A* interfaces and pursuit
  hardware/               Serial adapter, protocol, configuration and firmware
  tests/                  Vehicle regression tests
  tools/                  Checkpoint smoke test
simulation/
  assets/                 Course texture and generation provenance
  run.py                  Shared-code MuJoCo runner
  scene.py                Custom rover, cones, barricade and unmarked section
  adapters.py             Camera, sensor and motor-controller models
  sensor_model.py         WGS84 reference and noise parameters
  turning_case.py         Surveyed geographic route
  turning_report.py       Video/log packaging and evaluation plots
  results/turning/         Final report, figures, assessment and sensor-log archive
docs/
  figures/                Actual course, robot and perception renders
  ORIGINAL_NAVIGATION.md  Existing ROS 2 / Gazebo project guide
src/                      Existing ROS 2 navigation workspace, preserved
```

The existing ROS 2/Nav2/Gazebo workspace remains under `src/`. Its original
documentation is retained in [docs/ORIGINAL_NAVIGATION.md](docs/ORIGINAL_NAVIGATION.md).
The Python pipeline in `IVDC-2` has its own entry point and simulation harness.

## Install — desktop Python 3.11

Clone this branch and recreate the environment from the repository root:

```powershell
git clone --branch IGVC-Fullpipeline --single-branch https://github.com/ADWAITHPK-bit/Navigation.git
Set-Location Navigation
python -m venv IVDC-2/.venv
.\IVDC-2\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
.\IVDC-2\.venv\Scripts\python.exe -m pip install -r IVDC-2/requirements.txt -r IVDC-2/requirements-test.txt -r simulation/requirements.txt
```

On Linux, use `IVDC-2/.venv/bin/python` in place of the Windows interpreter path.
Jetson deployment needs a PyTorch/torchvision and RealSense build matching its
JetPack/Python version. [Deployment and hardware details](IVDC-2/README.md).

## Test without a vehicle

```powershell
.\IVDC-2\.venv\Scripts\python.exe -m pytest IVDC-2/tests simulation/tests -q
.\IVDC-2\.venv\Scripts\python.exe IVDC-2/tools/check_lane_model.py IVDC-2/perception/lane_detection/upstream/sample_track.png
```

The recorded shared-code test suite passed **59 tests**. Tests include motor
signs/limits/faults, encoder fusion, lane geometry, preserved detector behaviour,
observed-path steering, bounded GPS takeover and lane-reacquisition transitions.

## Run the turning / GPS handoff simulation

```powershell
.\IVDC-2\.venv\Scripts\python.exe simulation/run.py --case turning_handoff --duration 240 --output simulation/results/my_run
```

The run writes its video, live trace, mission transitions, route, noise settings,
source hashes and raw sensor messages beneath
`simulation/results/my_run/turning_handoff/`.

```powershell
.\IVDC-2\.venv\Scripts\python.exe simulation/turning_report.py simulation/results/my_run/turning_handoff
```

See [TURNING_README.md](simulation/TURNING_README.md) for sensor models and log
columns. Existing case options also include clear lane, blocked lane, camera/GPS/
encoder dropouts and processing-delay experiments. The recorded scenario models
100 ms processing and 25 ms transport latency; these assumptions do not certify
the onboard computer's timing.

## Camera dry run

Connect the D455, close competing camera processes, then run:

```powershell
.\IVDC-2\.venv\Scripts\python.exe IVDC-2/navigation/run.py
```

This displays perception/planning and software commands. Live motor operation
requires a populated measured configuration, compatible controller bridge,
GPS/IMU setup, physical emergency stops and braking qualification. Start with
[the drive protocol](IVDC-2/hardware/PROTOCOL.md) and
[remaining work](IVDC-2/REMAINING_WORK.md).

## Recorded evidence and limitations

- [Full results report](simulation/results/turning/REPORT.md)
- [Machine-readable assessment](simulation/results/turning/summary.json)
- [Sensor-log ZIP](simulation/results/turning/sensor_logs.zip)
- [Full turning video](https://github.com/ADWAITHPK-bit/Navigation/releases/download/igvc-fullpipeline-2026-11-18/turning_simulation.mp4)
- [Code changes for turning and braking](IVDC-2/CHANGES_TURNING.md)
- [Restoration and storage notes](docs/RESTORE_AND_STORAGE.md)
- [Source/asset attribution](docs/THIRD_PARTY.md)

The log archive contains raw GPS/IMU/encoder messages, true and noisy sensors,
motor requests, encoder feedback, covariance and pose traces, mission transitions,
route, calibration, noise settings and the exact MuJoCo world.

**Remaining failure:** lane coverage was lost after 0.72 m of post-GPS following.
Physical hardware integration, sensor mounting/calibration, firmware compilation,
braking/current limits, real-time deadlines, weather/terrain and outdoor validation
remain. This seeded simulated run is not evidence of field-ready autonomy.

The trained checkpoint is committed. Virtual environments and caches are rebuilt
locally; large video is attached to the release. Intermediate failed-run videos
remain local. Original source and third-party notices are retained.
