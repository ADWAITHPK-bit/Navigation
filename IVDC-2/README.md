# IVDC-2: neural lanes, motor bridge and encoder localisation

The later turning/GPS-handoff upgrade is documented in
[CHANGES_TURNING.md](CHANGES_TURNING.md). It fixes observed-path steering, adds
guarded GPS pivots and confirmed lane reacquisition, and updates the reference
controller's zero-speed braking behaviour. See the
[turning simulation guide](../simulation/TURNING_README.md) for the new test.

This is a separate copy of the integrated `IVDC/IVDC_competition` pipeline.
The original project is unchanged. Integrated lane detection now uses
[IGVC_lane_detector](https://github.com/sahoopiyushkumar15-cloud/IGVC_lane_detector)
at commit `ba0c6f341198ab5ab3198c60fc2c3d7ead2c3cad`, including its trained weights.

**Start in dry run.** The motor controller is not yet identified. A concrete
serial motor/encoder bridge and reference firmware are supplied, but its pins,
protocol connection and measured vehicle parameters must match the actual base.
See [remaining work](REMAINING_WORK.md) and [motor protocol](hardware/PROTOCOL.md).

## What changed and what stayed

| Subsystem | IVDC-2 behaviour |
|---|---|
| Lane boundaries | GitHub MobileNetV2 U-Net + colour recovery + geometric tracker |
| Lane geometry | Boundary nodes projected through camera calibration into metres; width and shared observation-range checks |
| Potholes / stop-line extraction | Original paint masks and metric blob classification retained |
| Depth hazards | Original RealSense processing and hazard tracking retained |
| Obstacle inflation / A* | Existing algorithms retained |
| Mission / pursuit | Shared turning, GPS-handoff and reacquisition improvements; see CHANGES_TURNING.md |
| Motor output | New serial wheel-speed adapter with acknowledgements, fault and freshness checks |
| Localisation | GPS/IMU EKF now accepts measured encoder speed and a noisy lateral-velocity constraint |
| Live fault handling | Sensor/drive faults stop and disarm; press `s` after recovery; latched adapter faults require restart |

The old lane file remains as an unchanged geometry/paint-hazard/display utility.
Its `LaneTracker` does not run in the new integrated lane path. Depth detection,
hazard inflation and A* are unchanged. AutoNav and pursuit were later upgraded
for turning and GPS handoff. Tests verify preserved detector/planner hashes,
equal pothole/stop-line outputs and the new navigation behaviour.

The saved bird's-eye lateral extent was widened from +/-1.5 m to +/-2.5 m so the
old crop does not exclude a 3.05 m lane. The actual homography and depth mount
calibration are unchanged; recalibrate them on the real camera mount.

## Layout

```text
hardware/
  serial_drive.py                     Host drive + encoder adapter
  drive_config.example.json           Required measured hardware configuration
  PROTOCOL.md                         MCU wire protocol and integration contract
  firmware/serial_bridge/             Reference Mega PWM+DIR controller firmware
perception/
  perception_main.py                  Shared camera / preserved hazards / planner
  lane_detection/
    neural_lane.py                    GitHub boundaries -> metric lane adapter
    lane_config.json                  Width, observation-span, fit and device settings
    upstream/                         Vendored source, checkpoint, sample and provenance
    lane_detector_V1.py               Preserved geometry and paint hazard utilities
  igvc-not-ivdc/                      Preserved depth hazards / A*
localisation/core/                    GPS + IMU + encoder fusion and logging
navigation/run.py                     Integrated dry-run/live entry point
tests/                                Offline regression and integration tests
tools/check_lane_model.py             Actual checkpoint sample test and latency output
```

The older `navigation/navigator.py`, `obstacle_demo.py` and Frozen Lake demo are
retained standalone tools. Use **`navigation/run.py`** for this integrated pipeline.

## Install

Python **3.11** was used for desktop validation. In PowerShell, from `IVDC-2`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

A matched PyTorch/torchvision build is required. The desktop CPU test used:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
```

`requirements-desktop-tested.txt` records this machine's exact installed package
versions. It includes CPU wheels; install it with
`--extra-index-url https://download.pytorch.org/whl/cpu` if reproducing that desktop
environment. For Jetson, use the torch/torchvision and RealSense builds compatible
with its JetPack/Python version; do not copy this Windows virtual environment.

The local `.venv` created during this task already has desktop test dependencies,
the RealSense SDK and the CPU neural runtime installed. The supplied checkpoint
loads without downloading an additional ImageNet backbone.

## Verify without hardware

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe .\tools\check_lane_model.py .\perception\lane_detection\upstream\sample_track.png
.\.venv\Scripts\python.exe .\navigation\run.py --help
```

The model check writes mask, overlay and latency results to
`tests/artifacts/lane/`. It verifies image-space inference, not camera calibration.
See [validation results](VALIDATION.md).

## Camera dry run: no motors

Connect the D455 over USB 3 and close any other process using it:

```powershell
.\.venv\Scripts\python.exe .\navigation\run.py
```

This runs neural lanes, preserved potholes/depth hazards, A*, AutoNav and pursuit,
displaying commands without opening a motor port. `--calibrate` redoes the lane
homography. Press `c` over clear flat ground to recalibrate depth mounting; `m`
shows masks; `q` exits. The existing depth algorithm still records but does not
compensate roll.

`perception/lane_detection/lane_config.json` controls allowed metric lane widths,
minimum observed spans, fit error, device (`auto`/`cpu`/`cuda`) and CPU threads.
The adapter requires both boundaries and does not extrapolate their shared
observed range into the planner. It disables upstream held-boundary output rather
than treating old pixel locations as fresh observations after vehicle movement.
`--lane-model` and `--lane-config` can select another checkpoint/config file.

## Configure the vehicle

1. Confirm a differential-drive base and controller connection.
2. Copy `hardware/drive_config.example.json` to `hardware/drive_config.json`.
   Replace every null and the port placeholder with measured values. No guessed
   geometry is enabled by default.
3. Implement the documented bridge on the controller, using the reference MCU
   firmware where appropriate. Its default hardware enable is false. If using
   another controller's native API, provide an adapter implementing `send(twist)`,
   `close()`, `health()` and `set_feedback_callback(callback)`.
4. Verify forward motor/encoder signs, wheel-speed control, controller watchdog,
   physical emergency stops and stopping behaviour with the wheels raised first.
5. Set GPS and IMU ports in a copy of `localisation/config_motion.json`; existing
   defaults are `COM3`/9600 and `COM6`/115200. Measure the true startup bearing.

See [the protocol document](hardware/PROTOCOL.md) for packet fields, encoder counts,
frame signs, fault bits, measurement noise and custom-adapter feedback format.

## Integrated live run after hardware qualification

From `IVDC-2`, using the measured true bearing clockwise from north:

```powershell
$bearing = Read-Host 'Measured true startup bearing in degrees'
$runStamp = Get-Date -Format 'yyyyMMdd-HHmmss'
.\.venv\Scripts\python.exe .\navigation\run.py --drive-config .\hardware\drive_config.json --localisation-config .\localisation\config_motion.json --start-bearing-deg $bearing --localisation-log "logs/run-$runStamp.csv" --max-linear-m-s 0.2
```

Hold still until localisation is ready. The program starts disarmed; `s` arms,
`x` disarms and `q` stops/exits. Fresh accepted encoder feedback, GPS and IMU are
required. Encoder/serial faults stop the host output; the MCU watchdog must stop
independently if the process stalls. The example's 0.2 m/s is a software command
limit, not a measured speed or braking guarantee. Set `--robot-radius-m` from the
actual footprint.

For GPS course mode, replace the nulls in `navigation/route.json` with distinct
numeric latitude/longitude pairs and add `--route .\navigation\route.json`.
Forward translation remains restricted to the observed sector; the optional
guarded pivot can align an out-of-sector GPS target. Finish-line stopping remains
unimplemented. The optional GPS handoff and bounded reacquisition settings are
described in CHANGES_TURNING.md.

The logger records raw wheel observations, fused ENU velocity, covariance,
encoder freshness and signed accumulated wheel distance alongside GPS and IMU.
Encoders improve motion feedback; wheel rotation alone does not establish true
ground motion during slip.

## Remaining work

Controller-specific mapping/firmware, measured geometry, calibration, independent
stopping, gain/noise tuning, onboard latency checks and outdoor course testing
remain. The complete list is in [REMAINING_WORK.md](REMAINING_WORK.md).
