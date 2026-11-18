# Remaining work before actual-vehicle operation

This original checklist predates the turning upgrade. See
`CHANGES_TURNING.md` and `../simulation/results/turning/REPORT.md` for the latest
shared-code changes and results. The turning test reached all GPS targets and
reacquired the lane, but sustained lane following still failed after 0.72 m.

## Implemented in IVDC-2

- The requested repository's MobileNetV2 U-Net, colour mask and boundary tracker
  are now the active integrated lane detector. Its complete trained checkpoint
  is included, with commit provenance. No training is required to load it.
- Metric conversion uses the existing camera homography; lane planning is
  restricted to the shared observed boundary range. Pixel steering guesses and
  the old lane tracker are not used for integrated navigation.
- Original depth hazard detection, painted pothole/stop-line extraction, hazard
  inflation, A*, AutoNav mission and pursuit remain. Regression tests check the
  relevant unchanged source hashes and matching paint-hazard outputs.
- There is a concrete serial motor/encoder adapter: wheel-speed conversion,
  curvature-preserving wheel limits, command acknowledgements, telemetry age and
  plausibility checks, startup/shutdown zero and fault handling.
- Measured encoder speeds enter the GPS/IMU EKF, with a noisy nonholonomic lateral
  constraint and innovation rejection. Accepted encoder updates are required for
  readiness during live driving. Signed distance and encoder-derived yaw are
  recorded; encoder yaw is diagnostic, not double-fused as independent heading.
- Live sensor faults disarm the run. The supplied MCU reference includes a local
  command timeout and PI wheel-speed control, with output disabled until its
  hardware configuration is supplied.

## Vehicle information still needed

1. Confirm differential drive versus car-like steering. This implementation
   targets differential drive; a steering vehicle needs a different kinematic
   adapter and steering-feasible planning/control.
2. Supply the motor-controller model, native protocol and connection. The new
   host adapter speaks the documented bridge protocol, not every controller's
   native API. Map the reference bridge to the controller or supply a native
   adapter exposing the same measured feedback and health contract.
3. Measure wheel radius, effective track width, effective encoder ticks per wheel
   revolution, forward encoder/motor signs and allowed wheel speed. Populate
   `hardware/drive_config.json`. Null placeholders intentionally reject live use.
4. Set GPS/IMU ports, verify the IMU CSV's units and mounting, and measure the true
   startup bearing. Relative IMU mode needs that bearing for ENU wheel fusion.

## Work that still requires the vehicle

- Map MCU pins and controller enable/brake signals, compile/flash the appropriate
  firmware, and tune wheel-speed gains. Reference firmware was not compiled or
  tested on your electronics. No firmware was flashed during this task.
- Verify independent physical emergency stops, manual takeover and braking. MCU
  monitoring and host zero commands do not establish an independent stop chain.
- Calibrate the camera homography and depth geometry on the mounted vehicle;
  verify camera-to-body offsets, actual footprint, pitch/roll effects and the
  near-field visibility gap. Existing calibration was copied, not measured anew.
- Validate the neural detector on your camera/course, including curves, glare,
  occlusions and painted potholes. The upstream hood mask is fixed by image
  proportions, so check it against the real chassis. Tune lane width/span/error
  settings in `perception/lane_detection/lane_config.json` from measurements.
- Measure actual speed, travelled distance, heading and stopping distance under
  load. Tune wheel observation noise for slip; encoders alone cannot establish
  ground speed when the wheels spin. Sensor timing still uses host reception
  timestamps, with controller time used for tick deltas.
- Benchmark the **whole** loop on the onboard computer. The current 250 ms stale
  plan guard and 200 ms example command timeout must be met. Desktop model-only
  timing does not qualify the Jetson or the full control loop.
- Replace route placeholders with organiser-provided numeric coordinates and
  test lane -> GPS -> lane transitions and stale/rejected GPS/IMU/encoder data.

## Earlier limitations intentionally outside this change

- Automatic finish/stop-line mission behaviour still needs implementation.
  Guarded opt-in GPS recovery pivots now exist but need hardware qualification.
  Stop-line detection is
  retained, but it does not itself command mission stopping.
- Persistent world-frame obstacle mapping, ego-motion-compensated hazard tracks,
  unknown-depth occupancy, moving-object prediction and real drop-off/terrain
  detection remain future work. Hazard algorithms were preserved as requested.
- Hardware acceleration/braking profiles and validated swept-footprint handling
  remain vehicle integration work. Neither ROS migration nor a sensor replacement
  is required just to use the interfaces added here.

## Verification performed

- Offline tests cover command signs/saturation, invalid configuration, serial
  faults, acknowledgements, counter/time wrap, stale feedback, ENU encoder fusion,
  outlier rejection, readiness, lane geometry and unchanged hazard outputs.
- An offline wiring test connects lane geometry -> existing A*/AutoNav/pursuit ->
  serial command generation -> measured tick feedback -> real IMU parser/EKF,
  then checks encoder-loss stopping. It uses synthetic boundaries and a fake
  serial cable; it is not a physical vehicle test.
- The actual supplied checkpoint loaded and processed its sample image: centre
  x=442.5, 24,998 mask pixels, 8 left nodes and 9 right nodes. Five post-warm-up
  CPU inference samples took approximately 78–105 ms on this computer.
- Python compilation and integrated CLI checks passed. No hardware motion or
  physical braking test was performed; no new real-vehicle readiness claim is made.

See `VALIDATION.md` for the final test count and reproducible commands.
