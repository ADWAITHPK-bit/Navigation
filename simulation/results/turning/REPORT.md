# Turning / GPS / lane-reacquisition results

**Outcome: NOT COMPLETE.**

[Watch the full video](https://github.com/ADWAITHPK-bit/Navigation/releases/download/igvc-fullpipeline-2026-11-18/turning_simulation.mp4) · [Download sensor logs](sensor_logs.zip) · [Trajectory and control plots](turning_evidence.png)

| Measurement | Result |
|---|---:|
| Simulated duration | 133.6 s |
| Distance travelled | 55.31 m |
| Actual heading change | 181.3° |
| GPS targets reached | 29/29 |
| Unequal left/right requests | 854 |
| Nonzero steering frames | 570 |
| GPS driving frames with no usable lane | 947 |
| Driving frames in physically unmarked section | 392 |
| Lane following after GPS | 0.72 m |
| Obstacle contact pairs | 0 |
| Estimated position error, 95th percentile | 0.500 m |
| Estimated heading error, 95th percentile | 0.436° |

Stop reason: stopped/no progress for six seconds.

## What proves steering and handoff

The evidence uses physical heading and wheel-joint motion, not only a commanded turn. GPS/IMU/encoder messages pass through the same parsers and EKF as the vehicle. Geographic route targets enter the real AutoNav mission. Ground-truth pose is withheld from control and used only for sensor generation, logging and evaluation.

Mission modes observed: LANE, WAYPOINT, REACQUIRE_LANE. The complete acceptance condition requires all GPS targets, confirmed lane reacquisition, at least three more metres of lane following, physical turns, motion through the unmarked crossing and no obstacle contact.

## Shared code, world and braking changes

The earlier straight-run steering fault was fixed in IVDC-2 itself: detected-centre approach, observed-path pursuit lookahead, guarded opt-in GPS pivots, bounded early GPS takeover near the surveyed entry, and optional bounded GPS continuation while reacquiring lanes. Hardware CLI flags expose the same behaviour. The lane network, depth/pothole detectors, A* and EKF were retained.

Fresh zero-speed requests now use opposing speed-control torque in the reference firmware and its finite-torque simulator counterpart. Fault/watchdog/E-stop disable still removes drive. This braking behaviour requires compatible physical electronics, configured gains and current/energy limits; the Arduino firmware was not flashed or hardware-validated.

A simulator-only overlapping collision-floor error was corrected: the resurfacing patch and background apron are visual surfaces, while the actual course ground is the collision floor. Surveyed approach targets were moved clear of boundary cones. These world/configuration corrections are recorded in world.xml and route.json.

Failed attempts are retained: attempt01 encountered the duplicate-floor encoder fault; attempt02 completed both turns/crossing but contacted a cone before reacquisition with the coast model; attempt03 stopped when paint was lost before the GPS entry. These are not counted as passes.

## Logs and reproducibility

Full run folder: `results/turning/attempt04/turning_handoff`.

`sensor_logs.zip` contains the ordered raw sensor stream, separate GPS/IMU/wheel files, true versus noisy sensors, motor requests, encoder responses, fused covariance/pose and ground-truth traces, waypoint transitions, geographic route, noise settings, simulated camera calibration, world XML and source hashes.

The source hashes were verified after this run. Navigation Python code was imported directly from IVDC-2; there is no map-aware simulator follower. The Arduino firmware is represented by the documented controller model, not executed as a binary.

The old `boundary_margin` column is a reference-texture metric and includes middle paint hidden by the resurfacing geom. `evaluated_trace.csv:visible_paint_margin_m` corrects that evaluation mask and uses the configured 0.42 m disc. It is not a swept-chassis boundary certification.

This is one seeded, synthetic scenario with assumed geometry, friction, noise and 100 ms processing plus 25 ms transport delays. It is not a real GPS receiver/RF test or a qualification of actual vehicle braking, outdoor perception or real-time performance. See TURNING_README.md for model parameters and rerun commands.

