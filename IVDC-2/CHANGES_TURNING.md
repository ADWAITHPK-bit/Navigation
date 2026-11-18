# Shared changes for the turning / GPS handoff test

The original `IVDC` project is untouched. These changes are in `IVDC-2` itself;
MuJoCo imports the same perception/navigation classes. Pre-change copies of the
four Python files are saved in `../simulation/baselines/pre_turn_upgrade/`.

1. `perception/perception_main.py`: approach the detected lane centre rather than
   fixing the first visible point at x=0.
2. `navigation/vehicle.py`: accept a minimum observed-path lookahead, avoiding
   zero steering caused by targeting an artificial straight approach segment.
3. `navigation/autonav.py`: aim into the observed path; allow an opt-in guarded
   pivot toward an out-of-sector GPS target; confirm lane reacquisition over
   three consecutive usable frames.
4. `navigation/run.py`: expose `--allow-gps-pivot`. It is disabled by default and
   requires a measured radius enclosing the full swept robot footprint.
   `--gps-handoff-distance-m` bounds takeover near a surveyed entry when paint
   becomes unusable; `--reacquire-extension-m` optionally bounds the final GPS
   continuation while looking for a usable lane (default zero on the vehicle).
5. `hardware/firmware/serial_bridge/serial_bridge.ino`: a fresh zero-speed request
   now regulates wheel speed to zero with proportional opposing torque, instead
   of deliberately coasting. Timeout/fault/E-stop still disables output. Driver
   braking support and current/energy handling must be verified before deployment.

The reference firmware remains unconfigured and was not flashed to hardware.
The simulation models its braking semantics with finite motor torque; it does
not execute an Arduino binary. This is a tested software/model combination, not
proof of actual braking performance.

The trained lane model, depth hazard code, painted-pothole extraction, A* and EKF
were preserved. Original baseline test/hash records remain historical evidence;
they must not be interpreted as saying navigation has never changed.

See [the turning test guide](../simulation/TURNING_README.md) for routes, noise,
run commands and the saved sensor-log formats.
