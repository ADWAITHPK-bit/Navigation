# Motor and encoder integration

The supplied `SerialDrive` is a working host adapter for the protocol below.
It is **not** the native protocol of an unidentified commercial motor controller.
Use the included reference MCU firmware with a compatible PWM+DIR H-bridge, or
implement this bridge around your controller's native CAN/serial API. Do not
send these messages directly to a different controller and expect it to work.

The base must be differential drive. Positive linear speed is forward; positive
angular speed is a right turn. For track width `b`, wheel radius `r`:
`left_rad_s=(v+w*b/2)/r`, `right_rad_s=(v-w*b/2)/r`.
Both targets scale together if either wheel exceeds its configured limit.

## Wire format, version 1

115200 baud by default, ASCII, one LF-terminated line per message:

```text
D,sequence,left_rad_s,right_rad_s,ttl_ms
E,applied_sequence,controller_millis,left_ticks,right_ticks,fault_bits,1
```

- `sequence`: positive increasing command ID; feedback acknowledges the last
  command accepted by the controller. A changed/restarted controller requires
  stopping and restarting the host; no automatic reconnect while moving.
- `ttl_ms`: 50–250 ms. MCU must independently set both wheel targets to zero and
  disable output if this expires. Host never refreshes an old nonzero command.
- Wheel targets are radians/second, not PWM. MCU closes the wheel-speed loop.
- Feedback: continuous at least 20 Hz, including when stopped. Timestamp is
  uint32 milliseconds; tick counters are signed cumulative int32 values, one per
  wheel, including all quadrature and gear-ratio factors. Forward ticks positive.
- Fault bits: 1=command timeout, 2=E-stop/unhealthy enable chain,
  4=configuration/drive fault, 8=bad command. Higher bits are fatal drive faults.
- Host requires changing controller time, plausible tick increments, fresh
  feedback and timely command acknowledgement before allowing movement. Serial
  faults and malformed telemetry latch the adapter fault and attempt zero.
  Missing physical wheel motion is reflected in measured speed; it is not
  replaced with commanded speed.

Example: `D,5,2.000000,1.000000,200` is a right turn. An acknowledgement might be
`E,5,123450,2400,2300,0,1`. The first tick sample establishes a baseline; a second
valid sample is needed for speed. Counter/millisecond wraparound is supported.

## Configuration and reference firmware

Copy `drive_config.example.json` to `drive_config.json` and replace every null
and the port placeholder with measured values. Ticks/revolution means **wheel**
revolution after the decoder and gearbox. The example intentionally cannot
enable motors with guessed geometry.

`firmware/serial_bridge/serial_bridge.ino` is a reference Arduino Mega controller
with encoder interrupts, PI wheel-speed loops, command expiry, fault reporting,
and a normally-closed E-stop status input. It starts with
`HARDWARE_CONFIGURED=false`, zero geometry/limits/gains, and output disabled.
Map pins, determine motor/encoder direction, fill geometry and tune gains before
enabling it. It has not been compiled for or tested on your controller. If your
motor controller already closes speed loops, adapt the transport instead of
adding a second PI loop. Do not double-apply encoder sign corrections in firmware
and the host.

Hardware E-stops must interrupt propulsion independently; the MCU input is status
monitoring. Fresh zero-speed requests now use proportional opposing wheel torque
until the measured speed falls below the stopping threshold; integral state is
cleared. This requires a driver/power supply that supports bidirectional braking
torque and appropriate current/energy limits. Faults, expired commands and the
E-stop input still disable output. Loss of power is not a mechanical brake.
Watchdog stop behaviour, brakes and power removal must be measured on the base.

## Encoder fusion

Tick deltas use controller time and measured wheel geometry to calculate forward
speed, right-positive accumulated yaw, and signed wheel-distance total. The
adapter publishes observations into the same reception-time-ordered queue as GPS
and IMU. The EKF applies forward velocity and a noisy zero lateral-velocity
constraint between IMU predictions, with innovation rejection. IMU remains the
heading source; encoder yaw is recorded as a diagnostic, not fused a second time.

Relative IMU heading requires `--start-bearing-deg` so wheel velocity is rotated
into the same ENU frame as GNSS. Live mode requires fresh accepted wheel updates.
Tune velocity/lateral noise for skid steering and slip. Encoders measure wheel
rotation; they cannot independently prove ground speed or detect all wheel slip.
GPS and IMU remain required by the existing moving localisation readiness gate.
