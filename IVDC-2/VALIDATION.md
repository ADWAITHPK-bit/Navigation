# IVDC-2 validation

This is the initial integration validation record. The later turning/GPS upgrade
passed **59 tests**; see `../simulation/results/turning/REPORT.md` and its
`pytest-results.xml` for the new scenario and remaining coverage failure.

Date: 18 November 2026. Platform: Windows x64, Python 3.11.9, CPU inference.
Exact package versions: `requirements-desktop-tested.txt`.

## Checks

Run from `IVDC-2`:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q hardware localisation navigation perception tools
.\.venv\Scripts\python.exe .\navigation\run.py --help
.\.venv\Scripts\python.exe .\tools\check_lane_model.py .\perception\lane_detection\upstream\sample_track.png
```

The test suite covers:

- Forward/right-turn command signs and curvature-preserving wheel saturation.
- Rejection of incomplete configuration and non-finite/overflowing commands.
- Encoder speed/distance, signed tick and controller-millisecond wraparound.
- Rejection of repeated/stale timestamps, resets and implausible encoder jumps.
- Startup/shutdown zero, stale feedback/acknowledgements, bad messages, controller
  faults and serial cleanup after a failed write.
- ENU rotation of wheel velocity, uncertainty reduction, travel prediction,
  zero measured wheel motion, innovation rejection and stale-wheel readiness.
- Calibrated lane geometry without executing the old lane tracker, missing and
  crossed-boundary rejection, preserved pothole/stop-line output, detour planning
  and blocked-lane stopping.
- Source hashes for six preserved components, recorded from the original copy.
- Offline end-to-end wiring: synthetic boundary nodes -> metric lanes -> existing
  A*/AutoNav/pursuit -> serial command -> encoder feedback -> real IMU parser/EKF
  -> stale-encoder stop. The serial cable is a test double.

Python compilation, the integrated CLI and imports of the actual installed
RealSense SDK, PyTorch and the integrated perception module passed.

## Real checkpoint check

The vendored checkpoint loads successfully without a backbone download. On the
repository's sample image it produced:

| Measurement | Result |
|---|---|
| Image-space steering centre | 442.5 pixels |
| Nonzero segmentation pixels | 24,998 |
| Left / right boundary nodes | 8 / 9 |
| Five post-warm-up CPU inference times | 105.3, 77.5, 83.2, 80.1, 90.1 ms |

Outputs are in `tests/artifacts/lane/summary.json`, `mask.png` and `overlay.png`.
The overlay was visually inspected: the two main painted boundaries are detected,
with some additional background/cone pixels in the raw mask. Metric conversion
rejects invalid geometry; this sample is not a camera calibration test.

## Limits of this validation

No physical serial controller, encoders, GPS/IMU or camera capture was exercised.
Reference MCU firmware was not compiled/flashed or tested against your electronics.
The complete loop's latency, hardware watchdog/braking, wheel-speed PI control,
encoder scale/slip, mounting calibration and outdoor course performance require
vehicle tests. The older MuJoCo results were not rerun or relabelled as IVDC-2
results. No physical vehicle readiness claim is made.

Final result: **44 passed in 0.66 seconds**. JUnit results are saved at
`tests/artifacts/pytest-results.xml`.
