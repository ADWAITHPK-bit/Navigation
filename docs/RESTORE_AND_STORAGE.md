# Restoring the project and managing local storage

The branch stores the complete IVDC-2 source, trained lane checkpoint, calibration
templates, tests, simulation source/assets, selected figures, final assessment
and final sensor-log archive. The 1.65 GB Windows virtual environment, caches and
intermediate failed-run videos are excluded. Dependencies are reproducible from
the requirement files. Raw failed-run videos remain local unless separately
backed up.

## Clone this branch

```powershell
git clone --branch IGVC-Fullpipeline --single-branch https://github.com/ADWAITHPK-bit/Navigation.git
Set-Location Navigation
python -m venv IVDC-2/.venv
.\IVDC-2\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
.\IVDC-2\.venv\Scripts\python.exe -m pip install -r IVDC-2/requirements.txt -r IVDC-2/requirements-test.txt -r simulation/requirements.txt
.\IVDC-2\.venv\Scripts\python.exe -m pytest IVDC-2/tests simulation/tests -q
```

Use the appropriate platform-specific PyTorch and RealSense builds on a Jetson.
The Windows environment should be recreated rather than copied to Linux/Jetson.

## Results and video

The final log archive is at `simulation/results/turning/sensor_logs.zip`.
It contains the raw GPS/IMU/encoder data, control and ground-truth traces, route,
noise/configuration settings, source hashes and exact MuJoCo world.

The full 139 MB video is distributed as a
[release asset](https://github.com/ADWAITHPK-bit/Navigation/releases/tag/igvc-fullpipeline-2026-11-18)
so regular clones do not download it. Download `turning_simulation.mp4` if needed.

## Local cleanup

Pushing to GitHub does not remove local files or free disk space by itself.
No local source, environment, videos or logs were deleted during publication.
After verifying your remote backup, the virtual environment can be rebuilt from
the commands above. Keep any raw intermediate runs you still need before
removing them: only the final evidence is published on this branch/release.
