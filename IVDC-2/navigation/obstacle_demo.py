"""Launch the standalone depth obstacle navigator in dry-run mode."""

import json
from pathlib import Path
import runpy
import sys


def main():
    navigation = Path(__file__).resolve().parent
    perception = navigation.parent / "perception"
    sys.path[:0] = [str(navigation), str(perception / "igvc-not-ivdc")]

    calibration = perception / "hazard_calib.json"
    defaults = []
    if calibration.is_file():
        saved = json.loads(calibration.read_text(encoding="utf-8"))
        defaults = [
            "--cam-height-m", str(saved["cam_height_m"]),
            "--cam-tilt-deg", str(saved["cam_tilt_deg"]),
        ]

    sys.argv[1:] = [*defaults, *sys.argv[1:], "--dry-run"]
    runpy.run_path(str(navigation / "navigator.py"), run_name="__main__")


if __name__ == "__main__":
    main()
