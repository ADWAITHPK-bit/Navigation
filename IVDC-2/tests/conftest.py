from pathlib import Path
import sys
from types import ModuleType
import importlib.util

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'perception'), str(ROOT / 'navigation'),
               str(ROOT / 'perception/igvc-not-ivdc')]
if importlib.util.find_spec('pyrealsense2') is None:
    # Offline geometry tests exercise no camera driver or hardware calls.
    sys.modules['pyrealsense2'] = ModuleType('pyrealsense2')
