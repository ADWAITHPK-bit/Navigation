from pathlib import Path
import shutil
import subprocess

import pytest


def test_arduino_protocol_on_native_compiler(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Native g++ compiler is unavailable")
    tests = Path(__file__).resolve().parent / "firmware"
    firmware = tests.parents[3] / "firmware/drive_bridge"
    exe = tmp_path / "bridge_test.exe"
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                    f"-I{tests}", f"-I{firmware}", str(tests / "firmware_test.cpp"),
                    "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
