"""Fit image-to-ground coordinates and LAB floor samples from measured targets."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    spec = json.loads(args.measurements.read_text(encoding="utf-8-sig"))
    config = spec["camera"]
    size = tuple(config["image_size"])
    k = np.asarray(config["intrinsics"], dtype=float).reshape(3, 3)
    d = np.asarray(config["distortion"], dtype=float)
    pixels = np.asarray(spec["pixels_uv"], dtype=float).reshape(-1, 1, 2)
    targets = np.asarray(spec["ground_xy_m"], dtype=float).reshape(-1, 2)
    if len(pixels) != len(targets) or len(pixels) < 8:
        raise ValueError("Measure at least six fit points and two independent check points")
    rectified = cv2.undistortPoints(pixels, k, d, P=k)
    transform, _ = cv2.findHomography(rectified[:-2], targets[:-2], cv2.RANSAC, 0.035)
    if transform is None or abs(np.linalg.det(transform)) < 1e-12:
        raise ValueError("Ground targets must span a two-dimensional area")
    predicted = cv2.perspectiveTransform(rectified, transform)[:, 0]
    errors = np.linalg.norm(predicted-targets, axis=1)
    if not np.isfinite(errors).all() or errors.max() > 0.10:
        raise ValueError(f"Ground projection error exceeds 0.10 m: {errors}")
    ranges = []
    for sample in spec["floor_samples"]:
        image = cv2.imread(str(args.measurements.parent / sample["image"]))
        if image is None or image.shape[:2][::-1] != size:
            raise ValueError(f"Floor image has wrong dimensions: {sample['image']}")
        x0, y0, x1, y1 = sample["roi_xyxy"]
        if not 0 <= x0 < x1 <= size[0] or not 0 <= y0 < y1 <= size[1]:
            raise ValueError("Floor sample ROI is outside its image")
        lab = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).reshape(-1, 3)
        lo, hi = np.percentile(lab, [2, 98], axis=0)
        ranges.append(np.clip([np.floor(lo)-3, np.ceil(hi)+3], 0, 255).astype(int).tolist())
    if not ranges:
        raise ValueError("Provide a floor sample from unobstructed course asphalt")
    config.update(image_to_ground=transform.tolist(), floor_lab_ranges=ranges, validated_for_motion=False)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(config, file, indent=2)
    print(f"Maximum measured projection error: {errors.max():.3f} m. Motion remains disabled.")


if __name__ == "__main__":
    main()
