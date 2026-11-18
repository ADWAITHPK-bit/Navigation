"""IGVC neural boundaries -> calibrated metric lanes; original paint hazards stay.

The old lane tracker is not called. Its unchanged geometry, paint-blob functions
and display utility are reused solely for calibration, potholes and stop lines.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2
import numpy as np

from . import lane_detector_V1 as paint

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class LaneConfig:
    lane_width_min_m: float = 0.8
    lane_width_max_m: float = 4.0
    minimum_boundary_span_m: float = 0.5
    minimum_shared_span_m: float = 0.6
    maximum_fit_error_m: float = 0.15
    device: str = "auto"
    cpu_threads: int = 2

    def __post_init__(self):
        for name, value in vars(self).items():
            if name != "device" and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"Invalid {name}")
        if type(self.cpu_threads) is not int:
            raise ValueError("cpu_threads must be a positive integer")
        if self.lane_width_min_m >= self.lane_width_max_m:
            raise ValueError("Lane width limits are reversed")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu or cuda")


def paint_hazards(img, H_ground, bev, valid_img=None):
    """Same pre-processing and hazard extraction as the original process()."""
    h, w = img.shape[:2]
    if valid_img is None:
        valid_img = np.full((h, w), 255, np.uint8)
    H = bev.A @ H_ground
    size = (bev.cols, bev.rows)
    blur = cv2.GaussianBlur(img, (3, 3), 0)
    bev_img = cv2.warpPerspective(blur, H, size, flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(valid_img, H, size, flags=cv2.INTER_NEAREST)
    valid = cv2.erode(valid, np.ones((3, 3), np.uint8))
    white, yellow = paint.paint_masks(bev_img, valid, bev)
    _, w_stops, holes = paint.classify_blobs(white, valid, bev, paint.DETECT_POTHOLES)
    _, y_stops, _ = paint.classify_blobs(yellow, valid, bev, False)
    stops = [s for s in w_stops + y_stops if s[1] < 1.5 and s[2] > -1.5]
    debug = dict(H=H, bev_img=bev_img, valid=valid, valid_img=valid_img,
                 white=white, yellow=yellow, stops=stops)
    return holes, stops, debug


class LaneDetector:
    def __init__(self, bev, *, model_path=None, config_path=None, vision=None):
        self.bev = bev
        path = Path(config_path) if config_path else HERE / "lane_config.json"
        self.cfg = LaneConfig(**json.loads(path.read_text(encoding="utf-8-sig")))
        if vision is None:
            from .upstream.vision_pipeline import IGVCVisionPipeline
            import torch
            torch.set_num_threads(self.cfg.cpu_threads)

            checkpoint = Path(model_path) if model_path else HERE / "upstream/checkpoints/v2_best.pth"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Lane checkpoint missing: {checkpoint}")
            vision = IGVCVisionPipeline(str(checkpoint),
                                        None if self.cfg.device == "auto" else self.cfg.device)
            # Pay first-inference setup cost while the vehicle is stopped.
            vision.process_frame(np.zeros((480, 640, 3), np.uint8))
            vision.tracker.prev_l = vision.tracker.prev_r = None
            vision.tracker.hold_l = vision.tracker.hold_r = 0
        self.vision = vision
        # Do not let held image coordinates masquerade as freshly observed lanes
        # while the vehicle moves. The upstream jump rejection is retained.
        if hasattr(vision, "tracker"):
            vision.tracker.max_hold = 0
        self.debug = {}

    def _metric_boundary(self, boundary, H_ground, image_shape):
        if boundary is None:
            return None
        nodes = np.asarray(boundary["nodes"], dtype=np.float32)
        if nodes.ndim != 2 or nodes.shape[1] != 2 or len(nodes) < 3 or not np.isfinite(nodes).all():
            return None
        h, w = image_shape[:2]
        pixels = nodes[:, ::-1].copy()  # upstream (row, column) -> (u, v)
        inside = ((pixels[:, 0] >= 0) & (pixels[:, 0] < w) &
                  (pixels[:, 1] >= 0) & (pixels[:, 1] < h))
        pixels = pixels[inside]
        if len(pixels) < 3:
            return None
        homogeneous = np.column_stack((pixels, np.ones(len(pixels)))) @ H_ground.T
        valid = np.abs(homogeneous[:, 2]) > 1e-6
        ground = homogeneous[valid, :2] / homogeneous[valid, 2:3]
        valid = (np.isfinite(ground).all(axis=1) &
                 (ground[:, 0] >= self.bev.x_min) & (ground[:, 0] <= self.bev.x_max) &
                 (np.abs(ground[:, 1]) <= self.bev.y_max))
        ground = ground[valid]
        if len(ground) < 3 or len(np.unique(ground[:, 0])) < 3:
            return None
        lo, hi = float(ground[:, 0].min()), float(ground[:, 0].max())
        if hi - lo < self.cfg.minimum_boundary_span_m:
            return None
        coefficients = np.polyfit(ground[:, 0], ground[:, 1], min(3, len(ground) - 1))
        coefficients = np.pad(coefficients, (4 - len(coefficients), 0))
        error = np.max(np.abs(np.polyval(coefficients, ground[:, 0]) - ground[:, 1]))
        if not np.isfinite(coefficients).all() or error > self.cfg.maximum_fit_error_m:
            return None
        return coefficients, lo, hi, ground

    def process(self, img, H_ground, valid_img=None):
        holes, stops, self.debug = paint_hazards(img, H_ground, self.bev, valid_img)
        _, mask, left, right = self.vision.process_frame(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        self.debug["lines"] = cv2.warpPerspective(
            mask, self.debug["H"], (self.bev.cols, self.bev.rows), flags=cv2.INTER_NEAREST)
        st = paint.LaneState(potholes=holes,
                             stop_line_m=min(s[0] for s in stops) if stops else None)
        lfit = self._metric_boundary(left, H_ground, img.shape)
        rfit = self._metric_boundary(right, H_ground, img.shape)
        st.observed_forward_min = self.bev.x_min
        st.observed_forward_max = self.bev.x_min
        if lfit is None or rfit is None:
            st.status = "NEURAL: NEED TWO BOUNDARIES"
            return st
        lo, hi = max(lfit[1], rfit[1]), min(lfit[2], rfit[2])
        if hi - lo < self.cfg.minimum_shared_span_m:
            st.status = "NEURAL: INSUFFICIENT COVERAGE"
            return st
        anchors = np.linspace(lo, hi, 30)
        widths = np.polyval(lfit[0], anchors) - np.polyval(rfit[0], anchors)
        if np.any(widths < self.cfg.lane_width_min_m) or np.any(widths > self.cfg.lane_width_max_m):
            st.status = "NEURAL: INVALID LANE WIDTH"
            return st
        st.left, st.right = lfit[0], rfit[0]
        st.centre = (st.left + st.right) / 2
        st.status = "TRACKING (2 lines)"
        st.width_m = float(np.median(widths))
        st.observed_forward_min, st.observed_forward_max = lo, hi
        distance = float(np.clip(paint.LOOKAHEAD_M, lo, hi))
        st.offset_m = float(np.polyval(st.centre, distance))
        first = float(np.polyval(np.polyder(st.centre), distance))
        second = float(np.polyval(np.polyder(st.centre, 2), distance))
        st.heading_deg = math.degrees(math.atan(first))
        st.curvature = second / (1 + first * first) ** 1.5
        st.line_points = np.vstack((lfit[3], rfit[3]))
        return st
