"""Monocular ground projection, lane segmentation and experimental visual odometry."""

from pathlib import Path
import json
import math

import cv2
import numpy as np

from .core import Grid, Pose, wrap


class CameraGeometry:
    def __init__(self, file):
        data = json.loads(Path(file).read_text(encoding="utf-8-sig"))
        self.size = tuple(data["image_size"])
        self.k = np.asarray(data["intrinsics"], dtype=float).reshape(3, 3)
        self.d = np.asarray(data["distortion"], dtype=float)
        self.h = np.asarray(data["image_to_ground"], dtype=float).reshape(3, 3)
        self.res = float(data["resolution_m"])
        self.origin = tuple(data["grid_origin_m"])
        self.shape = tuple(data["grid_shape"])
        self.tilt = float(data["max_tilt_rad"])
        self.hood = tuple(data["hood_roi"])
        self.colors = np.asarray(data["floor_lab_ranges"], dtype=float).reshape(-1, 2, 3)
        if (len(self.size) != 2 or any(type(v) is not int or v < 32 for v in self.size)
                or len(self.shape) != 2
                or any(type(v) is not int or not 20 <= v <= 240 for v in self.shape)
                or not 0.015 <= self.res <= 0.15 or len(self.origin) != 2
                or not 0 < self.tilt <= 0.40 or len(self.hood) != 4
                or not all(0 <= p <= 1 for p in self.hood)
                or self.hood[0] > self.hood[2] or self.hood[1] > self.hood[3]
                or len(self.colors) == 0
                or not np.all((0 <= self.colors) & (self.colors <= 255))
                or np.any(self.colors[:, 0] >= self.colors[:, 1])
                or not all(np.isfinite(a).all() for a in (self.origin, self.k, self.d, self.h))
                or self.k[0, 0] <= 0 or self.k[1, 1] <= 0
                or abs(np.linalg.det(self.h)) < 1e-12):
            raise ValueError("Invalid camera or ground calibration")
        self.validated = data["validated_for_motion"] is True
        w, h = self.size
        self.maps = cv2.initUndistortRectifyMap(self.k, self.d, None, self.k, (w, h), cv2.CV_16SC2)
        raster = np.array([[1/self.res, 0, -self.origin[0]/self.res - 0.5],
                           [0, 1/self.res, -self.origin[1]/self.res - 0.5], [0, 0, 1]])
        self.warp_matrix = raster @ self.h
        image_mask = np.full((h, w), 255, np.uint8)
        x1, y1, x2, y2 = (round(v*d) for v, d in zip(self.hood, (w, h, w, h)))
        image_mask[y1:y2, x1:x2] = 0
        self.valid = self.warp(cv2.remap(image_mask, *self.maps, cv2.INTER_NEAREST),
                               cv2.INTER_NEAREST) == 255
        self.xy = Grid(np.empty(self.shape), self.res, self.origin).centers()
        self.valid &= self.xy[..., 0] > 0
        self.valid = cv2.erode(self.valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)

    def warp(self, image, interpolation=cv2.INTER_LINEAR):
        return cv2.warpPerspective(image, self.warp_matrix, self.shape[::-1], flags=interpolation)

    def rectify(self, bgr):
        if bgr.shape[:2] != self.size[::-1]:
            raise ValueError("Camera frame size differs from calibration")
        return cv2.remap(bgr, *self.maps, cv2.INTER_LINEAR)

    def camera_info_matches(self, msg):
        d = np.asarray(msg.d)
        return ((msg.width, msg.height) == self.size
                and np.allclose(np.asarray(msg.k).reshape(3, 3), self.k, atol=0.5, rtol=0)
                and d.shape == self.d.shape and np.allclose(d, self.d, atol=0.001, rtol=0))

    def project(self, nodes):
        xy = np.asarray(nodes, dtype=float)[:, ::-1]
        points = np.column_stack((xy, np.ones(len(xy)))) @ self.h.T
        good = np.abs(points[:, 2]) > 1e-9
        xy = points[good, :2] / points[good, 2:3]
        samples = Grid(self.valid.astype(np.int8), self.res, self.origin).sample(xy)
        return xy[samples == 1]

    def occupancy(self, bird):
        lab = cv2.cvtColor(bird, cv2.COLOR_BGR2LAB)
        floor = np.zeros(self.shape, dtype=bool)
        for lo, hi in self.colors:
            floor |= np.all((lab >= lo) & (lab <= hi), axis=-1)
        hsv = cv2.cvtColor(bird, cv2.COLOR_BGR2HSV)
        white = ((hsv[..., 1] < 65) & (hsv[..., 2] > 175) & self.valid).astype(np.uint8)
        # Thick ground-painted components, including regulation white circles.
        radius = max(1, round(0.11 / self.res))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
        paint = cv2.morphologyEx(white, cv2.MORPH_OPEN, kernel).astype(bool)
        occupied = self.valid & (~floor | paint)
        cells = np.full(self.shape, -1, dtype=np.int8)
        cells[self.valid & ~occupied] = 0
        cells[occupied] = 100
        # A projected obstacle occludes farther floor on the same bearing.
        x, y = self.xy[..., 0], self.xy[..., 1]
        angles = np.floor((np.arctan2(y, x) + np.pi) * 90).astype(int)
        distance = np.hypot(x, y)
        nearest = np.full(568, np.inf)
        np.minimum.at(nearest, angles[occupied], distance[occupied])
        cells[(cells == 0) & (distance > nearest[angles] + self.res)] = -1
        return Grid(cells, self.res, self.origin), self.valid & floor & ~paint

    def lane_grid(self, grid, left, right):
        limits = []
        for poly in (left, right):
            if not poly or len(poly["nodes"]) < 3:
                return None
            points = self.project(poly["nodes"])
            if len(points) < 3 or len(np.unique(points[:, 0])) < 3:
                return None
            low, high = points[:, 0].min(), points[:, 0].max()
            if high - low < 0.55:
                return None
            degree = 2 if len(points) >= 5 else 1
            fit = np.polynomial.Polynomial.fit(points[:, 0], points[:, 1], degree)
            if np.max(np.abs(fit(points[:, 0]) - points[:, 1])) > 0.19:
                return None
            limits.append((fit, low, high))
        lfit, lnear, lfar = limits[0]
        rfit, rnear, rfar = limits[1]
        near, far = max(lnear, rnear), min(lfar, rfar)
        if far-near < 0.70:
            return None
        probe = np.linspace(near, far, 24)
        width = lfit(probe) - rfit(probe)
        if np.any((width < 2.6) | (width > 6.5)):
            return None
        x, y = self.xy[..., 0], self.xy[..., 1]
        observed = (x >= near) & (x <= far)
        inside = (y > rfit(x)) & (y < lfit(x))
        corridor = observed & inside
        cells = np.where(corridor, grid.cells, -1).astype(np.int8)
        cells[(observed & ~inside) | (grid.cells == 100)] = 100
        target = (float(far), float((lfit(far) + rfit(far))/2))
        return Grid(cells, self.res, self.origin), target


class LaneInference:
    def __init__(self, checkpoint, threads):
        from .model.stable_tracker import StableBoundaryTracker
        self.net = cv2.dnn.readNetFromONNX(str(checkpoint))
        self.tracker = StableBoundaryTracker(max_hold=0)
        cv2.setNumThreads(threads)
        self.net.setInput(np.zeros((1, 3, 256, 512), dtype=np.float32))
        if self.net.forward().shape != (1, 1, 256, 512):
            raise ValueError("Lane model has unexpected output dimensions")

    def process(self, bgr, hood):
        h, w = bgr.shape[:2]
        top = int(h*0.45)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb[top:], (512, 256)).astype(np.float32) / 255
        normalized = (resized - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        self.net.setInput(np.ascontiguousarray(normalized.transpose(2, 0, 1)[None]))
        probability = self.net.forward().reshape(256, 512)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        # Preserve the upstream white-lane heuristic and remove cone-colour votes.
        white = (hsv[..., 1] < 55) & (hsv[..., 2] > 185)
        mask = white.astype(np.uint8)*255
        mask[top:] |= (cv2.resize(probability, (w, h-top)) > 0.10).astype(np.uint8)*255
        x1, y1, x2, y2 = (round(v*d) for v, d in zip(hood, (w, h, w, h)))
        mask[y1:y2, x1:x2] = 0
        _, _, left, right, _, _, _, _ = self.tracker.process_frame(mask)
        return left, right


class VisualOdom:
    """Metric SE(2) from tracked, rectified ground. Break continuity on tracking loss."""

    def __init__(self, geometry):
        self.geometry = geometry
        self.pose = Pose()
        self.previous = None
        self.started = False
        self.lost = False

    def reject(self):
        self.lost = self.started
        self.previous = None

    def update(self, gray, floor, stamp):
        if self.lost:
            return None
        previous, self.previous = self.previous, (gray, floor, stamp)
        if previous is None:
            return None
        old, old_floor, old_stamp = previous
        dt = stamp - old_stamp
        delta = self.motion(old, gray, old_floor, floor, dt)
        if delta is None:
            self.lost = self.started
            return None
        self.started = True
        self.pose = self.pose.compose(delta)
        return self.pose, (delta.x/dt, delta.y/dt, delta.yaw/dt)

    def motion(self, old, gray, old_floor, floor, dt):
        if not 0.015 <= dt <= 0.55:
            return None
        mask = cv2.erode(old_floor.astype(np.uint8), np.ones((3, 3), np.uint8))
        source = cv2.goodFeaturesToTrack(old, 140, 0.014, 3, mask=mask)
        if source is None or len(source) < 16:
            return None
        target, forward, _ = cv2.calcOpticalFlowPyrLK(old, gray, source, None)
        if target is None:
            return None
        reverse, backward, _ = cv2.calcOpticalFlowPyrLK(gray, old, target, None)
        if reverse is None:
            return None
        source, target, reverse = (a.reshape(-1, 2) for a in (source, target, reverse))
        good = (forward.ravel() == 1) & (backward.ravel() == 1)
        good &= np.isfinite(target).all(axis=1) & (np.linalg.norm(source-reverse, axis=1) < 0.8)
        source, target = source[good], target[good]
        x = np.rint(target[:, 0]).astype(int)
        y = np.rint(target[:, 1]).astype(int)
        h, w = gray.shape
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        good = inside & floor[np.clip(y, 0, h-1), np.clip(x, 0, w-1)]
        source, target = source[good], target[good]
        if len(source) < 16:
            return None
        fit, inliers = cv2.estimateAffinePartial2D(target, source, method=cv2.RANSAC,
                                                  ransacReprojThreshold=1.25)
        if fit is None or inliers.sum() < max(14, 0.65*len(source)):
            return None
        support = source[inliers.ravel() == 1]
        if np.min(np.ptp(support, axis=0)) * self.geometry.res < 0.30:
            return None
        scale = np.hypot(fit[0, 0], fit[1, 0])
        if abs(scale-1.0) > 0.035:
            return None
        yaw = math.atan2(fit[1, 0], fit[0, 0])
        anchor = np.asarray(self.geometry.origin) + self.geometry.res/2
        rotated = Pose(yaw=yaw).apply(anchor)
        xy = anchor + fit[:, 2]*self.geometry.res - rotated
        if np.linalg.norm(xy) > 1.35*dt + 0.025 or abs(wrap(yaw)) > 1.6*dt + 0.04:
            return None
        return Pose(*xy, yaw)
