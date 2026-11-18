"""
lane_detection.py - IGVC lane detection in ONE file (no ROS).

What it does, every frame
-------------------------
 1. GEOMETRY   Work out how the image maps onto the ground (a homography),
               from ONE of:
                 a) calib.json, made once by clicking 4 ground points   (any video)
                 b) the RealSense D455 depth, re-fitted every frame       (robot)
                 c) camera height / pitch / field of view in the settings (fallback)
 2. BEV        Warp the image to a bird's-eye view: 1 pixel = BEV_RES metres.
 3. PAINT      Find white paint (bright, colourless, brighter than its
               surroundings) and yellow paint (hue band).
 4. SHAPES     Each paint blob is measured in metres:
                 thin & long  -> lane line
                 thin, long & across the road -> stop line
                 round, ~0.6 m -> pothole
                 anything else (glare, white cars, walls) -> ignored
 5. LANE FIT   Sliding windows follow each line (dashed or curved) and fit
               a curve  y = a x^2 + b x + c  in metres
               (x forward, y left, origin at the robot).
               Left / right is decided by which side of the robot the line is
               on, so sharp turns work. One visible line is enough: the centre
               is estimated from the known lane width.
 6. TRACKING   Fits are smoothed over frames, sudden jumps are rejected and
               a lost lane is searched for again after a few frames.
 7. OUTPUT     LaneState: lane-centre offset and heading at a look-ahead
               distance, curvature, lane width, stop-line distance,
               potholes, and all line points in metres (for the planner).

Usage
-----
  python lane_detection.py --video road.mp4 --calibrate   # once per camera mount
  python lane_detection.py --video road.mp4               # uses calib.json
  python lane_detection.py --realsense                    # live D455 (uses depth)
  python lane_detection.py --realsense --record run1.bag  # live + record
  python lane_detection.py --bag run1.bag                 # replay a recording
  python lane_detection.py --webcam 0
  add  --save out.mp4  to write the GUI to a video file

Keys: q quit | p / space pause | m show masks | c print camera height/pitch (depth)
"""
import argparse
import json
import math
import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

# ============================== SETTINGS ===================================
# ---- bird's-eye view. Robot frame: X forward, Y left, metres.
BEV_X_MIN = 0.5            # nearest ground to use
BEV_X_MAX = 7.0            # farthest ground to use
BEV_Y_MAX = 4.0            # view spans -BEV_Y_MAX .. +BEV_Y_MAX
BEV_RES = 0.02             # metres per BEV pixel

# ---- camera geometry (used only without calib.json and without depth)
CAM_HEIGHT_M = 1.0         # lens above the ground
CAM_PITCH_DEG = 25.0       # tilt DOWN from horizontal
CAM_HFOV_DEG = 90.0        # horizontal field of view (D455 colour ~ 90)
CAM_FORWARD_OFFSET_M = 0.0 # camera ahead of the robot's reference point

# ---- paint colour
WHITE_V_FLOOR = 70         # never accept darker than this
WHITE_V_OVER_MEDIAN = 1.5  # must be 1.5x brighter than typical ground
WHITE_S_MAX = 70           # white is unsaturated
WHITE_REL_MIN = 35         # must beat its local surroundings by this much
WHITE_BG_WINDOW_M = 1.5    # size of "local surroundings"
YELLOW_LOWER = (18, 80, 90)
YELLOW_UPPER = (40, 255, 255)

# ---- blob shapes (metres)
MIN_BLOB_AREA_M2 = 0.006
LINE_MAX_THICK_M = 0.30    # IGVC tape is ~0.10 m; leave room for blur
LINE_MIN_LEN_M = 0.25
DETECT_STOP_LINES = True   # Self Drive needs these; harmless for AutoNav
STOP_MIN_LEN_M = 0.8
STOP_MAX_ANGLE_DEG = 25    # how far from "straight across" a stop line may be
STOP_MAX_BEND_M = 0.06     # stop lines are straight
DETECT_POTHOLES = True
POTHOLE_DIAM_M = (0.40, 0.85)   # rules: 2 ft = 0.61 m
POTHOLE_MIN_CIRC = 0.55

# ---- lane model
LANE_WIDTH_M = 1.2      # 10 ft: used when only one line is visible
LANE_WIDTH_RANGE_M = (1.0, 1.6)
LOOKAHEAD_M = 2.0          # where offset / heading are reported
WINDOW_STEP_M = 0.4        # sliding-window length along the line
WINDOW_HALF_M = 0.35       # sliding-window half width
MIN_WINDOW_PIXELS = 12
MIN_LINE_SPAN_M = 0.5      # a line must cover at least this much distance
PEAK_MIN_SEP_M = 0.8       # two line starts closer than this are one line

# ---- tracking
SMOOTHING = 0.35           # 0 = frozen, 1 = no smoothing
MAX_JUMP_M = 0.6           # bigger sudden change is treated as a glitch
MAX_LOST_FRAMES = 15

# ---- depth (RealSense only)
NONGROUND_HEIGHT_M = 0.08  # anything higher above the ground is not paint
CALIB_FILE = "calib.json"
# ==========================================================================


# =============================== GEOMETRY ==================================
class Bev:
    """BEV image: row 0 = farthest (x_max), column 0 = leftmost (+y_max)."""

    def __init__(self, x_min=BEV_X_MIN, x_max=BEV_X_MAX, y_max=BEV_Y_MAX, res=BEV_RES):
        self.x_min, self.x_max, self.y_max, self.res = x_min, x_max, y_max, res
        self.rows = int(round((x_max - x_min) / res)) + 1
        self.cols = int(round(2 * y_max / res)) + 1
        # ground (x, y, 1) -> BEV pixel (col, row, 1)
        self.A = np.array([[0, -1 / res, y_max / res],
                           [-1 / res, 0, x_max / res],
                           [0, 0, 1]], dtype=np.float64)

    def to_px(self, x, y):
        return (self.y_max - np.asarray(y)) / self.res, (self.x_max - np.asarray(x)) / self.res

    def to_m(self, col, row):
        return self.x_max - np.asarray(row) * self.res, self.y_max - np.asarray(col) * self.res

    def cells(self, metres):
        k = max(1, int(round(metres / self.res)))
        return k + 1 if k % 2 == 0 else k


def intrinsics_from_fov(w, h, hfov_deg=None):
    hfov_deg = CAM_HFOV_DEG if hfov_deg is None else hfov_deg
    fx = (w / 2) / math.tan(math.radians(hfov_deg) / 2)
    return fx, fx, w / 2, h / 2


class Ground:
    """Ground plane in camera coordinates (x right, y down, z forward):
    n . p + d = 0, unit n pointing up; d = camera height."""

    def __init__(self, n, d):
        n = np.asarray(n, float) / np.linalg.norm(n)
        if d < 0:
            n, d = -n, -d
        self.n, self.d = n, float(d)
        z = np.array([0.0, 0.0, 1.0])
        fwd = z - z.dot(n) * n
        fwd /= np.linalg.norm(fwd)
        self.R = np.stack([fwd, np.cross(n, fwd), n])   # rows: fwd, left, up

    @staticmethod
    def from_mount(height, pitch_deg):
        t = math.radians(pitch_deg)
        return Ground([0, -math.cos(t), -math.sin(t)], height)

    @property
    def pitch_deg(self):
        return math.degrees(math.asin(float(np.clip(-self.n[2], -1, 1))))

    def ground_to_cam(self, G):
        G = np.array(G, float)
        G[:, 2] -= self.d
        return G @ self.R


def homography_from_geometry(ground, K, offset=None):
    """Image -> ground (metres) homography from camera height/pitch + intrinsics."""
    offset = CAM_FORWARD_OFFSET_M if offset is None else offset
    fx, fy, cx, cy = K
    gx = np.array([2.0, 2.0, 6.0, 6.0])
    gy = np.array([1.0, -1.0, 1.0, -1.0])
    G = np.stack([gx - offset, gy, np.zeros(4)], axis=1)
    P = ground.ground_to_cam(G)
    if np.any(P[:, 2] <= 0.05):
        return None
    img = np.stack([fx * P[:, 0] / P[:, 2] + cx, fy * P[:, 1] / P[:, 2] + cy], 1)
    return cv2.getPerspectiveTransform(img.astype(np.float32),
                                       np.stack([gx, gy], 1).astype(np.float32))


def fit_plane_ransac(P, iters=80, thresh=0.03, rng=np.random.default_rng(0)):
    if len(P) < 300:
        return None
    idx = rng.integers(0, len(P), (iters, 3))
    a, b, c = P[idx[:, 0]], P[idx[:, 1]], P[idx[:, 2]]
    nrm = np.cross(b - a, c - a)
    nn = np.linalg.norm(nrm, axis=1)
    ok = nn > 1e-6
    nrm[ok] /= nn[ok, None]
    d = -(nrm * a).sum(1)
    cnt = (np.abs(P @ nrm.T + d) < thresh).sum(0)
    cnt[~ok] = 0
    k = int(np.argmax(cnt))
    inl = np.abs(P @ nrm[k] + d[k]) < thresh
    if inl.mean() < 0.3:
        return None
    Q = P[inl]
    cen = Q.mean(0)
    n = np.linalg.svd(Q - cen, full_matrices=False)[2][2]
    return n, -float(n.dot(cen))


def deproject(depth, K, stride=1, v0=0):
    fx, fy, cx, cy = K
    d = depth[::stride, ::stride]
    h, w = d.shape
    u = np.arange(w) * stride
    v = np.arange(h) * stride + v0
    return np.stack([(u[None] - cx) / fx * d, (v[:, None] - cy) / fy * d, d], -1)


# ============================= CALIBRATION =================================
def run_calibration(frame, path=CALIB_FILE):
    """Click 4 corners of a rectangle lying on the ground, then type its size."""
    pts = []
    win = "calibrate: click NEAR-LEFT, NEAR-RIGHT, FAR-RIGHT, FAR-LEFT | Enter=ok r=reset"

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    names = ["near-left", "near-right", "far-right", "far-left"]
    while True:
        vis = frame.copy()
        for i, p in enumerate(pts):
            cv2.circle(vis, p, 6, (0, 0, 255), -1)
            cv2.putText(vis, names[i], (p[0] + 8, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if len(pts) == 4:
            cv2.polylines(vis, [np.array(pts, np.int32)], True, (0, 255, 0), 2)
        cv2.imshow(win, vis)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("r"):
            pts.clear()
        elif k in (13, 10) and len(pts) == 4:
            break
        elif k == ord("q"):
            cv2.destroyWindow(win)
            raise SystemExit("calibration cancelled")
    cv2.destroyWindow(win)

    print("\nDescribe the rectangle you clicked (metres):")
    W = float(input("  width  (left-right, e.g. lane width 3.05): ") or 3.05)
    L = float(input("  length (near-far,  e.g. 3.0): ") or 3.0)
    D = float(input("  distance from robot/camera to the NEAR edge (e.g. 2.0): ") or 2.0)
    C = float(input("  rectangle centre left(+)/right(-) of robot (usually 0): ") or 0.0)
    xmax = float(input(f"  how far ahead to look, BEV_X_MAX [{BEV_X_MAX}]: ") or BEV_X_MAX)
    ymax = float(input(f"  half-width of view, BEV_Y_MAX [{BEV_Y_MAX}]: ") or BEV_Y_MAX)

    ground = np.array([[D, C + W / 2], [D, C - W / 2],
                       [D + L, C - W / 2], [D + L, C + W / 2]], np.float32)
    H = cv2.getPerspectiveTransform(np.array(pts, np.float32), ground)
    data = {"H_img_to_ground": H.tolist(),
            "image_size": [frame.shape[1], frame.shape[0]],
            "bev": {"x_min": min(BEV_X_MIN, D), "x_max": xmax, "y_max": ymax, "res": BEV_RES}}
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[calib] saved {path}")
    return data


def load_calibration(path, frame_shape):
    with open(path) as f:
        data = json.load(f)
    H = np.array(data["H_img_to_ground"], float)
    w0, h0 = data["image_size"]
    h, w = frame_shape[:2]
    if (w, h) != (w0, h0):           # same camera, different resolution
        S = np.diag([w0 / w, h0 / h, 1.0])
        H = H @ S
    b = data.get("bev", {})
    bev = Bev(b.get("x_min", BEV_X_MIN), b.get("x_max", BEV_X_MAX),
              b.get("y_max", BEV_Y_MAX), b.get("res", BEV_RES))
    return H, bev


# ============================ PAINT DETECTION ==============================
def paint_masks(bev_img, valid, bev):
    hsv = cv2.cvtColor(bev_img, cv2.COLOR_BGR2HSV)
    S, V = hsv[..., 1], hsv[..., 2]
    ok = valid > 0
    Vf = V.astype(np.float32)
    okf = ok.astype(np.float32)
    k = bev.cells(WHITE_BG_WINDOW_M)
    bg = cv2.blur(Vf * okf, (k, k)) / np.maximum(cv2.blur(okf, (k, k)), 1e-3)
    med = float(np.median(V[ok])) if ok.any() else 0
    thr = max(WHITE_V_FLOOR, WHITE_V_OVER_MEDIAN * med)
    white = ok & (V >= thr) & (S <= WHITE_S_MAX) & (Vf - bg >= WHITE_REL_MIN)
    yellow = ok & (cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER) > 0)

    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bev.cells(0.04),) * 2)
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bev.cells(0.06),) * 2)

    def clean(m):
        m = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_OPEN, ko)
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, kc)

    return clean(white), clean(yellow)


# ============================= BLOB SHAPES =================================
def classify_blobs(mask, valid, bev, allow_potholes):
    """Split a paint mask into lane lines, stop lines and potholes."""
    res = bev.res
    lines = np.zeros_like(mask)
    stops, potholes = [], []
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return lines, stops, potholes
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    outside = cv2.dilate((valid == 0).astype(np.uint8), np.ones((5, 5), np.uint8))
    Hh, Ww = mask.shape

    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area * res * res < MIN_BLOB_AREA_M2:
            continue
        sub = lab[y:y + h, x:x + w] == i
        cnts, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)

        if allow_potholes:
            A = cv2.contourArea(c) * res * res
            P = cv2.arcLength(c, True) * res
            circ = 4 * math.pi * A / (P * P) if P > 0 else 0
            diam = math.sqrt(4 * A / math.pi)
            at_edge = (x == 0 or y == 0 or x + w >= Ww or y + h >= Hh
                       or outside[y:y + h, x:x + w][sub].any())
            if POTHOLE_DIAM_M[0] <= diam <= POTHOLE_DIAM_M[1] \
                    and circ >= POTHOLE_MIN_CIRC and not at_edge:
                (pc, pr), rad = cv2.minEnclosingCircle(c)
                px, py = bev.to_m(pc + x, pr + y)
                potholes.append((float(px), float(py), rad * res))
                continue

        thick = 2 * float(dt[y:y + h, x:x + w][sub].max()) * res
        if thick > LINE_MAX_THICK_M:
            continue                                  # glare, cars, walls
        length = max(cv2.minAreaRect(c)[1]) * res
        if length < LINE_MIN_LEN_M:
            continue

        if DETECT_STOP_LINES and length >= STOP_MIN_LEN_M:
            rr, cc = np.nonzero(sub)
            pts = np.stack([cc, rr], 1).astype(np.float64) * res
            pts -= pts.mean(0)
            evals, evecs = np.linalg.eigh(np.cov(pts.T))
            dcol, drow = evecs[:, 1]                  # main direction
            angle = math.degrees(math.atan2(abs(drow), abs(dcol)))
            bend = math.sqrt(max(evals[0], 0))
            if angle <= STOP_MAX_ANGLE_DEG and bend <= STOP_MAX_BEND_M:
                xs, ys = bev.to_m(cc + x, rr + y)
                stops.append((float(xs.min()), float(ys.min()), float(ys.max())))
                continue
        lines[y:y + h, x:x + w][sub] = 255
    return lines, stops, potholes


# ============================== LANE FITTING ===============================
def poly_eval(p, x):
    return ((p[0] * x + p[1]) * x + p[2]) * x + p[3]


def _robust_polyfit(xs, ys, degree):
    """Fit a polynomial with Huber reweighting, then return x-domain coefficients."""
    x_mid = 0.5 * (float(np.min(xs)) + float(np.max(xs)))
    x_scale = max(0.5 * float(np.ptp(xs)), 1e-6)
    x_norm = (xs - x_mid) / x_scale
    weights = np.ones_like(ys, dtype=float)

    for _ in range(5):
        coeff_norm = np.polyfit(x_norm, ys, degree, w=np.sqrt(weights))
        residual = ys - np.polyval(coeff_norm, x_norm)
        residual_mid = np.median(residual)
        sigma = 1.4826 * np.median(np.abs(residual - residual_mid))
        cutoff = max(0.04, 1.5 * sigma)
        abs_residual = np.abs(residual - residual_mid)
        weights = np.minimum(1.0, cutoff / np.maximum(abs_residual, 1e-9))

    # Convert the fit from normalized distance back to the existing x basis.
    p_norm = np.poly1d(coeff_norm)
    p_x = p_norm(np.poly1d([1.0 / x_scale, -x_mid / x_scale]))
    coeff = np.asarray(p_x.c, dtype=float)
    return np.concatenate([np.zeros(4 - len(coeff)), coeff])


def find_starts(px, py, bev):
    """Lateral positions where lines begin, from a histogram of the near half."""
    near = px < bev.x_min + 0.5 * (bev.x_max - bev.x_min)
    ys = py[near] if near.sum() > 50 else py
    bins = np.arange(-bev.y_max, bev.y_max + 0.1, 0.1)
    hist, _ = np.histogram(ys, bins)
    hist = np.convolve(hist, np.ones(5) / 5, "same")
    starts = []
    for i in np.argsort(hist)[::-1]:
        if hist[i] < 8:
            break
        yc = (bins[i] + bins[i + 1]) / 2
        if all(abs(yc - s) >= PEAK_MIN_SEP_M for s in starts):
            starts.append(yc)
    return starts


def follow_line(px, py, bev, start_y=None, guide=None):
    """Sliding windows along +x. Follow a guide curve (tracking) or start at
    start_y and extrapolate the local slope (search). Returns poly or None."""
    used = []
    y_pred, slope, last = start_y, 0.0, None
    x0 = bev.x_min
    while x0 < bev.x_max:
        if guide is not None:
            y_pred = poly_eval(guide, x0 + WINDOW_STEP_M / 2)
        sel = np.nonzero((px >= x0) & (px < x0 + WINDOW_STEP_M)
                         & (np.abs(py - y_pred) < WINDOW_HALF_M))[0]
        if len(sel) >= MIN_WINDOW_PIXELS:
            used.append(sel)
            y_new = float(py[sel].mean())
            if last is not None:
                slope = 0.5 * slope + 0.5 * (y_new - last[1]) / (x0 - last[0])
            last = (x0, y_new)
            y_pred = y_new
        if guide is None:
            y_pred = y_pred + slope * WINDOW_STEP_M
        x0 += WINDOW_STEP_M
    if not used:
        return None
    # One center per sliding window avoids giving dense windows more influence.
    xs = np.asarray([float(px[sel].mean()) for sel in used])
    ys = np.asarray([float(py[sel].mean()) for sel in used])
    if np.ptp(xs) < MIN_LINE_SPAN_M:
        return None
    deg = 3 if np.ptp(xs) > 2.5 and len(xs) >= 4 else 1
    return _robust_polyfit(xs, ys, deg)


@dataclass
class LaneState:
    status: str = "SEARCHING"
    left: np.ndarray | None = None       # y = a x^3 + b x^2 + c x + d (metres)
    right: np.ndarray | None = None
    centre: np.ndarray | None = None
    left_colour: str = ""
    right_colour: str = ""
    offset_m: float | None = None        # lane centre left(+)/right(-) of robot
    heading_deg: float | None = None     # lane direction vs robot, + = to the left
    curvature: float | None = None       # 1/m, + = turning left
    width_m: float | None = None
    stop_line_m: float | None = None     # distance to the nearest stop line
    potholes: list = field(default_factory=list)   # (x, y, radius) metres
    line_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))


class LaneTracker:
    def __init__(self, bev):
        self.bev = bev
        self.left = self.right = None
        self.lost_l = self.lost_r = 0

    def _smooth(self, old, new):
        if new is None:
            return old, False
        if old is None:
            return new, True
        anchors = np.linspace(self.bev.x_min, self.bev.x_max, 7)
        old_y = poly_eval(old, anchors)
        new_y = poly_eval(new, anchors)
        if np.max(np.abs(new_y - old_y)) > MAX_JUMP_M:
            return old, False
        smooth_y = (1 - SMOOTHING) * old_y + SMOOTHING * new_y
        return np.polyfit(anchors, smooth_y, 3), True

    def update(self, line_mask, yellow_mask):
        bev = self.bev
        rr, cc = np.nonzero(line_mask)
        px, py = bev.to_m(cc, rr)
        x_near = bev.x_min + 0.5

        # candidates: guided by last frame's lines, plus a fresh search
        cands = []
        for prev in (self.left, self.right):
            if prev is not None:
                p = follow_line(px, py, bev, guide=prev)
                if p is not None:
                    cands.append(p)
        for s in find_starts(px, py, bev):
            p = follow_line(px, py, bev, start_y=s)
            if p is not None:
                cands.append(p)
        uniq = []                                   # drop duplicates
        for p in cands:
            if all(abs(poly_eval(p, x_near) - poly_eval(q, x_near)) > 0.4 for q in uniq):
                uniq.append(p)

        def pick(prev, side):
            on_side = [p for p in uniq if side * poly_eval(p, x_near) > 0]
            if prev is not None:
                near = [p for p in on_side if abs(poly_eval(p, x_near)
                                                  - poly_eval(prev, x_near)) < MAX_JUMP_M]
                if near:
                    return min(near, key=lambda p: abs(poly_eval(p, x_near)
                                                       - poly_eval(prev, x_near)))
            if on_side:      # nearest line on this side of the robot
                return min(on_side, key=lambda p: abs(poly_eval(p, x_near)))
            return None

        L, R = pick(self.left, +1), pick(self.right, -1)
        if L is not None and R is not None:
            w = poly_eval(L, LOOKAHEAD_M) - poly_eval(R, LOOKAHEAD_M)
            if not (LANE_WIDTH_RANGE_M[0] <= w <= LANE_WIDTH_RANGE_M[1]):
                # keep the one that agrees with tracking (or the nearer one)
                if self.right is not None and self.left is None:
                    L = None
                elif self.left is not None and self.right is None:
                    R = None
                elif abs(poly_eval(L, x_near)) < abs(poly_eval(R, x_near)):
                    R = None
                else:
                    L = None

        # each side coasts on its last fit for a few frames, then is dropped
        self.left, okL = self._smooth(self.left, L)
        self.right, okR = self._smooth(self.right, R)
        self.lost_l = 0 if okL else self.lost_l + 1
        self.lost_r = 0 if okR else self.lost_r + 1
        if self.lost_l > MAX_LOST_FRAMES:
            self.left = None
        if self.lost_r > MAX_LOST_FRAMES:
            self.right = None

        st = LaneState(line_points=np.stack([px, py], 1))
        st.left, st.right = self.left, self.right
        if self.left is not None and self.right is not None:
            st.centre = (self.left + self.right) / 2
            st.width_m = float(poly_eval(self.left, LOOKAHEAD_M)
                               - poly_eval(self.right, LOOKAHEAD_M))
            st.status = "TRACKING (2 lines)"
        elif self.left is not None:
            st.centre = self.left - np.array([0, 0, 0, LANE_WIDTH_M / 2])
            st.status = "TRACKING (left line only)"
        elif self.right is not None:
            st.centre = self.right + np.array([0, 0, 0, LANE_WIDTH_M / 2])
            st.status = "TRACKING (right line only)"
        if st.centre is not None:
            a, b, c, _ = st.centre
            x = LOOKAHEAD_M
            st.offset_m = float(poly_eval(st.centre, x))
            dydx = 3 * a * x * x + 2 * b * x + c
            st.heading_deg = math.degrees(math.atan(dydx))
            d2ydx2 = 6 * a * x + 2 * b
            st.curvature = float(d2ydx2 / (1 + dydx * dydx) ** 1.5)

        def colour(p):
            if p is None:
                return ""
            yr, yc = np.nonzero(yellow_mask)
            if len(yr) == 0:
                return "white"
            yx, yy = bev.to_m(yc, yr)
            near = np.abs(yy - poly_eval(p, yx)) < 0.15
            on = np.abs(py - poly_eval(p, px)) < 0.15
            return "yellow" if near.sum() > 0.5 * max(on.sum(), 1) else "white"

        st.left_colour, st.right_colour = colour(self.left), colour(self.right)
        return st


# ============================== DETECTOR ===================================
class LaneDetector:
    def __init__(self, bev):
        self.bev = bev
        self.tracker = LaneTracker(bev)
        self.debug = {}

    def process(self, img, H_ground, valid_img=None):
        """img: BGR frame. H_ground: image -> ground (metres) homography.
        valid_img: optional mask of pixels that are on the ground (depth)."""
        bev = self.bev
        H = bev.A @ H_ground
        size = (bev.cols, bev.rows)
        h, w = img.shape[:2]
        if valid_img is None:
            valid_img = np.full((h, w), 255, np.uint8)
        blur = cv2.GaussianBlur(img, (3, 3), 0)
        bev_img = cv2.warpPerspective(blur, H, size, flags=cv2.INTER_LINEAR)
        valid = cv2.warpPerspective(valid_img, H, size, flags=cv2.INTER_NEAREST)
        valid = cv2.erode(valid, np.ones((3, 3), np.uint8))

        white, yellow = paint_masks(bev_img, valid, bev)
        w_lines, w_stops, holes = classify_blobs(white, valid, bev, DETECT_POTHOLES)
        y_lines, y_stops, _ = classify_blobs(yellow, valid, bev, False)
        lines = cv2.bitwise_or(w_lines, y_lines)

        st = self.tracker.update(lines, y_lines)
        st.potholes = holes
        stops = [s for s in w_stops + y_stops if s[1] < 1.5 and s[2] > -1.5]
        st.stop_line_m = min(s[0] for s in stops) if stops else None
        # all paint the robot must not cross, including stop lines
        allp = cv2.bitwise_or(white, yellow)
        rr, cc = np.nonzero(allp)
        ax, ay = bev.to_m(cc, rr)
        keep = np.ones(len(ax), bool)
        for (hx, hy, r) in holes:                     # potholes reported separately
            keep &= (ax - hx) ** 2 + (ay - hy) ** 2 > r * r
        st.line_points = np.stack([ax[keep], ay[keep]], 1)

        self.debug = dict(H=H, bev_img=bev_img, valid=valid, valid_img=valid_img, white=white,
                          yellow=yellow, lines=lines, stops=stops)
        return st


# ============================== DRAWING ====================================
def _curve_px(p, bev, x0=None):
    xs = np.linspace(x0 or bev.x_min, bev.x_max, 40)
    c, r = bev.to_px(xs, poly_eval(p, xs))
    return np.stack([c, r], 1).astype(np.float32)


def draw(img, st, det, fps):
    bev, dbg = det.bev, det.debug
    H = dbg["H"]
    Hinv = np.linalg.inv(H)
    h, w = img.shape[:2]

    def to_img(pts):
        return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), Hinv).reshape(-1, 2)

    # ---- camera view
    cam = img.copy()
    wm = cv2.warpPerspective(dbg["white"], Hinv, (w, h), flags=cv2.INTER_NEAREST)
    ym = cv2.warpPerspective(dbg["yellow"], Hinv, (w, h), flags=cv2.INTER_NEAREST)
    cam[wm > 0] = (255, 255, 255)
    cam[ym > 0] = (0, 220, 255)
    if st.centre is not None:
        hw = (st.width_m or LANE_WIDTH_M) / 2
        left = st.left if st.left is not None else st.centre + np.array([0, 0, 0, hw])
        right = st.right if st.right is not None else st.centre - np.array([0, 0, 0, hw])
        poly = np.vstack([to_img(_curve_px(left, bev)),
                          to_img(_curve_px(right, bev))[::-1]]).astype(np.int32)
        ov = cam.copy()
        cv2.fillPoly(ov, [poly], (0, 200, 0))
        blend = cv2.addWeighted(ov, 0.3, cam, 0.7, 0)
        ground_px = dbg["valid_img"] > 0          # don't paint over barrels / people
        cam[ground_px] = blend[ground_px]
        cv2.polylines(cam, [to_img(_curve_px(st.centre, bev)).astype(np.int32)],
                      False, (255, 255, 0), 2)
        for p, col in ((st.left, (255, 0, 0)), (st.right, (0, 255, 255))):
            if p is not None:
                cv2.polylines(cam, [to_img(_curve_px(p, bev)).astype(np.int32)],
                              False, col, 3)
    for (sx, y0, y1) in dbg["stops"]:
        c0, r0 = bev.to_px(sx, y0)
        c1, r1 = bev.to_px(sx, y1)
        q = to_img(np.array([[c0, r0], [c1, r1]], np.float32)).astype(int)
        cv2.line(cam, tuple(q[0]), tuple(q[1]), (0, 0, 255), 4)
    for (px, py, r) in st.potholes:
        ang = np.linspace(0, 2 * np.pi, 30)
        c, rr = bev.to_px(px + r * np.cos(ang), py + r * np.sin(ang))
        q = to_img(np.stack([c, rr], 1).astype(np.float32)).astype(np.int32)
        cv2.polylines(cam, [q], True, (0, 0, 255), 2)

    # ---- bird's-eye view
    b = (dbg["bev_img"] * 0.5).astype(np.uint8)
    b[dbg["valid"] == 0] = (25, 25, 25)
    b[dbg["white"] > 0] = (120, 120, 120)
    b[dbg["lines"] > 0] = (255, 255, 255)
    b[dbg["yellow"] > 0] = (0, 220, 255)
    for xm in range(int(math.ceil(bev.x_min)), int(bev.x_max) + 1):
        _, r = bev.to_px(xm, 0)
        cv2.line(b, (0, int(r)), (bev.cols, int(r)), (60, 60, 60), 1)
        cv2.putText(b, f"{xm}m", (3, int(r) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (150, 150, 150), 1)
    for p, col in ((st.left, (255, 0, 0)), (st.right, (0, 255, 255)),
                   (st.centre, (255, 255, 0))):
        if p is not None:
            cv2.polylines(b, [_curve_px(p, bev).astype(np.int32)], False, col, 2)
    for (px, py, r) in st.potholes:
        c, rr = bev.to_px(px, py)
        cv2.circle(b, (int(c), int(rr)), int(r / bev.res), (0, 0, 255), 2)
    for (sx, y0, y1) in dbg["stops"]:
        c0, r0 = bev.to_px(sx, y0)
        c1, _ = bev.to_px(sx, y1)
        cv2.line(b, (int(c0), int(r0)), (int(c1), int(r0)), (0, 0, 255), 3)
    rc, rr_ = bev.to_px(bev.x_min, 0)
    cv2.circle(b, (int(rc), int(rr_)), 6, (0, 255, 0), -1)

    # ---- compose
    ph = 400
    cam_s = cv2.resize(cam, (int(w * ph / h), ph), interpolation=cv2.INTER_AREA)
    b_s = cv2.resize(b, (int(b.shape[1] * ph / b.shape[0]), ph), interpolation=cv2.INTER_AREA)
    out = np.hstack([cam_s, b_s])
    txt = [f"{st.status}   {fps:4.1f} FPS"]
    if st.offset_m is not None:
        txt.append(f"centre {st.offset_m:+.2f} m (+ = left)  heading {st.heading_deg:+.1f} deg"
                   f"  curv {st.curvature:+.3f} 1/m")
    if st.width_m is not None:
        txt.append(f"lane width {st.width_m:.2f} m   left {st.left_colour}  right {st.right_colour}")
    if st.stop_line_m is not None:
        txt.append(f"STOP LINE in {st.stop_line_m:.2f} m")
    if st.potholes:
        txt.append("POTHOLE at " + ", ".join(f"({x:.1f}, {y:+.1f})" for x, y, _ in st.potholes))
    bar = np.zeros((22 * len(txt) + 10, out.shape[1], 3), np.uint8)
    for i, t in enumerate(txt):
        cv2.putText(bar, t, (10, 22 * i + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([out, bar])


# =============================== SOURCES ===================================
class VideoSource:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(int(path) if str(path).isdigit() else path)
        if not self.cap.isOpened():
            raise IOError(f"cannot open {path}")

    def read(self):
        ok, img = self.cap.read()
        return (img, None, None) if ok else None

    def close(self):
        self.cap.release()


class RealSenseSource:
    def __init__(self, bag=None, record=None, w=640, h=480, fps=30):
        import pyrealsense2 as rs
        self.pipe, cfg = rs.pipeline(), rs.config()
        if bag:
            cfg.enable_device_from_file(bag, repeat_playback=False)
        else:
            cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
            cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
            if record:
                cfg.enable_record_to_file(record)
        prof = self.pipe.start(cfg)
        if bag:
            prof.get_device().as_playback().set_real_time(False)
        self.scale = prof.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        vs = prof.get_stream(rs.stream.color).as_video_stream_profile()
        i = vs.get_intrinsics()
        self.K = (i.fx, i.fy, i.ppx, i.ppy)
        self.rgb = vs.format() == rs.format.rgb8

    def read(self):
        try:
            fr = self.align.process(self.pipe.wait_for_frames(5000))
        except RuntimeError:
            return None                              # end of a .bag
        c, d = fr.get_color_frame(), fr.get_depth_frame()
        if not c or not d:
            return self.read()
        img = np.asanyarray(c.get_data()).copy()
        if self.rgb:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        depth = np.asanyarray(d.get_data()).astype(np.float32) * self.scale
        return img, depth, self.K

    def close(self):
        self.pipe.stop()


def geometry_from_depth(depth, K, prev):
    """Fit the ground plane: returns (Ground, valid_img) or (prev, None)."""
    h = depth.shape[0]
    top = int(0.35 * h)
    P = deproject(depth[top:], K, 8, v0=top).reshape(-1, 3)
    P = P[(P[:, 2] > 0.5) & (P[:, 2] < 6.0)]
    fit = fit_plane_ransac(P.astype(np.float64))
    g = prev
    if fit is not None:
        cand = Ground(*fit)
        nominal = Ground.from_mount(CAM_HEIGHT_M, CAM_PITCH_DEG)
        tilt = math.degrees(math.acos(min(1, abs(cand.n.dot(nominal.n)))))
        if tilt < 20 and 0.25 < cand.d < 2.5:
            g = cand if prev is None else Ground(0.7 * prev.n + 0.3 * cand.n,
                                                 0.7 * prev.d + 0.3 * cand.d)
    if g is None:
        return None, None
    Pf = deproject(depth, K, 2)
    hgt = Pf @ g.n + g.d
    z = Pf[..., 2]
    above = ((z > 0.1) & (z < 8) & (hgt > NONGROUND_HEIGHT_M + 0.004 * z * z))
    m = cv2.resize(above.astype(np.uint8) * 255, (depth.shape[1], depth.shape[0]),
                   interpolation=cv2.INTER_NEAREST)
    m = cv2.dilate(m, np.ones((9, 9), np.uint8))
    return g, cv2.bitwise_not(m)


# ================================ MAIN =====================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video")
    ap.add_argument("--webcam")
    ap.add_argument("--realsense", action="store_true")
    ap.add_argument("--bag")
    ap.add_argument("--record")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--calib", default=CALIB_FILE)
    ap.add_argument("--save")
    ap.add_argument("--no-gui", action="store_true")
    a = ap.parse_args()

    if a.realsense or a.bag:
        src = RealSenseSource(bag=a.bag, record=a.record)
    elif a.video or a.webcam is not None:
        src = VideoSource(a.video if a.video else a.webcam)
    else:
        ap.error("give --video, --webcam, --realsense or --bag")

    first = src.read()
    if first is None:
        raise SystemExit("no frames")
    img, depth, K = first

    use_depth = depth is not None and not a.calibrate and not os.path.exists(a.calib)
    if a.calibrate:
        run_calibration(img, a.calib)
    if os.path.exists(a.calib) and not use_depth:
        H_ground, bev = load_calibration(a.calib, img.shape)
        mode = f"calibration file {a.calib}"
    else:
        bev = Bev()
        H_ground = None
        mode = "depth ground plane" if use_depth else \
            f"mount settings (h={CAM_HEIGHT_M} m, pitch={CAM_PITCH_DEG} deg)"
    print(f"[info] geometry from: {mode}")

    det = LaneDetector(bev)
    ground, writer, paused, show_masks = None, None, False, False
    fps, t_last = 0.0, time.perf_counter()
    frame = first
    try:
        while True:
            if not paused:
                img, depth, K = frame
                if K is None:
                    K = intrinsics_from_fov(img.shape[1], img.shape[0])
                valid = None
                if use_depth:
                    ground, valid = geometry_from_depth(depth, K, ground)
                    g = ground or Ground.from_mount(CAM_HEIGHT_M, CAM_PITCH_DEG)
                    H_ground = homography_from_geometry(g, K)
                elif H_ground is None:
                    H_ground = homography_from_geometry(
                        Ground.from_mount(CAM_HEIGHT_M, CAM_PITCH_DEG), K)
                st = det.process(img, H_ground, valid)
                now = time.perf_counter()
                fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6)
                t_last = now
                vis = draw(img, st, det, fps)

                if a.save:
                    if writer is None:
                        writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                                 30, (vis.shape[1], vis.shape[0]))
                    writer.write(vis)
                if a.no_gui:
                    off = "--" if st.offset_m is None else f"{st.offset_m:+.2f}"
                    print(f"{st.status:28s} offset {off} m  stop {st.stop_line_m}"
                          f"  potholes {len(st.potholes)}")

            if not a.no_gui:
                cv2.imshow("lane detection", vis)
                if show_masks:
                    d = det.debug
                    masks = np.hstack([d["white"],d["yellow"],d["lines"]])
                    masks = cv2.resize(masks,None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST)
                    cv2.imshow("masks: white | yellow | lines", masks)
                    
                k = cv2.waitKey(1 if not paused else 30) & 0xFF
                if k == ord("q"):
                    break
                if k in (ord("p"), ord(" ")):
                    paused = not paused
                if k == ord("m"):
                    show_masks = not show_masks
                if k == ord("c") and ground is not None:
                    print(f"[calib] camera height {ground.d:.3f} m, pitch {ground.pitch_deg:.2f} deg")
            if not paused:
                frame = src.read()
                if frame is None:
                    break
    finally:
        src.close()
        if writer:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
