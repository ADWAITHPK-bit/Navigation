
from pathlib import Path
import math
import sys
import time
import argparse

import cv2
import numpy as np
import json
import pyrealsense2 as rs



# ============================================================
# 1. IMPORT OUR EXISTING MODULES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

LANE_DIR = BASE_DIR / "lane_detection"
DEPTH_DIR = BASE_DIR / "igvc-not-ivdc"

sys.path.insert(0, str(LANE_DIR))
sys.path.insert(0, str(DEPTH_DIR))

import lane_detector_V1 as lane
from lane_detection.neural_lane import LaneDetector as NeuralLaneDetector
import hazard_detector as hazard
from pathfinder import Pathfinder, PathfinderConfig, PathResult
import depth_viewer as depth_viewer


CALIB_PATH = LANE_DIR / "calib.json"
HAZARD_CALIB_PATH = BASE_DIR / "hazard_calib.json"

WIDTH = 640
HEIGHT = 480
FPS = 30


def lane_point_to_planner(forward_m, left_m):
    """Convert lane coordinates to planner coordinates."""
    return -left_m, forward_m


def lane_curve_to_planner(poly, forward_m):
    """Convert a lane curve point into planner coordinates."""
    left_m = lane.poly_eval(poly, forward_m)
    return lane_point_to_planner(forward_m, left_m)


def build_lane_mask(lane_state, planner, bev,
                    robot_radius_m=0.35,
                    boundary_margin_m=0.05):
    """
    True = allowed robot-centre position.
    False = outside the safe detected lane corridor.
    """

    if lane_state.status != "TRACKING (2 lines)":
        return None

    if lane_state.left is None or lane_state.right is None:
        return None

    cfg = planner.cfg

    xs = cfg.x_min_m + (
        np.arange(planner.nx) + 0.5
    ) * cfg.cell_m

    ys = cfg.y_min_m + (
        np.arange(planner.ny) + 0.5
    ) * cfg.cell_m

    xx, yy = np.meshgrid(xs, ys)

    # Lane curves: forward distance -> left-positive position
    left = lane.poly_eval(lane_state.left, yy)
    right = lane.poly_eval(lane_state.right, yy)

    # Convert left-positive lane positions to right-positive planner positions
    left_x = -left
    right_x = -right

    clearance = robot_radius_m + boundary_margin_m

    # Robot centre must remain between the inward-offset boundaries
    safe_left = left_x + clearance
    safe_right = right_x - clearance

    mask = (
        (yy >= max(bev.x_min + 0.05, getattr(lane_state, "observed_forward_min", bev.x_min)))
        & (yy <= min(bev.x_max - 0.05, getattr(lane_state, "observed_forward_max", bev.x_max)))
        & (safe_left <= safe_right)
        & (xx >= safe_left)
        & (xx <= safe_right)
    )

    return mask.astype(bool)

def draw_planning_view(bev, lane_state, hazards,
                       planning_result, planning_status):

    img = np.full(
        (bev.rows, bev.cols, 3),
        (38, 38, 38),
        dtype=np.uint8,
    )

    def to_pixel(x_right, y_forward):
        col, row = bev.to_px(y_forward, -x_right)
        return int(round(float(col))), int(round(float(row)))

    # Draw original left/right lane boundaries and centreline
    if lane_state.centre is not None:
        forward = np.linspace(bev.x_min, bev.x_max, 100)

        for curve, color in [
            (lane_state.left, (0, 255, 255)),
            (lane_state.right, (0, 255, 255)),
            (lane_state.centre, (255, 255, 255)),
        ]:
            if curve is None:
                continue

            pts = []
            for distance in forward:
                left = float(lane.poly_eval(curve, distance))
                pts.append(to_pixel(-left, distance))

            cv2.polylines(
                img,
                [np.asarray(pts, dtype=np.int32)],
                False,
                color,
                2,
            )

    # Draw detected hazards, including inflated safety radius
    for h in hazards:
        px, py = to_pixel(h.x, h.y)
        radius_px = int(round(h.radius / bev.res))

        cv2.circle(
            img, (px, py), radius_px, (0, 0, 255), 1
        )

        cv2.circle(
            img, (px, py), 3, (0, 0, 255), -1
        )

    # Draw the A* planned path
    if planning_result is not None and not planning_result.blocked:
        points = [
            to_pixel(x, y)
            for x, y in planning_result.points
        ]

        if len(points) >= 2:
            cv2.polylines(
                img,
                [np.asarray(points, dtype=np.int32)],
                False,
                (0, 255, 0),
                2,
            )

    # Enlarge for easier viewing
    img = cv2.resize(
        img,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_NEAREST,
    )

    cv2.putText(
        img,
        planning_status,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0) if planning_status == "PATH FOUND" or "TRACKING" in planning_status
        else (0, 0, 255),
        2,
    )

    return img

# ============================================================
# 2. MAIN INTEGRATED PERCEPTION SYSTEM
# ============================================================

def detour_score(points, hazards, extra_clearance_m, goal_lane_clearance_m):
    """Prefer clearance, then a shorter path for the same forward progress."""
    clearance = goal_lane_clearance_m
    length = 0.0
    for (ax, ay), (bx, by) in zip(points, points[1:]):
        dx, dy = bx - ax, by - ay
        segment_length = math.hypot(dx, dy)
        if segment_length == 0:
            continue
        length += segment_length
        for h in hazards:
            fraction = ((h.x - ax) * dx + (h.y - ay) * dy) / segment_length**2
            fraction = max(0.0, min(1.0, fraction))
            distance = math.hypot(h.x - (ax + fraction * dx), h.y - (ay + fraction * dy))
            clearance = min(clearance, distance - h.radius - extra_clearance_m)
    return clearance, -length


def plan_lane(lane_state, planner, bev, hazards, robot_radius_m):
    mask = build_lane_mask(lane_state, planner, bev, robot_radius_m)
    if mask is None or lane_state.centre is None:
        return None, mask

    start_forward = max(bev.x_min, getattr(lane_state, "observed_forward_min", bev.x_min)) + 0.15
    # Approach the actual detected centre, not an artificial straight-ahead point.
    start = lane_point_to_planner(start_forward, float(lane.poly_eval(lane_state.centre, start_forward)))
    goal_forward = min(bev.x_max, getattr(lane_state, "observed_forward_max", bev.x_max)) - 0.15
    goal = lane_point_to_planner(
        goal_forward, float(lane.poly_eval(lane_state.centre, goal_forward))
    )
    centre_path = planner.plan(start, goal, hazards, lane_mask=mask)
    if not centre_path.blocked and centre_path.reached_goal:
        return centre_path, mask

    blocked = PathResult([start], reached_goal=False, blocked=True)
    cfg = planner.cfg
    if not cfg.y_min_m <= goal_forward < cfg.y_max_m:
        return blocked, mask

    start_col, start_row = planner.world_to_cell(*start)
    goal_row = planner.world_to_cell(*goal)[1]
    free = (mask & ~planner.build_occupancy(hazards)).astype(np.uint8)
    if not planner._in_bounds(start_col, start_row) or not free[start_row, start_col]:
        return blocked, mask
    # A* permits diagonal moves only when both adjacent cells are free.
    # Four-connected flood fill therefore rules out unreachable goal cells.
    cv2.floodFill(free, None, (start_col, start_row), 2, flags=4)

    lane_columns = np.flatnonzero(mask[goal_row])
    candidate_columns = np.flatnonzero(free[goal_row] == 2)
    best_path, best_score = blocked, (-math.inf, -math.inf, -math.inf)
    for col in candidate_columns:
        x, _ = planner.cell_to_world(col, goal_row)
        if not cfg.x_min_m <= x < cfg.x_max_m:
            continue
        path = planner.plan(start, (x, goal_forward), hazards, lane_mask=mask)
        if path.blocked or not path.reached_goal:
            continue
        lane_clearance = (min(col - lane_columns[0], lane_columns[-1] - col) + 0.5) * cfg.cell_m
        score = (*detour_score(path.points, hazards, cfg.extra_clearance_m, lane_clearance),
                 -abs(x - goal[0]))
        if score > best_score:
            best_path, best_score = path, score
    return best_path, mask


def planning_hazards(depth_hazards, potholes, robot_radius_m):
    hazards = list(depth_hazards)
    for index, (forward, left, radius) in enumerate(potholes, start=1):
        x, y = lane_point_to_planner(forward, left)
        hazards.append(hazard.Hazard(
            -index, x, y, radius + robot_radius_m, radius,
            max(0.0, math.hypot(x, y) - radius), True,
        ))
    return hazards


def main(argv=None, *, on_frame=None, on_invalid_frame=None, on_key=None):

    parser = argparse.ArgumentParser()
    parser.add_argument("--height", type=float, default=1.30)
    parser.add_argument("--tilt", type=float, default=0.0)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--robot-radius-m", type=float, default=0.35)
    parser.add_argument("--lane-model", type=Path)
    parser.add_argument("--lane-config", type=Path)
    args = parser.parse_args(argv)
    if not math.isfinite(args.robot_radius_m) or args.robot_radius_m <= 0:
        parser.error("--robot-radius-m must be finite and positive")

    # --------------------------------------------------------
    # A. START REALSENSE CAMERA ONCE
    # --------------------------------------------------------

    pipeline = rs.pipeline()
    config = rs.config()

    config.enable_stream(
        rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS
    )
    config.enable_stream(
        rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS
    )

    profile = pipeline.start(config)

    depth_scale = (
        profile.get_device()
        .first_depth_sensor()
        .get_depth_scale()
    )

    align = rs.align(rs.stream.color)

    # Match the hazard detector's depth filtering approach.
    # Do not use hole filling, since that may create artificial
    # obstacle depth values.
    spatial_filter = rs.spatial_filter()
    temporal_filter = rs.temporal_filter()

    intrinsics = (
        profile.get_stream(rs.stream.color)
        .as_video_stream_profile()
        .get_intrinsics()
    )

    # --------------------------------------------------------
    # B. INITIALIZE HAZARD DETECTOR
    # --------------------------------------------------------

    if HAZARD_CALIB_PATH.exists():
        with open(HAZARD_CALIB_PATH, "r") as f:
            saved = json.load(f)

        args.height = saved["cam_height_m"]
        args.tilt = saved["cam_tilt_deg"]

        print("[INFO] Loaded saved hazard calibration")

    hazard_config = hazard.HazardConfig(
        cam_height_m=args.height,
        cam_tilt_deg=args.tilt,
        safety_margin_m=args.robot_radius_m,
        confirm_frames=1 if on_frame is not None else 3,
    )
    hazard_detector = hazard.HazardDetector(
        hazard_config, intrinsics
    )

    lane_detector = None
    show_masks = False

    fps_est = 0.0
    last_time = time.perf_counter()

    print("[INFO] RealSense D455 started")
    print("[INFO] One shared RGB + depth pipeline")
    print("[INFO] Press c to calibrate hazard floor geometry")
    print("[INFO] Press m for lane masks")
    print("[INFO] Press q to quit")

    try:
        # ----------------------------------------------------
        # C. READ FIRST FRAME AND LOAD LANE CALIBRATION
        # ----------------------------------------------------

        frames = align.process(pipeline.wait_for_frames(5000))
        color_frame = frames.get_color_frame()

        if not color_frame:
            raise RuntimeError("No RGB frame received")

        first_color = np.asanyarray(
            color_frame.get_data()
        ).copy()

        if args.calibrate or not CALIB_PATH.exists():
            lane.run_calibration(
                first_color,
                str(CALIB_PATH)
            )

        H_ground, bev = lane.load_calibration(
            str(CALIB_PATH),
            first_color.shape
        )

        lane_detector = NeuralLaneDetector(bev, model_path=args.lane_model,
                                           config_path=args.lane_config)

        planner_cfg = PathfinderConfig(
            x_min_m=-bev.y_max,
            x_max_m=bev.y_max,
            y_min_m=bev.x_min - 0.1,
            y_max_m=bev.x_max + 0.1,
            cell_m=0.05,
            extra_clearance_m=0.05,
            start_clear_radius_m=0.0,
        )

        planner = Pathfinder(planner_cfg)

        print("[INFO] Lane-constrained A* planner initialized")        

        print("[INFO] Lane calibration loaded:", CALIB_PATH)
        print("[INFO] Lane detector initialized")
        print("[INFO] Hazard detector initialized")

        # ----------------------------------------------------
        # D. MAIN LOOP
        # ----------------------------------------------------

        while True:

            if on_frame is None:
                frames = pipeline.wait_for_frames(5000)
            else:
                success, frames = pipeline.try_wait_for_frames(200)
                if not success:
                    if on_invalid_frame is not None:
                        on_invalid_frame("camera timeout")
                    key = cv2.waitKey(1) & 0xFF
                    if on_key is not None and key != ord("s"):
                        on_key(key)
                    if key == ord("q"):
                        break
                    continue
            received_at = time.monotonic()
            frames = align.process(frames)

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()

            if not color_frame or not depth_frame:
                if on_invalid_frame is not None:
                    on_invalid_frame("missing RGB or depth frame")
                key = cv2.waitKey(1) & 0xFF
                if on_key is not None and key != ord("s"):
                    on_key(key)
                if key == ord("q"):
                    break
                continue

            # Apply depth filters
            depth_frame = spatial_filter.process(depth_frame)
            depth_frame = temporal_filter.process(depth_frame)

            # Convert RealSense frames to numpy arrays
            color = np.asanyarray(
                color_frame.get_data()
            ).copy()

            depth_m = (
                np.asanyarray(depth_frame.get_data())
                .astype(np.float32)
                * depth_scale
            )

            # ------------------------------------------------
            # E. LANE DETECTION
            # ------------------------------------------------

            lane_state = lane_detector.process(
                color,
                H_ground
            )

            # ------------------------------------------------
            # F. DEPTH-BASED HAZARD DETECTION
            # ------------------------------------------------

            hazards = planning_hazards(
                hazard_detector.update(depth_m), lane_state.potholes, args.robot_radius_m
            )
            planning_result, lane_mask = plan_lane(
                lane_state, planner, bev, hazards, args.robot_radius_m
            )
            planning_status = "WAITING FOR TWO LANES"
            if planning_result is not None:
                planning_status = "NO SAFE PATH" if planning_result.blocked else "PATH FOUND"
            if on_frame is not None:
                # A mostly invalid depth image cannot establish free space.
                central_depth = depth_m[HEIGHT // 3:, WIDTH // 4:3 * WIDTH // 4]
                if np.count_nonzero(central_depth > 0) < 0.25 * central_depth.size:
                    on_invalid_frame("insufficient valid depth")
                    planning_status = "STOPPED: INSUFFICIENT VALID DEPTH"
                else:
                    planning_result, planning_status = on_frame(
                        planning_result, planner, lane_mask, hazards,
                        hazard_detector.hfov, received_at,
                    )
                    
            planning_view = draw_planning_view(
                bev,
                lane_state,
                hazards,
                planning_result,
                planning_status,
            )

            cv2.imshow("IGVC - A* Planned Path", planning_view)                   

            # ------------------------------------------------
            # G. FPS
            # ------------------------------------------------

            now = time.perf_counter()
            dt = max(now - last_time, 1e-6)
            last_time = now

            fps_est = (
                1.0 / dt if fps_est == 0
                else 0.9 * fps_est + 0.1 / dt
            )

            # ------------------------------------------------
            # H. LANE VISUALIZATION
            # ------------------------------------------------

            lane_view = lane.draw(
                color, lane_state, lane_detector, fps_est
            )

            cv2.imshow("IGVC - Lane Detection", lane_view)

            # ------------------------------------------------
            # I. HAZARD VISUALIZATION
            # ------------------------------------------------

            hazard_camera = color.copy()

            hazard.draw_camera_view(
                hazard_camera,
                hazard_detector,
                hazards
            )

            top_down = hazard.draw_top_down(
                hazard_detector,
                hazards,
                WIDTH,
                HEIGHT
            )

            hazard_view = np.hstack([
                hazard_camera,
                top_down
            ])

            cv2.imshow(
                "IGVC - Hazard Detection",
                hazard_view
            )

            # ------------------------------------------------
            # J. DEPTH VIEWER
            # ------------------------------------------------

            far_m = 6.0

            depth_view = depth_viewer.colorize(
                depth_m,
                far_m
            )

            depth_viewer.draw_colorbar(
                depth_view,
                far_m
            )

            cx, cy = WIDTH // 2, HEIGHT // 2

            distance = depth_viewer.distance_at(
                depth_m,
                cx,
                cy
            )

            depth_viewer.draw_marker(
                depth_view,
                cx,
                cy,
                distance,
                (255, 255, 255)
            )

            cv2.imshow(
                "IGVC - Depth Viewer",
                depth_view
            )

            # ------------------------------------------------
            # K. OPTIONAL LANE DEBUG MASKS
            # ------------------------------------------------

            if show_masks:
                debug = lane_detector.debug

                masks = np.hstack([
                    debug["white"],
                    debug["yellow"],
                    debug["lines"]
                ])

                masks = cv2.resize(
                    masks,
                    None,
                    fx=3,
                    fy=3,
                    interpolation=cv2.INTER_NEAREST
                )

                cv2.imshow("IGVC - Lane Masks", masks)

            # ------------------------------------------------
            # L. TERMINAL OUTPUT
            # ------------------------------------------------

            offset = lane_state.offset_m
            offset_text = (
                f"{offset:+.2f} m"
                if offset is not None else "N/A"
            )

            print(
                f"\rFPS: {fps_est:5.1f} | "
                f"Lane: {lane_state.status:28s} | "
                f"Offset: {offset_text:>8s} | "
                f"Hazards: {len(hazards)} | {planning_status:45s}",
                end="",
                flush=True
            )

            # ------------------------------------------------
            # M. KEYBOARD CONTROLS
            # ------------------------------------------------

            key = cv2.waitKey(1) & 0xFF

            if on_key is not None:
                on_key(key)
            if key == ord("q"):
                break

            elif key == ord("m"):
                show_masks = not show_masks

                if not show_masks:
                    cv2.destroyWindow("IGVC - Lane Masks")

            elif key == ord("c"):
                if on_invalid_frame is not None:
                    on_invalid_frame("camera calibration")
                result = hazard_detector.calibrate_floor(depth_m)

                if result is None:
                    print("\n[WARN] Floor calibration failed")

                else:
                    height, tilt, roll = result

                    # Apply calibration immediately
                    hazard_config.cam_height_m = height
                    hazard_config.cam_tilt_deg = tilt

                    print(
                        f"\n[CALIB] Height: {height:.3f} m | "
                        f"Tilt: {tilt:.2f} deg | "
                        f"Roll: {roll:.2f} deg"
                    )

                    # Save calibration permanently
                    calibration_data = {
                        "cam_height_m": float(height),
                        "cam_tilt_deg": float(tilt),
                        "cam_roll_deg": float(roll)
                    }

                    with open(HAZARD_CALIB_PATH, "w") as f:
                        json.dump(calibration_data, f, indent=2)

                    print("[INFO] Hazard calibration saved:", HAZARD_CALIB_PATH)
                    print("[NOTE] Roll is recorded but not compensated.")

    finally:
        try:
            if on_invalid_frame is not None:
                on_invalid_frame("camera shutdown")
        finally:
            pipeline.stop()
            cv2.destroyAllWindows()
        print("\n[INFO] Camera stopped")


if __name__ == "__main__":
    main()
