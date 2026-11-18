"""Run the IGVC AutoNav stack with an optional hardware drive adapter."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
from importlib import import_module
import json
import math
from pathlib import Path
from queue import Empty
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def load_route(path):
    route = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(route, dict) or not isinstance(route.get("waypoints"), list):
        raise ValueError("Expected entry, waypoints, and exit in the route JSON")
    points = [route.get("entry"), *route["waypoints"], route.get("exit")]
    for point in points:
        if (not isinstance(point, list) or len(point) != 2
                or not all(type(value) in (int, float) for value in point)
                or not (-90 <= point[0] <= 90 and -180 <= point[1] <= 180)):
            raise ValueError("Each waypoint must be [latitude_deg, longitude_deg]")
    if len({tuple(point) for point in points}) != len(points):
        raise ValueError("Route waypoints must be distinct")
    return points


def localization_snapshot(hub, manager, logger):
    # Process the backlog as it stood on arrival so serial traffic cannot starve the camera.
    for _ in range(hub.events.qsize()):
        try:
            event = hub.events.get_nowait()
        except Empty:
            break
        if time.monotonic() - event.timestamp > hub.config.max_queue_age:
            raise RuntimeError("Localisation event queue is stale")
        manager.process(event)
        if logger is not None:
            logger.record(event, manager)
    if hub.stop.is_set():
        try:
            failure = hub.failures.get_nowait()
        except Empty:
            failure = "Localisation serial readers stopped"
        raise RuntimeError(failure)
    return manager.snapshot()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--localisation-config", type=Path)
    parser.add_argument("--localisation-log", help="New CSV path relative to localisation/")
    parser.add_argument("--route", type=Path, help="JSON containing the provided GPS waypoints")
    parser.add_argument("--start-bearing-deg", type=float, help="True bearing, clockwise from north at IMU zero")
    parser.add_argument("--arrival-radius-m", type=float, default=1.0)
    parser.add_argument("--allow-gps-pivot", action="store_true",
                        help="Permit GPS pivot only after radius is verified to enclose the full rotating footprint")
    parser.add_argument("--robot-radius-m", type=float, default=0.35)
    parser.add_argument("--gps-handoff-distance-m",type=float,default=3.0)
    parser.add_argument("--reacquire-extension-m",type=float,default=0.0,
                        help="Bounded GPS continuation beyond exit along the final segment while seeking lanes")
    parser.add_argument("--max-linear-m-s", type=float, default=0.60)
    parser.add_argument("--drive-adapter", help="Onboard module:factory providing send(Twist) and close()")
    parser.add_argument("--drive-config", type=Path, help="Built-in serial motor/encoder bridge configuration")
    parser.add_argument("--lane-model", type=Path)
    parser.add_argument("--lane-config", type=Path)
    parser.add_argument("--height", type=float, help="Camera height if no hazard calibration is saved")
    parser.add_argument("--tilt", type=float, help="Camera tilt if no hazard calibration is saved")
    parser.add_argument("--calibrate", action="store_true", help="Redo the camera lane calibration")
    args = parser.parse_args(argv)

    if args.drive_adapter and args.drive_config:
        parser.error("Choose --drive-config or --drive-adapter")
    if (args.drive_config or args.drive_adapter) and not args.localisation_config:
        parser.error("Live driving requires --localisation-config for encoder fusion")

    if (args.route or args.localisation_log) and not args.localisation_config:
        parser.error("--route and --localisation-log require --localisation-config")
    for option in ("arrival_radius_m", "robot_radius_m", "max_linear_m_s"):
        value = getattr(args, option)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{option.replace('_', '-')} must be finite and positive")
    if args.max_linear_m_s > 2.2352:
        parser.error("--max-linear-m-s cannot exceed the IGVC 5 mph limit")
    if not all(math.isfinite(v) and v>=0 for v in (args.gps_handoff_distance_m,args.reacquire_extension_m)):
        parser.error("GPS handoff/reacquisition distances must be finite and nonnegative")
    if args.start_bearing_deg is not None and not 0 <= args.start_bearing_deg < 360:
        parser.error("--start-bearing-deg must be in [0, 360)")
    if args.drive_adapter and ":" not in args.drive_adapter:
        parser.error("--drive-adapter must be module:factory")

    sys.path[:0] = [str(ROOT), str(ROOT / "perception")]
    drive_config = None
    if args.drive_config:
        from hardware.serial_drive import DriveConfig
        try:
            drive_config = DriveConfig.load(args.drive_config)
        except (ValueError, OSError) as exc:
            parser.error(f"Invalid drive configuration: {exc}")
    route = load_route(args.route) if args.route else None
    start_heading = (None if args.start_bearing_deg is None else
                     math.radians(90 - args.start_bearing_deg))

    config = None
    if args.localisation_config:
        from localisation.core.config import Config

        config = Config.load(args.localisation_config)
        if config.stationary or config.anchor_enabled or config.mode not in ("relative", "full"):
            parser.error("Use a moving localisation configuration with anchoring disabled")
        if (route or args.drive_config or args.drive_adapter) and config.mode == "relative" and start_heading is None:
            parser.error("GPS routes / wheel fusion in relative mode require --start-bearing-deg")
        if drive_config:
            config = replace(config, wheel_enabled=True,
                             wheel_heading_offset_rad=start_heading if config.mode == "relative" else None,
                             wheel_stale_seconds=drive_config.feedback_timeout_s,
                             wheel_speed_std_m_s=drive_config.wheel_speed_std_m_s,
                             wheel_lateral_std_m_s=drive_config.lateral_speed_std_m_s)
        elif args.drive_adapter:
            config = replace(config, wheel_enabled=True,
                             wheel_heading_offset_rad=start_heading if config.mode == "relative" else None)

    import perception_main
    from autonav import AutoNav
    from vehicle import Vehicle, VehicleConfig

    vehicle_config = VehicleConfig(robot_radius_m=args.robot_radius_m,
                                   max_linear_m_s=args.max_linear_m_s, track_pose=False)
    mission = AutoNav(vehicle_config, route=route, start_heading_enu=start_heading,
                      arrival_radius_m=args.arrival_radius_m, allow_gps_pivot=args.allow_gps_pivot,
                      gps_handoff_distance_m=args.gps_handoff_distance_m,
                      reacquire_extension_m=args.reacquire_extension_m)

    with ExitStack() as stack:
        hub = manager = logger = None
        sensors_started = False
        if config is not None:
            from localisation.core.logging import LiveLogger
            from localisation.core.manager import Manager
            from localisation.core.serial_io import SerialHub

            hub, manager = SerialHub(config), Manager(config)
            stack.callback(hub.close)
            if args.localisation_log:
                logger = stack.enter_context(LiveLogger(args.localisation_log, config))

        adapter = None
        if drive_config:
            from hardware.serial_drive import SerialDrive
            adapter = SerialDrive(drive_config)
            stack.callback(adapter.close)
        elif args.drive_adapter:
            module, factory = args.drive_adapter.split(":", 1)
            adapter = getattr(import_module(module), factory)()
            stack.callback(adapter.close)
        if adapter is not None and not all(callable(getattr(adapter, name, None))
                                            for name in ("health", "set_feedback_callback")):
            raise TypeError("Live adapters must provide health() and set_feedback_callback() for encoders")
        vehicle = Vehicle(vehicle_config, send_twist=adapter.send if adapter else None)
        stack.callback(vehicle.stop, "shutdown")
        vehicle.stop("startup")
        armed = adapter is None
        print("[IGVC] Dry run" if adapter is None else "[IGVC] Disarmed. Press s to start, x to disarm.")
        if hub is not None:
            print("[IGVC] Hold still while GPS and IMU initialise.")

        def on_invalid_frame(reason):
            nonlocal armed
            armed = adapter is None
            vehicle.stop(reason)

        def on_key(key):
            nonlocal armed
            if key == ord("s") and adapter is not None:
                armed, reason = adapter.health()
                if not armed:
                    print(f"[DRIVE] Cannot arm: {reason}")
            elif key in (ord("x"), ord("q")):
                armed = False
                vehicle.stop("disarmed")

        def on_frame(lane_path, lane_planner, lane_mask, hazards, hfov, received_at):
            nonlocal sensors_started
            state = origin = None
            if hub is not None:
                if not sensors_started:
                    hub.start()
                    if adapter is not None:
                        adapter.set_feedback_callback(hub.publish_encoder)
                    sensors_started = True
                state = localization_snapshot(hub, manager, logger)
                origin = manager.origin.origin
            if time.monotonic() - received_at > 0.25:
                on_invalid_frame("stale camera frame")
                return lane_path, "STOPPED: STALE FRAME"
            if hub is not None and (not state.ready or hub.stop.is_set()):
                on_invalid_frame("localisation not ready")
                return lane_path, "WAITING FOR GPS/IMU/ENCODERS"
            if adapter is not None:
                healthy, reason = adapter.health()
                if not healthy:
                    on_invalid_frame(reason)
                    return lane_path, f"STOPPED: {reason}"
            if not armed:
                vehicle.stop("disarmed")
                return lane_path, "DISARMED"
            path, status, command = mission.step(
                lane_path, lane_planner, lane_mask, hazards, hfov, state, origin
            )
            if time.monotonic() - received_at > 0.25:
                on_invalid_frame("stale plan")
                return path, "STOPPED: STALE PLAN"
            vehicle.drive(command.linear_m_s, command.angular_rad_s)
            prefix = "DRY | " if adapter is None else ""
            return path, f"{prefix}{status} v={command.linear_m_s:.2f} w={command.angular_rad_s:+.2f}"

        camera_args = ["--robot-radius-m", str(args.robot_radius_m)]
        for option in ("height", "tilt"):
            value = getattr(args, option)
            if value is not None:
                camera_args.extend([f"--{option}", str(value)])
        if args.calibrate:
            camera_args.append("--calibrate")
        for option in ("lane_model", "lane_config"):
            if getattr(args, option) is not None:
                camera_args.extend(["--" + option.replace("_", "-"), str(getattr(args, option))])
        perception_main.main(camera_args, on_frame=on_frame,
                             on_invalid_frame=on_invalid_frame, on_key=on_key)


if __name__ == "__main__":
    main()
