# IGVC AutoNav on ROS 2 Humble

This workspace builds the ROS 2 AutoNav stack for a two-wheel differential-drive robot with a caster, a monocular RGB camera, IMU, GPS, and an Arduino motor bridge. It follows the Navigation main-branch design and uses the supplied lane model. Wheel encoders are not fused. The mission uses live local observations and organizer waypoints.

## ROS 2 components

| Component | Interface |
|---|---|
| Hardware drivers | Publish /camera/image_raw, /camera/camera_info, /imu/data, and /gps/fix. |
| Sensor gate | Validates time, sensor frames, orientation, and covariance before relaying /igvc/imu and /igvc/gps. |
| Perception node | Runs the lane model with OpenCV DNN. Projects boundaries, marks non-floor pixels and white pothole markings, and computes metric visual odometry from the ground image. Publishes the live camera costmap, /igvc/visual_odom, and odom → base_link. |
| robot_localization | Fuses IMU yaw and yaw rate with projected GPS position. The global EKF owns map → odom. Visual odometry independently supplies odom → base_link. |
| AutoNav node | Handles judge start, marked lanes, GPS waypoints, reacquisition, and a configured finish. Plans forward paths with the measured chassis footprint, sends them to Nav2 FollowPath, and gates controller commands against the predicted braking envelope. |
| Drive node and Arduino | Convert velocity into differential PWM for a compatible PWM+DIR controller. The bridge uses CRC, acknowledgements, reconnect handling, a watchdog, a start button input, and a safety light output. The firmware ships with hardware output disabled. |

## Jetson commissioning, in order

A **pass** means you observed the stated result on your robot. Keep motor power isolated through the Nav2 check. Use one SSH terminal for each driver or launch and another for inspection. Stop each stage launch with Ctrl+C before moving on. Keep the sensor drivers running.

### 1. Identify the board and build

~~~bash
tr -d '\000' </proc/device-tree/model
uname -m
cat /etc/os-release
head -n 1 /etc/nv_tegra_release
~~~

The original Nano uses JetPack 4 and Ubuntu 18.04. Run Humble in a compatible container or a source-built environment. Orin Nano on JetPack 6 with Ubuntu 22.04 can use Humble ARM64 packages. Use the NVIDIA guide for your board. In a container, mount the workspace persistently, pass through the actual camera and serial devices, and start the drivers in that same environment for the first tests. [NVIDIA Jetson Linux R32](https://developer.nvidia.com/embedded/linux-tegra-r3276) · [Humble on original Nano](https://forums.developer.nvidia.com/t/ros2-and-ubuntu-22-on-jetso-nano-developer-kit/283847)

On Ubuntu 22.04, after configuring the ROS apt repository, install the build tools. The second install is for a USB UVC camera and a serial NMEA GPS. If rosdep has never been initialized, run sudo rosdep init once.

~~~bash
sudo apt update
sudo apt install ros-humble-ros-base python3-colcon-common-extensions python3-rosdep
sudo apt install ros-humble-usb-cam ros-humble-camera-calibration ros-humble-nmea-navsat-driver v4l-utils
cd ~/igvc_ros
source /opt/ros/humble/setup.bash
rosdep update
rosdep install --from-paths src --ignore-src -r -y --rosdistro humble
colcon build --symlink-install
source install/setup.bash
ros2 pkg executables igvc_vehicle
python3 -c "import cv2; print(cv2.__version__)"
~~~

**Pass.** The build succeeds and lists perception, imu_gate, autonav and drive_bridge. The ONNX model must load with the target OpenCV DNN during stage 5. Use OpenCV 4.6 or newer. In each new terminal, change to the workspace and source both setup files. Substitute the actual workspace path if you copied it elsewhere.

~~~bash
mkdir -p robot
cp -n src/igvc_vehicle/config/vehicle.example.yaml robot/vehicle.local.yaml
cp -n src/igvc_vehicle/config/mounts.example.json robot/mounts.local.json
cp -n src/igvc_vehicle/config/course.example.json robot/course.local.json
export IGVC_MODEL="$PWD/src/igvc_vehicle/igvc_vehicle/model/v2_best.onnx"
~~~

### 2. Measure the robot and check the URDF

Use the midpoint of the driven axle as base_link. Positive X is forward, Y left and Z up. In mounts.local.json enter the measured position in metres and roll, pitch and yaw in radians for the IMU, GNSS antenna, camera optical centre, wheel centres and caster. For a level forward-facing camera optical frame, the RPY is approximately [-1.571, 0, -1.571]. Account for the camera's actual angle. Set measured to true after checking the offsets. The launch generates a fixed-link URDF and publishes its TF. In vehicle.local.yaml measure front_m, rear_m and half_width_m from the axle centre to the outer edges, including the caster sweep. Measure track_width_m between the driven wheel centre lines.

~~~bash
# Terminal 1
ros2 launch igvc_vehicle description.launch.py mounts:="$PWD/robot/mounts.local.json"
# Terminal 2, Ctrl+C after each read
ros2 run tf2_ros tf2_echo base_link imu_link
ros2 run tf2_ros tf2_echo base_link gps_link
ros2 run tf2_ros tf2_echo base_link camera_optical_frame
~~~

**Pass.** TF reports the measured translation and rotation for each sensor frame. Stop the description launch before full bringup, which starts its own publisher.

### 3. Test camera, IMU and GPS drivers

~~~bash
ls -l /dev/serial/by-id /dev/video* /dev/v4l/by-id
v4l2-ctl --list-devices
~~~

Use stable device links when available. If permissions fail, inspect the device group with ls -l and add your account to that group before signing in again. On Ubuntu, serial devices usually use dialout.

**Camera.** For USB UVC, use the example below with a supported resolution and pixel format. For CSI, use the driver for your Jetson and camera and remap its topics to the same names. In a second terminal, check the image rate and run the checkerboard calibrator. Replace 8x6 and 0.025 with the actual inner corner count and square size in metres.

~~~bash
read -r -p 'Camera device path: ' IGVC_CAMERA
ros2 run usb_cam usb_cam_node_exe --ros-args -p video_device:="$IGVC_CAMERA" -p camera_name:=igvc_front -p frame_id:=camera_optical_frame -p image_width:=640 -p image_height:=480 -r image_raw:=/camera/image_raw -r camera_info:=/camera/camera_info
~~~

~~~bash
ros2 topic hz /camera/image_raw
ros2 run camera_calibration cameracalibrator --size 8x6 --square 0.025 --no-service-check --ros-args -r image:=/camera/image_raw -r camera:=/camera
tar -xOf /tmp/calibrationdata.tar.gz ost.yaml > robot/camera_intrinsics.local.yaml
~~~

Use the calibrator's Calibrate and Save buttons before extracting the YAML. Restart usb_cam with the same resolution and add the calibration URL as shown below. The camera name in the calibration YAML should match igvc_front.

~~~bash
ros2 run usb_cam usb_cam_node_exe --ros-args -p video_device:="$IGVC_CAMERA" -p camera_name:=igvc_front -p frame_id:=camera_optical_frame -p image_width:=640 -p image_height:=480 -p camera_info_url:="file://$PWD/robot/camera_intrinsics.local.yaml" -r image_raw:=/camera/image_raw -r camera_info:=/camera/camera_info
~~~

~~~bash
ros2 topic echo /camera/camera_info --once --qos-reliability best_effort
~~~

**Camera pass.** The image is stable and CameraInfo shows measured nonzero focal lengths, the same resolution and camera_optical_frame. [ROS USB camera driver](https://index.ros.org/r/usb_cam/)

**IMU.** Identify the model printed on the board and use its ROS 2 driver with the correct bus and settings. Remap its fused sensor_msgs/Imu output to /imu/data and configure its frame as imu_link. The exact driver launch depends on the hardware. Check that it publishes angular velocity in rad/s, an ENU orientation quaternion and usable covariances. With the robot stationary, compare known east and north headings with motors powered and the vehicle secured. ENU yaw after applying the mount should be approximately 0 east and +π/2 north. A six-axis IMU needs an external heading or a measured initial-heading adapter. Set earth_referenced_enu_verified to true only after the heading check.

~~~bash
ros2 topic info /imu/data -v
ros2 topic echo /imu/data --once --qos-reliability best_effort
ros2 topic hz /imu/data
~~~

**GPS.** For serial NMEA with GGA/GST, use the example below. For a binary receiver use its driver and remap its NavSatFix output. Take the antenna outside with a clear view of the sky.

~~~bash
read -r -p 'GPS serial device path: ' IGVC_GPS
read -r -p 'GPS baud rate: ' IGVC_GPS_BAUD
ros2 run nmea_navsat_driver nmea_serial_driver --ros-args -p port:="$IGVC_GPS" -p baud:="$IGVC_GPS_BAUD" -p frame_id:=gps_link -r fix:=/gps/fix
~~~

~~~bash
ros2 topic echo /gps/fix --once --qos-reliability best_effort
ros2 topic hz /gps/fix
~~~

**IMU/GPS pass.** The IMU follows known headings. GPS reports a valid fix, finite altitude, nonzero horizontal covariance and the expected location. Prefer GPS above 1 Hz to stay within the 0.90 s freshness limit. Verify current timestamps. [ROS 2 NMEA driver](https://index.ros.org/p/nmea_navsat_driver/)

### 4. Verify the sensor gate and project pixels onto the ground

~~~bash
# Terminal 1
ros2 run igvc_vehicle imu_gate --ros-args --params-file "$PWD/robot/vehicle.local.yaml"
# Terminal 2
ros2 topic echo /igvc/imu --once
ros2 topic echo /igvc/gps --once
~~~

**Sensor gate pass.** Both gated topics publish. If only the raw topics publish, inspect the ENU flag, frame IDs, timestamps and covariance. Stop the gate before launching perception.

Set a measured ground grid under the mounted camera. Save a full-size raw frame and read pixel positions in an image viewer using the top-left of the image as the origin. Record at least eight raw pixel pairs [u, v] and corresponding ground pairs [forward_m, left_m] from the axle centre. Spread them from near to far. Reserve the last two for independent checks. Take clear-asphalt reference images in expected lighting. Copy the measurements template, then fill intrinsics with the nine camera_matrix values in row order and distortion with the distortion_coefficients values. Enter the matching pixel and ground points and the floor samples. Each floor sample includes image, relative to the JSON file, and roi_xyxy [left, top, right, bottom].

~~~bash
cp -n src/igvc_vehicle/config/measurements.example.json robot/measurements.local.json
# Fill the copied template before running this command.
python3 tools/calibrate_camera.py robot/measurements.local.json robot/camera.local.json
~~~

**Calibration pass.** Maximum projection error is at most 0.10 m and camera.local.json starts with validated_for_motion false.

### 5. Check perception with drive disconnected

~~~bash
ros2 launch igvc_vehicle perception_bench.launch.py vehicle_config:="$PWD/robot/vehicle.local.yaml" camera_config:="$PWD/robot/camera.local.json" model:="$IGVC_MODEL"
~~~

~~~bash
ros2 topic echo /igvc/perception_status
ros2 topic hz /igvc/ground_preview
ros2 topic hz /igvc/visual_odom
~~~

The bench launch assumes the IMU is level with the chassis. For an angled mount use stage:=localization from the next section with validated_for_motion false. View the ground preview as a Map in RViz with base_link as its fixed frame. Place obstacles at measured distances and push the unpowered robot a measured distance. Test asphalt-coloured and white barrels, painted circles, glare, shadows, wet ground and ramps.

**Pass.** Lane and obstacle placement agree with your measurements, odometry follows the push in the correct direction, and output arrives within freshness limits on the Jetson. The monocular detector infers clearance from ground appearance and planar geometry, so range and ground visibility need a physical check. Set validated_for_motion to true only after this passes in the intended conditions. Stop the stage.

### 6. Check localization and then Nav2

~~~bash
ros2 launch igvc_vehicle vehicle.launch.py stage:=localization vehicle_config:="$PWD/robot/vehicle.local.yaml" camera_config:="$PWD/robot/camera.local.json" mounts:="$PWD/robot/mounts.local.json" model:="$IGVC_MODEL"
~~~

~~~bash
ros2 topic echo /igvc/projected_gps --once
ros2 topic echo /igvc/global_odom --once
ros2 run tf2_ros tf2_echo map base_link
~~~

**Localization pass.** Both odometry topics publish, and map → odom → base_link stays connected as you push and turn the robot. Check that position and covariance are sensible. Stop this stage.

~~~bash
ros2 launch igvc_vehicle vehicle.launch.py stage:=navigation vehicle_config:="$PWD/robot/vehicle.local.yaml" camera_config:="$PWD/robot/camera.local.json" mounts:="$PWD/robot/mounts.local.json" model:="$IGVC_MODEL"
~~~

~~~bash
ros2 lifecycle get /controller_server
ros2 action info /follow_path
ros2 topic hz /igvc/camera_costmap
~~~

**Nav2 pass.** The controller is active, /follow_path has a server, and the costmap updates. This stage starts the controller with the drive disconnected from ROS commands. Stop it before bridge testing.

### 7. Check the Arduino with driven wheels raised and secured

The example sketch targets a PWM+DIR controller with active-high enable. Verify the actual driver truth table, voltage, motor directions and stop behaviour. With motor power isolated, use Arduino IDE to select the board and port, enter the correct pins and PWM cap, and upload firmware/drive_bridge/drive_bridge.ino. Set HARDWARE_CONFIGURED only after checking wiring. The independent E-stop circuit must interrupt drive even if the Arduino or Jetson fails.

In vehicle.local.yaml fill the bridge serial port, measured track width in both sections, maximum wheel speed and PWM cap. Obtain worst-case reaction_s and the weakest braking_m_s2 from a supervised low-speed test of the motor controller before attempting autonomy. These settings affect the stopping envelope.

~~~bash
ros2 run igvc_vehicle drive_bridge --ros-args --params-file "$PWD/robot/vehicle.local.yaml"
# Observer terminal
ros2 topic echo /igvc/drive_ready
ros2 topic echo /igvc/operator_start
~~~

**Bridge pass.** Drive readiness follows the E-stop sense state and a press from the released position produces one start event. Verify both independent E-stop paths and the drive inhibit after serial loss. The standalone check does not send motion. Stop the bridge before full launch.

### 8. Test the complete stack

Fill course.local.json with entry, two intermediate crossing points, exit and finish in travel order using [latitude, longitude]. The qualification template accepts a single actual test waypoint. Start with the driven wheels raised and the physical stop controls at hand.

~~~bash
ros2 launch igvc_vehicle vehicle.launch.py stage:=vehicle vehicle_config:="$PWD/robot/vehicle.local.yaml" camera_config:="$PWD/robot/camera.local.json" mounts:="$PWD/robot/mounts.local.json" course:="$PWD/robot/course.local.json" model:="$IGVC_MODEL"
~~~

~~~bash
ros2 topic echo /igvc/state
ros2 topic echo /igvc/gated_cmd
ros2 service call /igvc/stop std_srvs/srv/Trigger '{}'
~~~

Check zero command before the physical start input, expected command and wheel direction after it, and zero command after the software stop. Use the physical E-stop in an emergency. A start can be rejected on stands if the perception or localization checks are incomplete. Restart disarmed after a fault.

**Ground pass.** First confirm low-speed braking and lane and obstacle clearance in a supervised marked area. Then test the waypoint behind an obstacle and the complete lane–GPS–lane route in both directions. Test camera/GPS loss, Arduino reset and both E-stops. Measure stopping distance and speed with the competition payload and lighting. [2027 IGVC rules](https://gl-systems-technology.net/uploads/3/4/7/2/34727963/igvc_2027_rules_version_7_july_26.pdf)

## Verification

Run the offline suite with:

~~~text
python -m pytest
~~~

The Windows suite covers lane geometry, the ONNX model, visual odometry and tracking loss, route order and lane reacquisition, chassis clearance, braking, and the bridge protocol. The native C++ firmware test uses mocked GPIO and serial. The ROS runtime, Arduino board, braking, and Jetson performance require separate testing.

For vehicle commissioning, verify start and stop with the wheels raised, then measure stopping distances at low speed on a practice course. Test sensor loss and host/MCU restart before verifying speed and clearance. Rehearse the first 44 ft, the loaded course average, the waypoint behind an obstacle, lane-to-GPS-to-lane in both directions, and both independent E-stops. The rules include speed, payload, E-stop, and course requirements. [2027 IGVC rules](https://gl-systems-technology.net/uploads/3/4/7/2/34727963/igvc_2027_rules_version_7_july_26.pdf)

## Source provenance

- Navigation main baseline e1cd75dd07bbecea7a78fe3df9c30aacd6c8b49a. [Navigation](https://github.com/ADWAITHPK-bit/Navigation/tree/main)
- Lane model and tracker from ba0c6f341198ab5ab3198c60fc2c3d7ead2c3cad. The complete checkpoint is retained. The MobileNet constructor skips downloading ImageNet weights, since the complete checkpoint supplies them. The runtime retains the model input preprocessing and boundary tracker, uses a white lane colour rule, and drops held image boundaries. The source checkout has no license file. Confirm source and checkpoint redistribution rights before publishing the combined workspace. [Upstream lane detector](https://github.com/sahoopiyushkumar15-cloud/IGVC_lane_detector)
- Original checkpoint SHA256 4cf416c118b377151e21f5ee164acc5cf0282649417655e340cd84e0331cdea8. Exported ONNX SHA256 26924ed38c51753d1bb5b27314ffa18137bf57772742f0874763b012749d8eb2. The export script is tools/export_lane_model.py and uses PyTorch, torchvision, ONNX, and OpenCV.
