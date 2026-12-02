"""Convert native CARLA sensor readings to the DiffAD FM input convention."""
import math

import cv2
import numpy as np


# The model was evaluated using this fixed six-view rig and virtual lidar.
# CARLA can mount the physical sensors on different vehicle profiles.
CAMERAS = (
    # ID, longitudinal and lateral offset (m), yaw and horizontal FOV (deg)
    ("CAM_FRONT",        0.80,  0.00,    0.0,  70),
    ("CAM_FRONT_LEFT",   0.27, -0.55,  -55.0,  70),
    ("CAM_FRONT_RIGHT",  0.27,  0.55,   55.0,  70),
    ("CAM_BACK",        -2.00,  0.00,  180.0, 110),
    ("CAM_BACK_LEFT",   -0.32, -0.55, -110.0,  70),
    ("CAM_BACK_RIGHT",  -0.32,  0.55,  110.0,  70),
)
WIDTH, HEIGHT = 1600, 900
CAMERA_Z = 1.60
LIDAR_TO_EGO = np.array([[0, 1, 0, -0.39], [-1, 0, 0, 0],
                         [0, 0, 1, 1.84], [0, 0, 0, 1]])
CHANNEL_MEAN = np.array([103.530, 116.280, 123.675], dtype=np.float32)


def sensor_specs():
    specs = [
        dict(type="sensor.camera.rgb", id=name, x=x, y=y, z=CAMERA_Z,
             pitch=0.0, yaw=yaw, roll=0.0, fov=fov, width=WIDTH, height=HEIGHT)
        for name, x, y, yaw, fov in CAMERAS
    ]
    for name, kind, interval in (("IMU", "imu", 0.05), ("GPS", "gnss", 0.01)):
        specs.append(dict(type="sensor.other." + kind, id=name, sensor_tick=interval,
                          x=-1.4, y=0.0, z=0.0, pitch=0.0, roll=0.0, yaw=0.0))
    specs.append(dict(type="sensor.speedometer", id="SPEED", reading_frequency=20))
    return specs


def projection_matrices():
    matrices = {}
    for name, x, y, yaw, fov in CAMERAS:
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        dx = LIDAR_TO_EGO[0, 3] - x
        dy = -y
        # Lidar coordinates are right, forward, up. Camera coordinates are
        # right, down, forward. CARLA sensor positions use forward, right, up.
        extrinsic = np.array([
            [c, -s, 0, -s * dx + c * dy],
            [0, 0, -1, CAMERA_Z - LIDAR_TO_EGO[2, 3]],
            [s, c, 0, c * dx + s * dy],
            [0, 0, 0, 1],
        ])
        focal = WIDTH / (2 * math.tan(math.radians(fov) / 2))
        intrinsic = np.array([[focal, 0, WIDTH / 2, 0], [0, focal, HEIGHT / 2, 0],
                              [0, 0, 1, 0], [0, 0, 0, 1]])
        matrices[name.lower()] = intrinsic @ extrinsic
    return matrices


def camera_image(bgra):
    """Apply the evaluation JPEG round trip, normalize and return padded CHW."""
    rgb = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2RGB)
    ok, buffer = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 20])
    if not ok:
        raise ValueError("OpenCV could not encode the RGB camera frame")
    decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    height, width = decoded.shape[:2]
    padded = np.zeros((3, (height + 31) // 32 * 32, (width + 31) // 32 * 32), dtype=np.float32)
    padded[:, :height, :width] = (decoded.astype(np.float32) - CHANNEL_MEAN).transpose(2, 0, 1)
    return padded


def motion_inputs(position, waypoint, command, imu, past_steer):
    """Return ego features, command, lidar-to-global pose and local PID target."""
    heading = float(imu[-1])
    if math.isnan(heading):
        heading = 0.0
        imu = np.zeros_like(imu)
    x, y = position
    ego = np.array([x, -y, imu[0], -imu[1], -imu[5], 4.89238167, 1.83671331,
                    math.hypot(x, y), past_steer], dtype=np.float64)
    command_id = int(command)
    one_hot = np.zeros(6)
    one_hot[(4 if command_id < 0 else command_id) - 1] = 1
    ego_yaw = math.pi / 2 - heading
    c, s = math.cos(ego_yaw), math.sin(ego_yaw)
    ego_pose = np.array([[c, -s, 0, x], [s, c, 0, -y], [0, 0, 1, 0], [0, 0, 0, 1]])
    c, s = math.cos(heading), math.sin(heading)
    dx, dy = np.subtract(waypoint, position)
    target = np.array([c * dx + s * dy, s * dx - c * dy])
    return ego, one_hot, ego_pose @ LIDAR_TO_EGO, target
