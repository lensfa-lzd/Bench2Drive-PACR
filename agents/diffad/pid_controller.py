"""Steering and speed control for DiffAD's six predicted local waypoints."""
from collections import deque
import math

import numpy as np


class _PID:
    def __init__(self, kp, ki, kd):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.errors = deque([0.0] * 40, maxlen=40)

    def update(self, error):
        delta = error - self.errors[-1]
        self.errors.append(error)
        return self.kp * error + self.ki * (sum(self.errors) / len(self.errors)) + self.kd * delta


def _bearing(point):
    # DiffAD local coordinates use right, forward. Preserve the reference
    # bearing range for predictions behind the ego.
    return 1.0 - np.arctan2(point[1], point[0]) * (2.0 / math.pi)


class PIDController:
    def __init__(self):
        self.lateral = _PID(1.0, 0.75, 0.3)
        self.longitudinal = _PID(5.0, 0.5, 1.0)

    def control(self, plan, speed, target, dt):
        segments = np.diff(plan, axis=0)
        desired_speed = np.linalg.norm(segments, axis=1).mean(dtype=np.float64) / dt
        midpoints = (plan[1:] + plan[:-1]) * 0.5
        aim_index = np.argmin(np.abs(np.linalg.norm(midpoints, axis=1) - 4.0))
        angle = _bearing(plan[aim_index])
        target_angle = _bearing(target)
        if (abs(angle) - abs(target_angle) >= math.pi / 4 or
                (target[1] < 10 and abs(target_angle - _bearing(segments[-1])) > 0.3)):
            angle = target_angle
        steer = np.clip(self.lateral.update(angle), -1.0, 1.0)
        brake = desired_speed < 0.4 or speed > 1.1 * desired_speed
        speed_error = np.clip(desired_speed - speed, 0, 0.25)
        throttle = np.clip(self.longitudinal.update(speed_error), 0, 0.75)
        return float(steer), float(0 if brake else throttle), float(brake)
