"""IMU-compensated ground-plane ray projection (Paper Eq. 1) for metric target range."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from scuttle.config import SCUTTLE_CONFIG, ScuttleConfig


# Maps OpenCV camera frame (+X right, +Y down, +Z forward) to body frame (+X fwd, +Y left, +Z up)
R_BODY_CAM_DEFAULT = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=float,
)


def _rotation_xy(roll_rad: float, pitch_rad: float) -> np.ndarray:
    """Body-to-world rotation matrix R_x(roll) @ R_y(pitch)."""
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=float)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=float)
    return rx @ ry


class IMUComplementaryFilter:
    """Complementary filter (alpha = 0.98) fusing MPU-6050 accel & gyro for roll/pitch."""

    def __init__(self, alpha: float = 0.98) -> None:
        self.alpha = alpha
        self.roll_rad = 0.0
        self.pitch_rad = 0.0
        self._initialized = False

    def reset(self) -> None:
        self.roll_rad = 0.0
        self.pitch_rad = 0.0
        self._initialized = False

    def update(self, accel_m_s2: np.ndarray, gyro_rad_s: np.ndarray, dt: float) -> Tuple[float, float]:
        ax, ay, az = float(accel_m_s2[0]), float(accel_m_s2[1]), float(accel_m_s2[2])
        gx, gy, _ = float(gyro_rad_s[0]), float(gyro_rad_s[1]), float(gyro_rad_s[2])

        # Tilt angles from gravity reaction vector in body frame
        accel_roll = math.atan2(ay, math.sqrt(ax * ax + az * az) + 1e-9)
        accel_pitch = math.atan2(-ax, math.sqrt(ay * ay + az * az) + 1e-9)

        if not self._initialized:
            self.roll_rad = accel_roll
            self.pitch_rad = accel_pitch
            self._initialized = True
        else:
            self.roll_rad = self.alpha * (self.roll_rad + gx * dt) + (1.0 - self.alpha) * accel_roll
            self.pitch_rad = self.alpha * (self.pitch_rad + gy * dt) + (1.0 - self.alpha) * accel_pitch

        return self.roll_rad, self.pitch_rad


@dataclass(frozen=True)
class GroundProjection:
    """Metric 3D ground intersection point of a bounding-box bottom-centre pixel."""

    x_forward_m: float
    y_lateral_m: float
    distance_m: float
    bearing_label: str  # "left", "center", "right"
    valid: bool


def project_pixel_to_ground(
    u_px: float,
    v_px: float,
    K: np.ndarray,
    camera_height_m: float = SCUTTLE_CONFIG.camera.eye_height_standing_m,
    roll_rad: float = 0.0,
    pitch_rad: float = 0.0,
    R_bc: np.ndarray = R_BODY_CAM_DEFAULT,
    t_bc: Optional[Tuple[float, float, float]] = None,
    cfg: ScuttleConfig = SCUTTLE_CONFIG,
) -> GroundProjection:
    """Intersect ray through pixel (u, v) with IMU-tilted ground plane (Paper Eq. 1).

    n = R(roll, pitch)^T [0, 0, 1]^T
    d_b = R_bc K^{-1} [u, v, 1]^T
    s = -h / (n . d_b)
    P_b = s * d_b + t_bc
    """
    if t_bc is None:
        t_bc_arr = np.array([cfg.camera.torso_x_m, cfg.camera.torso_y_offset_m, 0.0], dtype=float)
    else:
        t_bc_arr = np.asarray(t_bc, dtype=float)

    p_hom = np.array([float(u_px), float(v_px), 1.0], dtype=float)
    d_cam = np.linalg.solve(K, p_hom)
    d_b = R_bc @ d_cam

    # Ground normal expressed in body frame
    n = _rotation_xy(roll_rad, pitch_rad).T @ np.array([0.0, 0.0, 1.0], dtype=float)
    denom = float(np.dot(n, d_b))
    if denom >= -1e-4:
        return GroundProjection(0.0, 0.0, float("inf"), "ahead", False)

    s = -float(camera_height_m) / denom
    if s <= 0.0 or s > 15.0:
        return GroundProjection(0.0, 0.0, float("inf"), "ahead", False)

    p_b = s * d_b + t_bc_arr
    x_fwd = float(p_b[0])
    y_lat = float(p_b[1])
    dist = math.hypot(x_fwd, y_lat)
    angle_deg = math.degrees(math.atan2(y_lat, max(x_fwd, 1e-4)))

    if angle_deg > 10.0:
        bearing = "left"
    elif angle_deg < -10.0:
        bearing = "right"
    else:
        bearing = "center"

    return GroundProjection(
        x_forward_m=x_fwd,
        y_lateral_m=y_lat,
        distance_m=dist,
        bearing_label=bearing,
        valid=True,
    )
