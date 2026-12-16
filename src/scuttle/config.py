"""Single source of truth for SCUTTLE v3 mechanical, actuator, and sensor geometry.

All dimensions are derived directly from the parametric CadQuery CAD pipeline
(`hardware/cad/body_v2.py`, `hardware/cad/parts_spider.py`, `hardware/cad/params.py`)
and verified against `hardware/analysis/v3/checks_v3.json`.

Units: SI (metres, kilograms, radians, seconds), with degree helpers where convenient.
Body frame `B`: +X forward, +Y left, +Z up.
In the CAD assembly frame, ground is at z_B = 0 and tray underside is z_B = 0.0936 m.
In the MuJoCo `torso` body frame, torso origin sits at tray underside (0, 0, 0.0936) m
relative to ground when standing at neutral pose.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_ASSETS_DIR = REPO_ROOT / "simulation" / "assets"
SIM_MESHES_DIR = SIM_ASSETS_DIR / "meshes"
SIM_SCENES_DIR = SIM_ASSETS_DIR / "scenes"

LEG_NAMES: Tuple[str, ...] = ("LF", "LM", "LR", "RF", "RM", "RR")
CORNER_LEGS: Tuple[str, ...] = ("LF", "LR", "RF", "RR")
MIDDLE_LEGS: Tuple[str, ...] = ("LM", "RM")


@dataclass(frozen=True)
class HipLayout:
    """Hip yaw-axis placement in body frame B (relative to tray underside)."""

    x_m: float
    y_m: float
    z_m: float
    yaw_deg: float

    @property
    def yaw_rad(self) -> float:
        return math.radians(self.yaw_deg)


@dataclass(frozen=True)
class ServoMG90SSpec:
    """TowerPro MG90S micro-servo datasheet specification at 6.0 V."""

    mass_kg: float = 0.0134
    stall_torque_nm: float = 2.2 * 9.80665 / 100.0  # 2.2 kgf·cm = 0.215746 N·m
    stall_torque_4v8_nm: float = 1.8 * 9.80665 / 100.0
    no_load_speed_rad_s: float = math.radians(60.0) / 0.08  # 0.08 s / 60 deg = 13.09 rad/s
    pulse_min_us: int = 500
    pulse_center_us: int = 1500
    pulse_max_us: int = 2500
    travel_deg: float = 180.0
    continuous_torque_frac: float = 0.40  # 40% ceiling from gait verification
    dynamic_torque_frac: float = 0.70  # 70% dynamic peak bound


@dataclass(frozen=True)
class StereoCameraSpec:
    """Dual global-shutter Arducam OV9281 stereo camera configuration."""

    width_px: int = 640
    height_px: int = 480
    fps: float = 15.0
    baseline_m: float = 0.052  # CAM_Y = ±26.0 mm
    eye_height_standing_m: float = 0.113  # Z_PL = 113.0 mm
    lens_front_x_m: float = 0.05922  # outline_x(26) + 3.0 mm proud
    hfov_deg: float = 75.0  # Arducam B0165 75-deg lens
    vfov_deg: float = 59.8  # vertical FOV matching 640x480 aspect & 75° HFOV
    # Torso-frame position (relative to tray underside z_B = 93.6 mm)
    torso_x_m: float = 0.05922
    torso_y_offset_m: float = 0.026
    torso_z_m: float = 0.113 - 0.0936  # +0.0194 m

    @property
    def fx_px(self) -> float:
        return (self.width_px / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)

    @property
    def fy_px(self) -> float:
        return (self.height_px / 2.0) / math.tan(math.radians(self.vfov_deg) / 2.0)

    @property
    def cx_px(self) -> float:
        return self.width_px / 2.0

    @property
    def cy_px(self) -> float:
        return self.height_px / 2.0


@dataclass(frozen=True)
class ToFSensorPose:
    """Single VL53L1X Time-of-Flight sensor pose in torso frame."""

    name: str
    pos_torso_m: Tuple[float, float, float]
    dir_torso: Tuple[float, float, float]
    tilt_up_deg: float = 8.0
    fov_deg: float = 27.0
    max_range_m: float = 4.0


@dataclass(frozen=True)
class ScuttleConfig:
    """Complete SCUTTLE v3 physical, kinematic, and perception configuration."""

    # Mechanical dimensions (from body_v2.py & parts_spider.py)
    total_mass_kg: float = 0.8322
    pod_mass_kg: float = 0.0898
    body_mass_kg: float = 0.2934  # 832.2 - 6*89.8 = 293.4 g (checks_v3 reports 293.3 g)
    standing_com_B_m: Tuple[float, float, float] = (0.0003, 0.0010, 0.0830)
    tray_underside_z_m: float = 0.0936
    pod_origin_z_m: float = 0.0575  # Z0 = 57.5 mm
    belly_clearance_m: float = 0.0454
    body_length_m: float = 0.1152
    body_width_m: float = 0.0960
    dome_top_z_m: float = 0.1345

    # Spider pod kinematics in Pod frame P / Lift frame L
    coxa_length_m: float = 0.0280  # pod.c = 28.0 mm
    lift_z_in_pod_m: float = 0.0090  # pod.z_L = 9.0 mm
    foot_in_lift_m: Tuple[float, float, float] = (0.0220, 0.0, -0.0665)
    knee_in_lift_m: Tuple[float, float, float] = (0.0440, 0.0, 0.0240)
    foot_radius_m: float = 0.0050

    # Joint limits (deg) — LM/RM restricted to ±45 deg per checks_v3.json
    corner_yaw_limits_deg: Tuple[float, float] = (-70.0, 70.0)
    middle_yaw_limits_deg: Tuple[float, float] = (-45.0, 45.0)
    lift_limits_deg: Tuple[float, float] = (-30.0, 68.0)

    # Hip layouts in body frame B relative to tray underside (0, 0, 0.0936)
    hip_z_in_torso_m: float = 0.0575 - 0.0936  # -0.0361 m
    hips: Dict[str, HipLayout] = field(
        default_factory=lambda: {
            "LF": HipLayout(0.054, 0.036, 0.0575 - 0.0936, 45.0),
            "LM": HipLayout(0.000, 0.044, 0.0575 - 0.0936, 90.0),
            "LR": HipLayout(-0.054, 0.036, 0.0575 - 0.0936, 135.0),
            "RF": HipLayout(0.054, -0.036, 0.0575 - 0.0936, -45.0),
            "RM": HipLayout(0.000, -0.044, 0.0575 - 0.0936, -90.0),
            "RR": HipLayout(-0.054, -0.036, 0.0575 - 0.0936, -135.0),
        }
    )

    servo: ServoMG90SSpec = field(default_factory=ServoMG90SSpec)
    camera: StereoCameraSpec = field(default_factory=StereoCameraSpec)

    # Layout B ToF sensors (rear + left + right, z_B = 103.5 mm -> +0.0099 m in torso, tilted 8° up)
    tof_sensors: Dict[str, ToFSensorPose] = field(
        default_factory=lambda: {
            "left": ToFSensorPose(
                name="tof_left",
                pos_torso_m=(0.0, 0.048, 0.1035 - 0.0936),
                dir_torso=(0.0, math.cos(math.radians(8.0)), math.sin(math.radians(8.0))),
            ),
            "right": ToFSensorPose(
                name="tof_right",
                pos_torso_m=(0.0, -0.048, 0.1035 - 0.0936),
                dir_torso=(0.0, -math.cos(math.radians(8.0)), math.sin(math.radians(8.0))),
            ),
            "rear": ToFSensorPose(
                name="tof_rear",
                pos_torso_m=(-0.0577, 0.0, 0.1035 - 0.0936),
                dir_torso=(-math.cos(math.radians(8.0)), 0.0, math.sin(math.radians(8.0))),
            ),
        }
    )

    # IMU position inside torso (MPU-6050 on tray center)
    imu_pos_torso_m: Tuple[float, float, float] = (0.0, 0.0, 0.006)
    watchdog_timeout_s: float = 0.500

    def yaw_limits_rad(self, leg: str) -> Tuple[float, float]:
        lo, hi = self.middle_yaw_limits_deg if leg in MIDDLE_LEGS else self.corner_yaw_limits_deg
        return math.radians(lo), math.radians(hi)

    def lift_limits_rad(self) -> Tuple[float, float]:
        lo, hi = self.lift_limits_deg
        return math.radians(lo), math.radians(hi)

    def clamp_joint_rad(self, leg: str, yaw_rad: float, lift_rad: float) -> Tuple[float, float]:
        y_lo, y_hi = self.yaw_limits_rad(leg)
        l_lo, l_hi = self.lift_limits_rad()
        return (
            min(max(yaw_rad, y_lo), y_hi),
            min(max(lift_rad, l_lo), l_hi),
        )


SCUTTLE_CONFIG = ScuttleConfig()
