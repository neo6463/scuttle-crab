"""Simulation-backed implementations of the SCUTTLE hardware interfaces."""

from __future__ import annotations

from typing import Dict

import numpy as np

from scuttle.config import LEG_NAMES, SCUTTLE_CONFIG, ScuttleConfig
from scuttle.hardware.interfaces import (
    IMUReading,
    JointCommand,
    OLEDDisplayInterface,
    StereoFrame,
    ToFReading,
)
from scuttle.simulation.env import ScuttleSimEnv


class SimStereoCamera:
    """Adapter exposing MuJoCo dual OV9281 cameras via `StereoCameraInterface`."""

    def __init__(self, env: ScuttleSimEnv, width: int = 640, height: int = 480) -> None:
        self.env = env
        self.width = width
        self.height = height

    def read_stereo(self) -> StereoFrame:
        left, right, _, _ = self.env.render_stereo(width=self.width, height=self.height, depth=False)
        return StereoFrame(timestamp_s=float(self.env.data.time), left_rgb=left, right_rgb=right)

    def close(self) -> None:
        pass


class SimToFArray:
    """Adapter exposing MuJoCo Layout B 3x VL53L1X rangefinders via `ToFArrayInterface`."""

    def __init__(self, env: ScuttleSimEnv) -> None:
        self.env = env

    def read_distances(self) -> ToFReading:
        st = self.env.get_state()
        return ToFReading(
            timestamp_s=st.time_s,
            distances_m={
                "left": st.tof_distances_m.get("tof_left", float("inf")),
                "right": st.tof_distances_m.get("tof_right", float("inf")),
                "rear": st.tof_distances_m.get("tof_rear", float("inf")),
            },
        )


class SimIMU:
    """Adapter exposing MuJoCo MPU-6050 accel/gyro via `IMUInterface`."""

    def __init__(self, env: ScuttleSimEnv) -> None:
        self.env = env

    def read_imu(self) -> IMUReading:
        st = self.env.get_state()
        return IMUReading(
            timestamp_s=st.time_s,
            accel_m_s2=st.imu_accel_m_s2,
            gyro_rad_s=st.imu_gyro_rad_s,
        )


class SimServoBus:
    """Adapter enforcing MG90S software limits and 500 ms watchdog on MuJoCo actuators."""

    def __init__(self, env: ScuttleSimEnv, cfg: ScuttleConfig = SCUTTLE_CONFIG) -> None:
        self.env = env
        self.cfg = cfg
        self._last_cmd_s: float = 0.0
        self.estopped: bool = False

    def send_joints(self, cmd: JointCommand) -> None:
        if self.estopped:
            return
        self._last_cmd_s = cmd.timestamp_s
        arr = np.zeros(len(LEG_NAMES) * 2, dtype=float)
        for idx, leg in enumerate(LEG_NAMES):
            yaw, lift = cmd.targets_rad.get(leg, (0.0, 0.0))
            arr[2 * idx], arr[2 * idx + 1] = self.cfg.clamp_joint_rad(leg, yaw, lift)
        self.env.data.ctrl[:] = arr

    def check_watchdog(self, now_s: float) -> bool:
        timed_out = (now_s - self._last_cmd_s) > self.cfg.watchdog_timeout_s
        if timed_out:
            self.estop()
        return not timed_out

    def estop(self) -> None:
        self.estopped = True
        self.env.data.ctrl[:] = 0.0


class SimOLEDDisplay(OLEDDisplayInterface):
    """In-memory mock OLED recording expression transitions during simulation runs."""

    VALID_STATES = ("idle", "curious", "happy", "working", "sleepy", "oops")

    def __init__(self) -> None:
        self.current_state: str = "idle"
        self.current_subtitle: str = ""
        self.history: list[tuple[str, str]] = []

    def set_expression(self, state: str, subtitle: str = "") -> None:
        if state not in self.VALID_STATES:
            raise ValueError(f"Unsupported OLED expression: {state}")
        self.current_state = state
        self.current_subtitle = subtitle
        self.history.append((state, subtitle))
