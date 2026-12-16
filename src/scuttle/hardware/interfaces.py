"""Hardware abstraction protocols and telemetry dataclasses for SCUTTLE v3."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Protocol, Tuple, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class StereoFrame:
    timestamp_s: float
    left_rgb: np.ndarray  # uint8 HxWx3
    right_rgb: np.ndarray  # uint8 HxWx3


@dataclass(frozen=True)
class ToFReading:
    timestamp_s: float
    distances_m: Dict[str, float]  # keys: "left", "right", "rear"


@dataclass(frozen=True)
class IMUReading:
    timestamp_s: float
    accel_m_s2: np.ndarray  # (3,)
    gyro_rad_s: np.ndarray  # (3,)


@dataclass(frozen=True)
class JointCommand:
    timestamp_s: float
    targets_rad: Dict[str, Tuple[float, float]] = field(default_factory=dict)  # leg -> (yaw, lift)


@runtime_checkable
class StereoCameraInterface(Protocol):
    def read_stereo(self) -> StereoFrame: ...
    def close(self) -> None: ...


@runtime_checkable
class ToFArrayInterface(Protocol):
    def read_distances(self) -> ToFReading: ...


@runtime_checkable
class IMUInterface(Protocol):
    def read_imu(self) -> IMUReading: ...


@runtime_checkable
class ServoBusInterface(Protocol):
    def send_joints(self, cmd: JointCommand) -> None: ...
    def check_watchdog(self, now_s: float) -> bool: ...
    def estop(self) -> None: ...


@runtime_checkable
class OLEDDisplayInterface(Protocol):
    def set_expression(self, state: str, subtitle: str = "") -> None: ...
