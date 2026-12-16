"""Modular hardware abstraction layer (simulation adapters & Raspberry Pi 5 drivers)."""

from scuttle.hardware.interfaces import (
    IMUInterface,
    IMUReading,
    JointCommand,
    OLEDDisplayInterface,
    ServoBusInterface,
    StereoCameraInterface,
    StereoFrame,
    ToFArrayInterface,
    ToFReading,
)
from scuttle.hardware.pi5_drivers import (
    HARDWARE_STATUS,
    Pi5MPU6050IMU,
    Pi5OV9281StereoCamera,
    Pi5SH1106OLED,
    Pi5ServoController,
    Pi5VL53L1XArray,
    rad_to_mg90s_pulse_us,
)
from scuttle.hardware.sim_adapters import (
    SimIMU,
    SimOLEDDisplay,
    SimServoBus,
    SimStereoCamera,
    SimToFArray,
)

__all__ = [
    "HARDWARE_STATUS",
    "IMUInterface",
    "IMUReading",
    "JointCommand",
    "OLEDDisplayInterface",
    "Pi5MPU6050IMU",
    "Pi5OV9281StereoCamera",
    "Pi5SH1106OLED",
    "Pi5ServoController",
    "Pi5VL53L1XArray",
    "ServoBusInterface",
    "SimIMU",
    "SimOLEDDisplay",
    "SimServoBus",
    "SimStereoCamera",
    "SimToFArray",
    "StereoCameraInterface",
    "StereoFrame",
    "ToFArrayInterface",
    "ToFReading",
    "rad_to_mg90s_pulse_us",
]
