"""Raspberry Pi 5 hardware-ready driver stubs & safety layer for SCUTTLE v3.

NOTE: Physical electronics integration is pending Snapmaker U1 3D printing and
controller board selection (Pololu Mini Maestro 12-ch / PCA9685). All drivers
enforce SCUTTLE v3 safety limits (LM/RM ±45 deg yaw, 500 ms watchdog, 500-2500 us
MG90S pulse bounds) and use lazy hardware library imports so the package can be
imported and tested off-target on x86_64 workstations and Google Colab.
"""

from __future__ import annotations

import math
import time
from typing import Dict, Optional

from scuttle.config import LEG_NAMES, SCUTTLE_CONFIG, ScuttleConfig
from scuttle.hardware.interfaces import IMUReading, JointCommand, StereoFrame, ToFReading

HARDWARE_STATUS = "PENDING_PHYSICAL_ASSEMBLY"


def rad_to_mg90s_pulse_us(angle_rad: float, cfg: ScuttleConfig = SCUTTLE_CONFIG) -> int:
    """Convert joint angle (radians, 0 = neutral) to MG90S PWM pulse width (500-2500 us)."""
    deg = math.degrees(angle_rad)
    half_travel = cfg.servo.travel_deg / 2.0
    clamped_deg = min(max(deg, -half_travel), half_travel)
    span_us = cfg.servo.pulse_max_us - cfg.servo.pulse_min_us
    pulse = cfg.servo.pulse_center_us + (clamped_deg / cfg.servo.travel_deg) * span_us
    return int(round(min(max(pulse, cfg.servo.pulse_min_us), cfg.servo.pulse_max_us)))


class Pi5OV9281StereoCamera:
    """Dual global-shutter OV9281 CSI camera driver using Picamera2 / OpenCV V4L2."""

    def __init__(self, left_idx: int = 0, right_idx: int = 1, width: int = 640, height: int = 480) -> None:
        self.left_idx = left_idx
        self.right_idx = right_idx
        self.width = width
        self.height = height
        self._caps = None

    def open(self) -> None:
        import cv2

        cap_l = cv2.VideoCapture(self.left_idx)
        cap_r = cv2.VideoCapture(self.right_idx)
        for cap in (cap_l, cap_r):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if not (cap_l.isOpened() and cap_r.isOpened()):
            cap_l.release()
            cap_r.release()
            raise RuntimeError("Failed to open dual OV9281 camera devices on Raspberry Pi 5.")
        self._caps = (cap_l, cap_r)

    def read_stereo(self) -> StereoFrame:
        import cv2

        if self._caps is None:
            self.open()
        cap_l, cap_r = self._caps
        ok_l, bgr_l = cap_l.read()
        ok_r, bgr_r = cap_r.read()
        if not (ok_l and ok_r):
            raise RuntimeError("Failed to capture synchronized OV9281 stereo frame.")
        return StereoFrame(
            timestamp_s=time.monotonic(),
            left_rgb=cv2.cvtColor(bgr_l, cv2.COLOR_BGR2RGB),
            right_rgb=cv2.cvtColor(bgr_r, cv2.COLOR_BGR2RGB),
        )

    def close(self) -> None:
        if self._caps is not None:
            self._caps[0].release()
            self._caps[1].release()
            self._caps = None


class Pi5VL53L1XArray:
    """I2C driver for 3x VL53L1X Layout B sensors (left, right, rear via XSHUT/TCA9548A)."""

    DEFAULT_I2C_ADDRS: Dict[str, int] = {"left": 0x30, "right": 0x31, "rear": 0x32}

    def __init__(self, i2c_bus: int = 1, addresses: Optional[Dict[str, int]] = None) -> None:
        self.i2c_bus = i2c_bus
        self.addresses = addresses or dict(self.DEFAULT_I2C_ADDRS)
        self._sensors = None

    def _init_sensors(self) -> None:
        try:
            import board
            import busio
            import adafruit_vl53l1x
        except ImportError as exc:
            raise ImportError(
                "Pi5VL53L1XArray requires `adafruit-circuitpython-vl53l1x` on Raspberry Pi 5."
            ) from exc
        _ = (board, busio, adafruit_vl53l1x)
        raise NotImplementedError("Physical VL53L1X XSHUT address initialization awaits hardware assembly.")

    def read_distances(self) -> ToFReading:
        if self._sensors is None:
            self._init_sensors()
        return ToFReading(timestamp_s=time.monotonic(), distances_m={})


class Pi5MPU6050IMU:
    """100 Hz I2C MPU-6050 6-axis IMU reader on Raspberry Pi 5 (address 0x68)."""

    def __init__(self, i2c_bus: int = 1, address: int = 0x68) -> None:
        self.i2c_bus = i2c_bus
        self.address = address
        self._bus = None

    def _open(self) -> None:
        try:
            import smbus2
        except ImportError as exc:
            raise ImportError("Pi5MPU6050IMU requires `smbus2` (`pip install -e .[pi5]`).") from exc
        self._bus = smbus2.SMBus(self.i2c_bus)
        self._bus.write_byte_data(self.address, 0x6B, 0x00)  # wake MPU-6050

    def read_imu(self) -> IMUReading:
        import numpy as np

        if self._bus is None:
            self._open()
        raw = self._bus.read_i2c_block_data(self.address, 0x3B, 14)

        def _s16(hi: int, lo: int) -> int:
            v = (hi << 8) | lo
            return v - 65536 if v >= 32768 else v

        ax = _s16(raw[0], raw[1]) / 16384.0 * 9.80665
        ay = _s16(raw[2], raw[3]) / 16384.0 * 9.80665
        az = _s16(raw[4], raw[5]) / 16384.0 * 9.80665
        gx = math.radians(_s16(raw[8], raw[9]) / 131.0)
        gy = math.radians(_s16(raw[10], raw[11]) / 131.0)
        gz = math.radians(_s16(raw[12], raw[13]) / 131.0)
        return IMUReading(
            timestamp_s=time.monotonic(),
            accel_m_s2=np.array([ax, ay, az], dtype=float),
            gyro_rad_s=np.array([gx, gy, gz], dtype=float),
        )


class Pi5ServoController:
    """UART/I2C 12-channel MG90S servo bus with LM/RM ±45 deg clamp & 500 ms watchdog."""

    def __init__(
        self,
        port: str = "/dev/ttyAMA0",
        baudrate: int = 115200,
        cfg: ScuttleConfig = SCUTTLE_CONFIG,
        dry_run: bool = False,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.cfg = cfg
        self.dry_run = dry_run
        self._serial = None
        self._last_cmd_s: float = time.monotonic()
        self.estopped: bool = False
        self.last_pulses_us: Dict[int, int] = {}

    def _open_serial(self) -> None:
        if self.dry_run or self._serial is not None:
            return
        try:
            import serial
        except ImportError as exc:
            raise ImportError("Pi5ServoController requires `pyserial` (`pip install -e .[pi5]`).") from exc
        self._serial = serial.Serial(self.port, self.baudrate, timeout=0.05)

    def send_joints(self, cmd: JointCommand) -> None:
        if self.estopped:
            return
        self._open_serial()
        self._last_cmd_s = cmd.timestamp_s
        for idx, leg in enumerate(LEG_NAMES):
            yaw, lift = cmd.targets_rad.get(leg, (0.0, 0.0))
            c_yaw, c_lift = self.cfg.clamp_joint_rad(leg, yaw, lift)
            ch_yaw, ch_lift = 2 * idx, 2 * idx + 1
            p_yaw = rad_to_mg90s_pulse_us(c_yaw, self.cfg)
            p_lift = rad_to_mg90s_pulse_us(c_lift, self.cfg)
            self.last_pulses_us[ch_yaw] = p_yaw
            self.last_pulses_us[ch_lift] = p_lift
            if self._serial is not None:
                # Pololu Mini Maestro compact protocol: 0x84, channel, target_low, target_high (quarter-us)
                for ch, us in ((ch_yaw, p_yaw), (ch_lift, p_lift)):
                    q_us = us * 4
                    pkt = bytes([0x84, ch, q_us & 0x7F, (q_us >> 7) & 0x7F])
                    self._serial.write(pkt)

    def check_watchdog(self, now_s: Optional[float] = None) -> bool:
        now = time.monotonic() if now_s is None else now_s
        if (now - self._last_cmd_s) > self.cfg.watchdog_timeout_s:
            self.estop()
            return False
        return True

    def estop(self) -> None:
        self.estopped = True
        if self._serial is not None:
            # Pololu target=0 disables servo PWM output immediately
            for ch in range(12):
                self._serial.write(bytes([0x84, ch, 0, 0]))


class Pi5SH1106OLED:
    """1.3-inch 128x64 SH1106 I2C OLED expression renderer (Paper Fig. 3)."""

    VALID_STATES = ("idle", "curious", "happy", "working", "sleepy", "oops")

    def __init__(self, i2c_bus: int = 1, address: int = 0x3C) -> None:
        self.i2c_bus = i2c_bus
        self.address = address
        self.current_state: str = "idle"
        self._device = None

    def set_expression(self, state: str, subtitle: str = "") -> None:
        if state not in self.VALID_STATES:
            raise ValueError(f"Invalid OLED state {state!r}; expected one of {self.VALID_STATES}")
        self.current_state = state
        # Lazy luma.oled integration happens on physical Pi 5 hardware
        _ = subtitle
