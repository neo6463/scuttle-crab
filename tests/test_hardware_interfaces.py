"""Tests for hardware abstraction layer, simulation adapters, and Pi 5 safety guards."""

import math

import pytest

from scuttle.hardware import (
    IMUInterface,
    JointCommand,
    OLEDDisplayInterface,
    Pi5SH1106OLED,
    Pi5ServoController,
    ServoBusInterface,
    SimIMU,
    SimOLEDDisplay,
    SimServoBus,
    SimStereoCamera,
    SimToFArray,
    StereoCameraInterface,
    ToFArrayInterface,
    rad_to_mg90s_pulse_us,
)
from scuttle.simulation.env import ScuttleSimEnv


def test_sim_adapters_satisfy_protocols():
    env = ScuttleSimEnv(scene="stereo_objects")
    try:
        cam = SimStereoCamera(env, width=320, height=240)
        tof = SimToFArray(env)
        imu = SimIMU(env)
        bus = SimServoBus(env)
        oled = SimOLEDDisplay()

        assert isinstance(cam, StereoCameraInterface)
        assert isinstance(tof, ToFArrayInterface)
        assert isinstance(imu, IMUInterface)
        assert isinstance(bus, ServoBusInterface)
        assert isinstance(oled, OLEDDisplayInterface)

        frame = cam.read_stereo()
        assert frame.left_rgb.shape == (240, 320, 3)
        assert "left" in tof.read_distances().distances_m
        assert imu.read_imu().accel_m_s2.shape == (3,)
        oled.set_expression("happy", "riddle solved")
        assert oled.current_state == "happy"
    finally:
        env.close()


def test_pi5_servo_controller_safety_limits_and_watchdog():
    bus = Pi5ServoController(dry_run=True)
    # Command unsafe 65 deg yaw on LM/RM -> must clamp to 45 deg
    bus.send_joints(
        JointCommand(
            timestamp_s=10.0,
            targets_rad={"LM": (math.radians(65.0), 0.0), "LF": (math.radians(65.0), 0.0)},
        )
    )
    # Channel 2 is LM_yaw, Channel 0 is LF_yaw
    assert bus.last_pulses_us[2] == rad_to_mg90s_pulse_us(math.radians(45.0))
    assert bus.last_pulses_us[0] == rad_to_mg90s_pulse_us(math.radians(65.0))

    assert bus.check_watchdog(now_s=10.2) is True
    assert bus.check_watchdog(now_s=10.6) is False
    assert bus.estopped is True


def test_oled_states():
    oled = Pi5SH1106OLED()
    for state in ("idle", "curious", "happy", "working", "sleepy", "oops"):
        oled.set_expression(state)
        assert oled.current_state == state
    with pytest.raises(ValueError):
        oled.set_expression("invalid_state")
