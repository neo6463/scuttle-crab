"""Tests for SCUTTLE v3 gait synthesis, terrain physics, and adaptive switching."""

import math
import numpy as np

from scuttle.config import LEG_NAMES, MIDDLE_LEGS, SCUTTLE_CONFIG
from scuttle.simulation.adaptive_controller import AdaptiveGaitController, ControllerMode
from scuttle.simulation.env import ScuttleSimEnv
from scuttle.simulation.gaits import GAIT_PRESETS, GaitGenerator


def test_all_gait_presets_respect_joint_limits():
    for name in GAIT_PRESETS:
        gait = GaitGenerator(initial_preset=name)
        for _ in range(100):
            targets = gait.step(0.02)
            for leg in LEG_NAMES:
                yaw, lift = targets[leg]
                y_lo, y_hi = SCUTTLE_CONFIG.yaw_limits_rad(leg)
                l_lo, l_hi = SCUTTLE_CONFIG.lift_limits_rad()
                assert y_lo - 1e-6 <= yaw <= y_hi + 1e-6
                assert l_lo - 1e-6 <= lift <= l_hi + 1e-6
                if leg in MIDDLE_LEGS:
                    assert abs(math.degrees(yaw)) <= 45.0 + 1e-4


def test_tripod_walks_forward_on_paving():
    env = ScuttleSimEnv(scene="paving")
    try:
        gait = GaitGenerator(initial_preset="tripod")
        x0 = env.reset().base_pos_m[0]
        for _ in range(750):  # 1.5 s
            ctrl = gait.targets_to_array(gait.step(env.dt))
            st = env.step(ctrl)
        disp = st.base_pos_m[0] - x0
        assert disp > 0.03, f"Expected forward walking > 30 mm in 1.5s, got {disp*1000:.1f} mm"
        assert st.base_pos_m[2] > 0.065, "Robot torso collapsed too low"
    finally:
        env.close()


def test_adaptive_controller_modes_and_fallbacks():
    ctrl_fixed = AdaptiveGaitController(mode=ControllerMode.FIXED_TRIPOD)
    s1 = ctrl_fixed.update_perception("sand", confidence=0.95)
    assert s1.active_gait == "tripod"

    ctrl_vis = AdaptiveGaitController(mode=ControllerMode.VISION_IMU, vote_window_frames=3, confidence_threshold=0.6)
    # Low confidence triggers conservative wave fallback
    s_low = ctrl_vis.update_perception("paving", confidence=0.25)
    assert s_low.fallback_triggered and s_low.active_gait == "wave"

    # High confidence sand predictions switch to wave
    for _ in range(3):
        s_sand = ctrl_vis.update_perception("sand", confidence=0.92, imu_accel_z=9.81)
    assert s_sand.active_gait == "wave"

    # High confidence paving predictions switch to tripod when vibration is calm
    for _ in range(3):
        s_pav = ctrl_vis.update_perception("paving", confidence=0.95, imu_accel_z=9.81)
    assert s_pav.active_gait == "tripod"

    # High IMU vibration forces conservative wave fallback
    for idx in range(6):
        s_vib = ctrl_vis.update_perception("paving", confidence=0.95, imu_accel_z=9.81 + (5.0 if idx % 2 else -5.0))
    assert s_vib.fallback_triggered and s_vib.active_gait == "wave"
