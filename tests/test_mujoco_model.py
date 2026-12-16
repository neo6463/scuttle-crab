"""Tests for SCUTTLE v3 MJCF robot geometry, mass, joint limits, and ToF sensors."""

import math
from pathlib import Path

import mujoco
import numpy as np

from scuttle.config import LEG_NAMES, MIDDLE_LEGS, SCUTTLE_CONFIG, SIM_ASSETS_DIR, SIM_SCENES_DIR
from scuttle.simulation.build_model import build_all_models
from scuttle.simulation.env import ScuttleSimEnv
from scuttle.simulation.scenes import TERRAIN_PARAMS, build_all_scenes


def test_models_and_scenes_build_and_load():
    full_xml, mjx_xml = build_all_models()
    scenes = build_all_scenes()
    assert full_xml.exists() and mjx_xml.exists()
    for name in TERRAIN_PARAMS:
        assert name in scenes and scenes[name].exists()
        assert f"{name}_mjx" in scenes and scenes[f"{name}_mjx"].exists()

    # MJX model must compile cleanly in MuJoCo
    mjx_model = mujoco.MjModel.from_xml_path(str(SIM_SCENES_DIR / "paving_mjx.xml"))
    assert mjx_model.nu == 12


def test_mass_and_standing_pose():
    env = ScuttleSimEnv(scene="paving")
    try:
        mass_kg = env.total_mass_kg()
        # World body has mass 0; robot total must match 832.2 g ± 2 g
        assert abs(mass_kg - SCUTTLE_CONFIG.total_mass_kg) < 0.002

        st = env.reset(settle_steps=60)
        # Tray underside is at 93.6 mm at neutral; feet compress ~0-2 mm
        assert 0.088 <= st.base_pos_m[2] <= 0.096
        total_foot_force = sum(st.foot_contact_n.values())
        expected_weight = SCUTTLE_CONFIG.total_mass_kg * 9.80665
        assert abs(total_foot_force - expected_weight) < 1.5
    finally:
        env.close()


def test_joint_limits_and_lm_rm_safety_clamp():
    env = ScuttleSimEnv(scene="paving")
    try:
        for leg in LEG_NAMES:
            jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_yaw")
            lo, hi = env.model.jnt_range[jid]
            expected_deg = 45.0 if leg in MIDDLE_LEGS else 70.0
            assert math.isclose(lo, math.radians(-expected_deg), abs_tol=1e-3)
            assert math.isclose(hi, math.radians(expected_deg), abs_tol=1e-3)

            ljid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_lift")
            llo, lhi = env.model.jnt_range[ljid]
            assert math.isclose(llo, math.radians(-30.0), abs_tol=1e-3)
            assert math.isclose(lhi, math.radians(68.0), abs_tol=1e-3)
    finally:
        env.close()


def test_layout_b_tof_rangefinders():
    env = ScuttleSimEnv(scene="stereo_objects")
    try:
        st = env.reset()
        # Layout B walls in stereo_objects.xml: left y=0.45, right y=-0.60, rear x=-0.52
        assert 0.30 < st.tof_distances_m["tof_left"] < 0.50
        assert 0.45 < st.tof_distances_m["tof_right"] < 0.65
        assert 0.35 < st.tof_distances_m["tof_rear"] < 0.55
    finally:
        env.close()
