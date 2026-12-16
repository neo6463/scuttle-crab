"""Smoke + parity tests for the batched MJX (JAX) and MuJoCo Warp (CUDA) gait rollouts.

Both backends must reproduce the C MuJoCo reference (`run_gait_trial`) on the same
`*_mjx` scene closely; each test is skipped when its optional backend is missing.
"""

import numpy as np
import pytest

from scuttle.config import SIM_SCENES_DIR
from scuttle.simulation.build_model import build_all_models
from scuttle.simulation.evaluation import run_gait_trial
from scuttle.simulation.gaits import GAIT_PRESETS
from scuttle.simulation.mjx_rollout import mjx_available
from scuttle.simulation.scenes import build_all_scenes
from scuttle.simulation.warp_rollout import warp_available

N_STEPS = 250
NAMES = ("tripod", "wave")


def _presets():
    return [GAIT_PRESETS[n] for n in NAMES]


def _reference(scene: str):
    return [run_gait_trial(scene, n, duration_s=N_STEPS * 0.002, warmup_steps=50) for n in NAMES]


def _check(rows, refs):
    for row, ref in zip(rows, refs):
        assert np.isfinite(row["forward_disp_mm"]) and np.isfinite(row["mean_torque_pct_stall"])
        assert abs(row["mean_torso_z_mm"] - ref["mean_torso_z_mm"]) < 1.5
        assert abs(row["forward_disp_mm"] - ref["forward_disp_mm"]) < 5.0
        assert abs(row["mean_torque_pct_stall"] - ref["mean_torque_pct_stall"]) < 10.0


@pytest.fixture(scope="module", autouse=True)
def _assets():
    build_all_models()
    build_all_scenes()


@pytest.mark.skipif(not mjx_available(), reason="mujoco-mjx / jax not installed")
def test_mjx_batched_rollout_matches_c_mujoco():
    from scuttle.simulation.mjx_rollout import batched_gait_rollout

    p = _presets()
    res, info = batched_gait_rollout(
        SIM_SCENES_DIR / "sand_mjx.xml", [x.cycle_hz for x in p], [x.yaw_amp_deg for x in p], [x.lift_amp_deg for x in p],
        n_steps=N_STEPS, duty_factor=[x.duty_factor for x in p], stance_lift_deg=[x.stance_lift_deg for x in p],
        phase_offsets=list(NAMES), warmup_steps=50,
    )
    assert info["batch_size"] == 2 and float(info["env_steps_per_s"]) > 0
    rows = [{"forward_disp_mm": r.forward_disp_m * 1e3, "mean_torso_z_mm": r.mean_torso_z_m * 1e3,
             "mean_torque_pct_stall": r.mean_torque_pct_stall} for r in res]
    _check(rows, _reference("sand_mjx"))


@pytest.mark.skipif(not warp_available(), reason="mujoco-warp / CUDA GPU not available")
def test_warp_batched_rollout_matches_c_mujoco():
    from scuttle.simulation.warp_rollout import batched_gait_rollout_warp

    p = _presets()
    rows, info = batched_gait_rollout_warp(
        SIM_SCENES_DIR / "sand_mjx.xml", [x.cycle_hz for x in p], [x.yaw_amp_deg for x in p], [x.lift_amp_deg for x in p],
        [x.duty_factor for x in p], [x.stance_lift_deg for x in p], list(NAMES), n_steps=N_STEPS, warmup_steps=50,
    )
    assert info["steps_executed"] == N_STEPS and not any(r["diverged"] for r in rows)
    _check(rows, _reference("sand_mjx"))
