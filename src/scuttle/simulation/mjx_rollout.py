"""MuJoCo MJX + JAX GPU-accelerated parallel simulation utilities.

Architecture note (Google Colab NVIDIA T4 GPU):
  - Standard MuJoCo C physics runs on CPU (while EGL renders cameras on GPU).
  - MuJoCo MJX compiles `mjx.step` with JAX XLA so hundreds of SCUTTLE v3
    physics rollouts run concurrently in parallel on the NVIDIA T4 GPU.
  - Camera rendering is intentionally NOT inside `jax.vmap(mjx.step)`; use
    `ScuttleSimEnv` on CPU+EGL when RGB/depth images are required, and MJX for
    high-throughput gait sweeps and RL/evolutionary locomotion experiments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from scuttle.config import LEG_NAMES, SCUTTLE_CONFIG, SIM_SCENES_DIR


def mjx_available() -> bool:
    """Return True if both `jax` and `mujoco.mjx` are importable."""
    try:
        import jax  # noqa: F401
        from mujoco import mjx  # noqa: F401

        return True
    except ImportError:
        return False


@dataclass
class MJXSweepResult:
    """Summary metrics from a parallel MJX gait parameter sweep."""

    freq_hz: float
    yaw_amp_deg: float
    lift_amp_deg: float
    forward_disp_m: float
    mean_speed_m_s: float
    min_torso_z_m: float
    mean_abs_roll_deg: float
    mean_abs_pitch_deg: float


def _require_mjx():
    try:
        import jax
        import jax.numpy as jnp
        import mujoco
        from mujoco import mjx
    except ImportError as exc:
        raise ImportError(
            "MuJoCo MJX requires `mujoco-mjx` and `jax`. Install with "
            "`pip install mujoco-mjx jax[cuda12]` on GPU or `pip install -e .[mjx]`."
        ) from exc
    return jax, jnp, mujoco, mjx


def batched_gait_rollout(
    scene_path: Path | str | None = None,
    freq_hz: Optional[np.ndarray] = None,
    yaw_amp_deg: Optional[np.ndarray] = None,
    lift_amp_deg: Optional[np.ndarray] = None,
    n_steps: int = 1000,
) -> Tuple[List[MJXSweepResult], Dict[str, str]]:
    """Run `B` SCUTTLE v3 gaits in parallel on JAX/MJX (GPU on Colab T4, CPU fallback).

    All three parameter arrays must have matching length `B`. If omitted, defaults
    to a compact 16-configuration sweep for quick verification.
    """
    jax, jnp, mujoco, mjx = _require_mjx()

    if scene_path is None:
        scene_path = SIM_SCENES_DIR / "paving_mjx.xml"
    scene_path = Path(scene_path)

    if freq_hz is None:
        freq_hz = np.array([0.8, 1.0, 1.2, 1.4] * 4, dtype=np.float32)
    if yaw_amp_deg is None:
        yaw_amp_deg = np.repeat(np.array([6.0, 8.0, 10.0, 12.0], dtype=np.float32), 4)
    if lift_amp_deg is None:
        lift_amp_deg = np.tile(np.array([18.0, 24.0, 32.0, 40.0], dtype=np.float32), 4)

    batch = len(freq_hz)
    if not (len(yaw_amp_deg) == batch and len(lift_amp_deg) == batch):
        raise ValueError("freq_hz, yaw_amp_deg, and lift_amp_deg must have equal length.")

    mj_model = mujoco.MjModel.from_xml_path(str(scene_path))
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, mj_data)

    mx = mjx.put_model(mj_model)
    dx0 = mjx.put_data(mj_model, mj_data)
    dt = float(mj_model.opt.timestep)

    # Precompute phase offsets & yaw sign vectors in JAX
    tripod_offsets = jnp.array([0.0, 0.5, 0.0, 0.5, 0.0, 0.5], dtype=jnp.float32)
    yaw_signs = jnp.array(
        [1.0 if leg.startswith("L") else -1.0 for leg in LEG_NAMES], dtype=jnp.float32
    )
    yaw_lo = jnp.array(
        [SCUTTLE_CONFIG.yaw_limits_rad(leg)[0] for leg in LEG_NAMES], dtype=jnp.float32
    )
    yaw_hi = jnp.array(
        [SCUTTLE_CONFIG.yaw_limits_rad(leg)[1] for leg in LEG_NAMES], dtype=jnp.float32
    )
    lift_lo, lift_hi = SCUTTLE_CONFIG.lift_limits_rad()

    def _compute_ctrl(step_idx, f_hz, y_deg, l_deg):
        phase = (step_idx * dt * f_hz + tripod_offsets) % 1.0
        duty = 0.52
        in_stance = phase < duty
        u_stance = phase / duty
        u_swing = (phase - duty) / (1.0 - duty)

        sweep = jnp.where(
            in_stance,
            -1.0 + 2.0 * u_stance,
            1.0 - 2.0 * (0.5 - 0.5 * jnp.cos(math.pi * u_swing)),
        )
        lift_deg = jnp.where(
            in_stance,
            -2.0,
            -2.0 + l_deg * jnp.sin(math.pi * u_swing),
        )
        yaw_rad = jnp.clip(jnp.deg2rad(yaw_signs * y_deg * sweep), yaw_lo, yaw_hi)
        lift_rad = jnp.clip(jnp.deg2rad(lift_deg), lift_lo, lift_hi)

        ctrl = jnp.zeros(12, dtype=jnp.float32)
        ctrl = ctrl.at[0::2].set(yaw_rad)
        ctrl = ctrl.at[1::2].set(lift_rad)
        return ctrl

    def _rollout_one(f_hz, y_deg, l_deg):
        def body_fn(carry, step_idx):
            d = carry
            ctrl = _compute_ctrl(step_idx, f_hz, y_deg, l_deg)
            d = d.replace(ctrl=ctrl)
            d = mjx.step(mx, d)
            qpos = d.qpos
            return d, (qpos[0], qpos[2], qpos[3], qpos[4], qpos[5], qpos[6])

        _, traj = jax.lax.scan(body_fn, dx0, jnp.arange(n_steps, dtype=jnp.float32))
        return traj

    vmapped = jax.jit(jax.vmap(_rollout_one))
    xs, zs, qw, qx, qy, qz = vmapped(
        jnp.asarray(freq_hz), jnp.asarray(yaw_amp_deg), jnp.asarray(lift_amp_deg)
    )

    xs_np = np.asarray(xs)
    zs_np = np.asarray(zs)
    qw_np, qx_np, qy_np, qz_np = map(np.asarray, (qw, qx, qy, qz))

    sim_s = n_steps * dt
    results: List[MJXSweepResult] = []
    for i in range(batch):
        sinr = 2.0 * (qw_np[i] * qx_np[i] + qy_np[i] * qz_np[i])
        cosr = 1.0 - 2.0 * (qx_np[i] ** 2 + qy_np[i] ** 2)
        roll_deg = np.rad2deg(np.arctan2(sinr, cosr))

        sinp = np.clip(2.0 * (qw_np[i] * qy_np[i] - qz_np[i] * qx_np[i]), -1.0, 1.0)
        pitch_deg = np.rad2deg(np.arcsin(sinp))

        disp = float(xs_np[i, -1] - xs_np[i, 0])
        results.append(
            MJXSweepResult(
                freq_hz=float(freq_hz[i]),
                yaw_amp_deg=float(yaw_amp_deg[i]),
                lift_amp_deg=float(lift_amp_deg[i]),
                forward_disp_m=disp,
                mean_speed_m_s=disp / sim_s,
                min_torso_z_m=float(np.min(zs_np[i])),
                mean_abs_roll_deg=float(np.mean(np.abs(roll_deg))),
                mean_abs_pitch_deg=float(np.mean(np.abs(pitch_deg))),
            )
        )

    backend_info = {
        "jax_backend": jax.default_backend(),
        "devices": ", ".join(str(d) for d in jax.devices()),
        "batch_size": str(batch),
        "steps_per_env": str(n_steps),
    }
    return results, backend_info
