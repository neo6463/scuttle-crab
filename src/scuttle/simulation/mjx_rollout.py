"""MuJoCo MJX + JAX batched (vmap) gait rollouts for parallel locomotion sweeps.

Architecture notes:
  - Standard MuJoCo C physics runs on CPU (cameras render via EGL/WGL OpenGL).
  - MuJoCo MJX compiles `mjx.step` with JAX/XLA so `B` SCUTTLE v3 rollouts run
    concurrently. On Linux/Colab with `jax[cuda12]` this executes on the NVIDIA
    GPU; on Windows JAX has no CUDA backend and MJX runs on the XLA CPU backend
    (use `scuttle.simulation.warp_rollout` for native-Windows GPU sweeps).
  - Camera rendering is intentionally NOT inside `jax.vmap(mjx.step)`; use
    `ScuttleSimEnv` when RGB/depth images are required.

The gait law and the metrics mirror `GaitGenerator.step` and
`scuttle.simulation.evaluation.run_gait_trial` exactly (same settle phase,
warm-up window, stance definition, granular drag and torque statistics), so
MJX results are directly comparable with the reference CPU simulator.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from scuttle.config import LEG_NAMES, SCUTTLE_CONFIG, SIM_SCENES_DIR
from scuttle.simulation.gaits import PHASE_PATTERNS, phase_offsets_array, yaw_sign_array
from scuttle.simulation.scenes import TERRAIN_PARAMS

STANCE_TOUCH_N = 0.2  # same loaded-foot threshold as evaluation.run_gait_trial
DRAG_TOUCH_N = 0.05  # same threshold as ScuttleSimEnv._apply_granular_drag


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
    """Summary metrics from one environment of a parallel MJX gait rollout."""

    freq_hz: float
    yaw_amp_deg: float
    lift_amp_deg: float
    forward_disp_m: float
    mean_speed_m_s: float
    min_torso_z_m: float
    mean_abs_roll_deg: float
    mean_abs_pitch_deg: float
    duty_factor: float = 0.52
    stance_lift_deg: float = -2.0
    mean_torso_z_m: float = float("nan")
    mean_stance_slip_mm_s: float = float("nan")
    mean_sinkage_mm: float = float("nan")
    mean_torque_pct_stall: float = float("nan")
    p95_torque_pct_stall: float = float("nan")
    peak_torque_pct_stall: float = float("nan")
    max_servo_mean_torque_pct_stall: float = float("nan")

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def _require_mjx():
    try:
        import jax
        import jax.numpy as jnp
        import mujoco
        from mujoco import mjx
    except ImportError as exc:
        raise ImportError(
            "MuJoCo MJX requires `mujoco-mjx` and `jax`. Install with "
            "`pip install mujoco-mjx jax[cuda12]` on a Linux GPU or `pip install -e .[mjx]`."
        ) from exc
    return jax, jnp, mujoco, mjx


def _as_batch(value, batch: int, default: float, dtype=np.float32) -> np.ndarray:
    if value is None:
        return np.full(batch, default, dtype=dtype)
    arr = np.asarray(value, dtype=dtype).reshape(-1)
    if arr.shape[0] == 1 and batch > 1:
        arr = np.repeat(arr, batch)
    if arr.shape[0] != batch:
        raise ValueError(f"Expected {batch} values, got {arr.shape[0]}")
    return arr


def resolve_phase_offsets(phase_offsets, batch: int) -> np.ndarray:
    """Return a (B, 6) per-leg phase-offset array from a pattern name, list or array."""
    if phase_offsets is None:
        phase_offsets = "tripod"
    if isinstance(phase_offsets, str):
        row = np.asarray(phase_offsets_array(PHASE_PATTERNS[phase_offsets]), dtype=np.float32)
        return np.tile(row, (batch, 1))
    if isinstance(phase_offsets, (list, tuple)) and phase_offsets and isinstance(phase_offsets[0], str):
        return np.stack(
            [np.asarray(phase_offsets_array(PHASE_PATTERNS[p]), dtype=np.float32) for p in phase_offsets]
        )
    arr = np.asarray(phase_offsets, dtype=np.float32)
    if arr.shape == (6,):
        arr = np.tile(arr, (batch, 1))
    if arr.shape != (batch, 6):
        raise ValueError(f"phase_offsets must be (6,) or ({batch}, 6), got {arr.shape}")
    return arr


def scene_granular_drag_k(scene_path: Path) -> float:
    """Granular drag coefficient for a scene file name such as `sand_mjx.xml`."""
    base = scene_path.stem.replace("_mjx", "")
    terrain = TERRAIN_PARAMS.get(base)
    return float(terrain.granular_drag_k) if terrain is not None else 0.0


def settled_model_and_data(scene_path: Path, settle_steps: int = 50):
    """Load a scene and settle it with zero controls, exactly like `ScuttleSimEnv.reset`."""
    import mujoco

    mj_model = mujoco.MjModel.from_xml_path(str(scene_path))
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_resetData(mj_model, mj_data)
    mj_data.ctrl[:] = 0.0
    for _ in range(settle_steps):
        mujoco.mj_step(mj_model, mj_data)
    mujoco.mj_forward(mj_model, mj_data)
    return mj_model, mj_data


def model_indices(mj_model) -> Dict[str, np.ndarray]:
    """Resolve body/site/geom/sensor indices used by the batched metrics."""
    import mujoco

    def _id(obj, name):
        idx = mujoco.mj_name2id(mj_model, obj, name)
        if idx < 0:
            raise KeyError(f"{name} not found in model")
        return idx

    touch_adr = []
    for leg in LEG_NAMES:
        sid = _id(mujoco.mjtObj.mjOBJ_SENSOR, f"{leg}_foot_touch")
        touch_adr.append(int(mj_model.sensor_adr[sid]))
    return {
        "leg_body": np.array([_id(mujoco.mjtObj.mjOBJ_BODY, f"{leg}_leg") for leg in LEG_NAMES]),
        "foot_site": np.array([_id(mujoco.mjtObj.mjOBJ_SITE, f"{leg}_foot_site") for leg in LEG_NAMES]),
        "foot_geom": np.array([_id(mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_foot_geom") for leg in LEG_NAMES]),
        "touch_adr": np.array(touch_adr),
    }


def joint_limit_arrays() -> Tuple[np.ndarray, np.ndarray, float, float]:
    yaw_lo = np.array([SCUTTLE_CONFIG.yaw_limits_rad(leg)[0] for leg in LEG_NAMES], dtype=np.float32)
    yaw_hi = np.array([SCUTTLE_CONFIG.yaw_limits_rad(leg)[1] for leg in LEG_NAMES], dtype=np.float32)
    lift_lo, lift_hi = SCUTTLE_CONFIG.lift_limits_rad()
    return yaw_lo, yaw_hi, float(lift_lo), float(lift_hi)


def batched_gait_rollout(
    scene_path: Path | str | None = None,
    freq_hz: Optional[np.ndarray] = None,
    yaw_amp_deg: Optional[np.ndarray] = None,
    lift_amp_deg: Optional[np.ndarray] = None,
    n_steps: int = 1000,
    duty_factor: Optional[np.ndarray] = None,
    stance_lift_deg: Optional[np.ndarray] = None,
    phase_offsets: str | Sequence[str] | np.ndarray | None = None,
    settle_steps: int = 50,
    warmup_steps: int = 100,
    granular_drag: bool = True,
) -> Tuple[List[MJXSweepResult], Dict[str, str]]:
    """Run `B` SCUTTLE v3 gaits in parallel with JAX/MJX (GPU if JAX has one, else CPU).

    `freq_hz`, `yaw_amp_deg`, `lift_amp_deg` (and optional `duty_factor`,
    `stance_lift_deg`) must share length `B`. `phase_offsets` is a pattern name
    (`tripod`, `ripple`, `wave`), a list of names, or a `(B, 6)` array ordered like
    `LEG_NAMES`. If the arrays are omitted, a compact 16-configuration tripod sweep
    is used. `backend_info` reports devices, compile time and env-steps/s
    (execution only, compile excluded).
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

    freq_hz = np.asarray(freq_hz, dtype=np.float32).reshape(-1)
    batch = len(freq_hz)
    yaw_amp_deg = _as_batch(yaw_amp_deg, batch, 11.0)
    lift_amp_deg = _as_batch(lift_amp_deg, batch, 24.0)
    duty = _as_batch(duty_factor, batch, 0.52)
    stance_lift = _as_batch(stance_lift_deg, batch, -2.0)
    offsets = resolve_phase_offsets(phase_offsets, batch)

    mj_model, mj_data = settled_model_and_data(scene_path, settle_steps)
    idx = model_indices(mj_model)
    drag_k = scene_granular_drag_k(scene_path) if granular_drag else 0.0

    mx = mjx.put_model(mj_model)
    dx0 = mjx.put_data(mj_model, mj_data)
    dt = float(mj_model.opt.timestep)
    nbody = int(mj_model.nbody)
    x0 = float(mj_data.qpos[0])
    site_xy0 = jnp.asarray(mj_data.site_xpos[idx["foot_site"], :2], dtype=jnp.float32)

    yaw_signs = jnp.asarray(yaw_sign_array(), dtype=jnp.float32)
    yaw_lo, yaw_hi, lift_lo, lift_hi = joint_limit_arrays()
    yaw_lo, yaw_hi = jnp.asarray(yaw_lo), jnp.asarray(yaw_hi)
    leg_body = jnp.asarray(idx["leg_body"])
    foot_site = jnp.asarray(idx["foot_site"])
    foot_geom = jnp.asarray(idx["foot_geom"])
    touch_adr = jnp.asarray(idx["touch_adr"])
    foot_r = float(SCUTTLE_CONFIG.foot_radius_m)
    stall = float(SCUTTLE_CONFIG.servo.stall_torque_nm)

    def _compute_ctrl(step_idx, f_hz, y_deg, l_deg, duty_f, st_lift, offs):
        # GaitGenerator advances the phase before evaluating targets: step k uses (k+1)*dt*f
        phase = jnp.mod((step_idx + 1.0) * dt * f_hz, 1.0)
        phi = jnp.mod(phase + offs, 1.0)
        swing_dur = jnp.maximum(1e-4, 1.0 - duty_f)
        in_stance = phi < duty_f
        u_stance = phi / duty_f
        u_swing = (phi - duty_f) / swing_dur
        sweep = jnp.where(
            in_stance,
            -1.0 + 2.0 * u_stance,
            1.0 - 2.0 * (0.5 - 0.5 * jnp.cos(math.pi * u_swing)),
        )
        lift_deg = jnp.where(in_stance, st_lift, st_lift + l_deg * jnp.sin(math.pi * u_swing))
        yaw_rad = jnp.clip(jnp.deg2rad(yaw_signs * y_deg * sweep), yaw_lo, yaw_hi)
        lift_rad = jnp.clip(jnp.deg2rad(lift_deg), lift_lo, lift_hi)
        ctrl = jnp.zeros(12, dtype=jnp.float32)
        ctrl = ctrl.at[0::2].set(yaw_rad)
        ctrl = ctrl.at[1::2].set(lift_rad)
        return ctrl

    def _rollout_one(f_hz, y_deg, l_deg, duty_f, st_lift, offs):
        def body_fn(carry, step_idx):
            d, prev_xy, acc = carry
            ctrl = _compute_ctrl(step_idx, f_hz, y_deg, l_deg, duty_f, st_lift, offs)
            d = d.replace(ctrl=ctrl)
            if drag_k > 0.0:
                # Same velocity-proportional lateral drag as ScuttleSimEnv._apply_granular_drag
                touch_prev = d.sensordata[touch_adr]
                v_lin = d.cvel[leg_body, 3:5]
                fxy = jnp.where((touch_prev > DRAG_TOUCH_N)[:, None], -drag_k * v_lin, 0.0)
                xfrc = jnp.zeros((nbody, 6), dtype=d.xfrc_applied.dtype)
                xfrc = xfrc.at[leg_body, 0:2].set(fxy.astype(xfrc.dtype))
                d = d.replace(xfrc_applied=xfrc)
            d = mjx.step(mx, d)

            qpos = d.qpos
            w, x, y, z = qpos[3], qpos[4], qpos[5], qpos[6]
            roll = jnp.degrees(jnp.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
            pitch = jnp.degrees(jnp.arcsin(jnp.clip(2.0 * (w * y - z * x), -1.0, 1.0)))

            post = step_idx >= warmup_steps
            touch = d.sensordata[touch_adr]
            loaded = (touch > STANCE_TOUCH_N) & post
            cur_xy = d.site_xpos[foot_site, :2]
            slip = jnp.linalg.norm(cur_xy - prev_xy, axis=-1) / dt * 1000.0
            sink = jnp.maximum(0.0, foot_r - d.geom_xpos[foot_geom, 2]) * 1000.0
            forces = jnp.abs(d.actuator_force)
            fmax = jnp.max(forces)

            acc = {
                "z_sum": acc["z_sum"] + qpos[2],
                "z_min": jnp.minimum(acc["z_min"], qpos[2]),
                "roll_sum": acc["roll_sum"] + jnp.abs(roll),
                "pitch_sum": acc["pitch_sum"] + jnp.abs(pitch),
                "slip_sum": acc["slip_sum"] + jnp.sum(jnp.where(loaded, slip, 0.0)),
                "sink_sum": acc["sink_sum"] + jnp.sum(jnp.where(loaded, sink, 0.0)),
                "n_loaded": acc["n_loaded"] + jnp.sum(loaded.astype(jnp.float32)),
                "servo_sum": acc["servo_sum"] + jnp.where(post, forces, 0.0),
                "peak": jnp.maximum(acc["peak"], jnp.where(post, fmax, 0.0)),
            }
            return (d, cur_xy, acc), (qpos[0], jnp.where(post, fmax, -1.0))

        acc0 = {
            "z_sum": jnp.float32(0.0),
            "z_min": jnp.float32(1e3),
            "roll_sum": jnp.float32(0.0),
            "pitch_sum": jnp.float32(0.0),
            "slip_sum": jnp.float32(0.0),
            "sink_sum": jnp.float32(0.0),
            "n_loaded": jnp.float32(0.0),
            "servo_sum": jnp.zeros(12, dtype=jnp.float32),
            "peak": jnp.float32(0.0),
        }
        (_, _, acc), (xs, fmax_t) = jax.lax.scan(
            body_fn, (dx0, site_xy0, acc0), jnp.arange(n_steps, dtype=jnp.float32)
        )
        return xs[-1], acc, fmax_t

    vmapped = jax.jit(jax.vmap(_rollout_one))
    args = tuple(
        jnp.asarray(a)
        for a in (freq_hz, yaw_amp_deg, lift_amp_deg, duty, stance_lift, offsets)
    )
    t0 = time.perf_counter()
    compiled = vmapped.lower(*args).compile()
    compile_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    x_last, acc, fmax_t = compiled(*args)
    x_last = np.asarray(jax.block_until_ready(x_last))
    run_s = time.perf_counter() - t1

    acc = {k: np.asarray(v) for k, v in acc.items()}
    fmax_t = np.asarray(fmax_t)
    sim_s = n_steps * dt
    n_post = max(1, n_steps - warmup_steps)
    results: List[MJXSweepResult] = []
    for i in range(batch):
        disp = float(x_last[i] - x0)
        f_valid = fmax_t[i][fmax_t[i] >= 0.0]
        n_loaded = max(1.0, float(acc["n_loaded"][i]))
        results.append(
            MJXSweepResult(
                freq_hz=float(freq_hz[i]),
                yaw_amp_deg=float(yaw_amp_deg[i]),
                lift_amp_deg=float(lift_amp_deg[i]),
                forward_disp_m=disp,
                mean_speed_m_s=disp / sim_s,
                min_torso_z_m=float(acc["z_min"][i]),
                mean_abs_roll_deg=float(acc["roll_sum"][i] / n_steps),
                mean_abs_pitch_deg=float(acc["pitch_sum"][i] / n_steps),
                duty_factor=float(duty[i]),
                stance_lift_deg=float(stance_lift[i]),
                mean_torso_z_m=float(acc["z_sum"][i] / n_steps),
                mean_stance_slip_mm_s=float(acc["slip_sum"][i] / n_loaded),
                mean_sinkage_mm=float(acc["sink_sum"][i] / n_loaded),
                mean_torque_pct_stall=float(np.mean(f_valid) / stall * 100.0) if f_valid.size else float("nan"),
                p95_torque_pct_stall=float(np.percentile(f_valid, 95) / stall * 100.0) if f_valid.size else float("nan"),
                peak_torque_pct_stall=float(acc["peak"][i] / stall * 100.0),
                max_servo_mean_torque_pct_stall=float(np.max(acc["servo_sum"][i]) / n_post / stall * 100.0),
            )
        )

    backend_info = {
        "jax_backend": jax.default_backend(),
        "devices": ", ".join(str(d) for d in jax.devices()),
        "batch_size": int(batch),
        "steps_per_env": int(n_steps),
        "compile_s": round(compile_s, 3),
        "run_s": round(run_s, 4),
        "env_steps_per_s": round(batch * n_steps / max(run_s, 1e-9), 1),
        "mujoco_version": mujoco.__version__,
        "jax_version": jax.__version__,
    }
    return results, backend_info
