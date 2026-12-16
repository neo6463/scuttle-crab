"""GPU-parallel open-loop gait rollouts with NVIDIA MuJoCo Warp (MJWarp).

MJWarp runs MuJoCo's pipeline as CUDA kernels and works on native Windows, where
JAX has no CUDA wheels (MJX there is CPU-only). Each of the `B` worlds runs a
different gait configuration on the same terrain scene.

The control law, granular drag and every metric replicate
`scuttle.simulation.evaluation.run_gait_trial` (the C MuJoCo reference) step by
step: identical zero-control settle on C MuJoCo, phase = ((k+1)*dt*f) mod 1, the
same joint clamps (LM/RM yaw +-45 deg), drag on `{leg}_leg` bodies when touch >
0.05 N, stance = touch > 0.2 N, warm-up exclusion for torque/slip/sinkage, and
torque as per-step max |actuator_force| relative to the MG90S 0.2157 N*m stall.

Kernels are captured into a CUDA graph (`graph_chunk` physics steps per launch).
All numbers produced here are MuJoCo-Warp *simulation* results on a GPU
workstation, not hardware measurements.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from scuttle.config import SCUTTLE_CONFIG
from scuttle.simulation.evaluation import STANCE_TOUCH_N
from scuttle.simulation.gaits import yaw_sign_array
from scuttle.simulation.mjx_rollout import (
    _as_batch,
    joint_limit_arrays,
    model_indices,
    resolve_phase_offsets,
    scene_granular_drag_k,
    settled_model_and_data,
)

try:  # optional dependency (`pip install mujoco-warp`)
    import warp as wp
except ImportError:  # pragma: no cover - exercised only without warp
    wp = None

N_ACC = 10  # z_sum, z_min, |roll|_sum, |pitch|_sum, peak_sum, peak_max, slip_sum, sink_sum, n_stance, nan_flag


def warp_available() -> bool:
    """True when `warp` and `mujoco_warp` import and a CUDA device is visible."""
    if wp is None:
        return False
    try:
        import mujoco_warp  # noqa: F401

        wp.init()
        return wp.get_cuda_device_count() > 0
    except Exception:
        return False


if wp is not None:
    _PI = wp.constant(3.141592653589793)
    _DEG2RAD = wp.constant(0.017453292519943295)
    _RAD2DEG = wp.constant(57.29577951308232)

    @wp.kernel
    def _gait_ctrl_kernel(
        step: wp.array(dtype=wp.int32),
        dt: float,
        freq: wp.array(dtype=float),
        yaw_amp: wp.array(dtype=float),
        lift_amp: wp.array(dtype=float),
        duty: wp.array(dtype=float),
        stance_lift: wp.array(dtype=float),
        offsets: wp.array2d(dtype=float),
        yaw_sign: wp.array(dtype=float),
        yaw_lo: wp.array(dtype=float),
        yaw_hi: wp.array(dtype=float),
        lift_lo: float,
        lift_hi: float,
        ctrl: wp.array2d(dtype=float),
    ):
        w, leg = wp.tid()
        k = float(step[0])
        phase = wp.mod((k + 1.0) * dt * freq[w], 1.0)
        phi = wp.mod(phase + offsets[w, leg], 1.0)
        d = duty[w]
        sweep = float(0.0)
        lift = float(0.0)
        if phi < d:
            sweep = -1.0 + 2.0 * (phi / d)
            lift = stance_lift[w]
        else:
            u = (phi - d) / wp.max(1.0e-4, 1.0 - d)
            sweep = 1.0 - 2.0 * (0.5 - 0.5 * wp.cos(_PI * u))
            lift = stance_lift[w] + lift_amp[w] * wp.sin(_PI * u)
        ctrl[w, 2 * leg] = wp.clamp(yaw_sign[leg] * yaw_amp[w] * sweep * _DEG2RAD, yaw_lo[leg], yaw_hi[leg])
        ctrl[w, 2 * leg + 1] = wp.clamp(lift * _DEG2RAD, lift_lo, lift_hi)

    @wp.kernel
    def _granular_drag_kernel(
        k_drag: float,
        leg_body: wp.array(dtype=wp.int32),
        touch_adr: wp.array(dtype=wp.int32),
        sensordata: wp.array2d(dtype=float),
        cvel: wp.array2d(dtype=wp.spatial_vector),
        xfrc: wp.array2d(dtype=wp.spatial_vector),
    ):
        w, leg = wp.tid()
        b = leg_body[leg]
        f = xfrc[w, b]
        if sensordata[w, touch_adr[leg]] > 0.05:
            v = cvel[w, b]  # [ang(3), lin(3)]
            xfrc[w, b] = wp.spatial_vector(-k_drag * v[3], -k_drag * v[4], f[2], f[3], f[4], f[5])
        else:
            xfrc[w, b] = wp.spatial_vector(0.0, 0.0, 0.0, f[3], f[4], f[5])

    @wp.kernel
    def _metrics_kernel(
        step: wp.array(dtype=wp.int32),
        warmup: int,
        nu: int,
        foot_r: float,
        inv_dt: float,
        stance_n: float,
        foot_site: wp.array(dtype=wp.int32),
        foot_geom: wp.array(dtype=wp.int32),
        touch_adr: wp.array(dtype=wp.int32),
        qpos: wp.array2d(dtype=float),
        sensordata: wp.array2d(dtype=float),
        site_xpos: wp.array2d(dtype=wp.vec3),
        geom_xpos: wp.array2d(dtype=wp.vec3),
        actuator_force: wp.array2d(dtype=float),
        prev_xy: wp.array2d(dtype=wp.vec2),
        acc: wp.array2d(dtype=float),
        servo_sum: wp.array2d(dtype=float),
        peak_hist: wp.array2d(dtype=float),
    ):
        w = wp.tid()
        k = step[0]
        z = qpos[w, 2]
        qw = qpos[w, 3]
        qx = qpos[w, 4]
        qy = qpos[w, 5]
        qz = qpos[w, 6]
        roll = wp.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        pitch = wp.asin(wp.clamp(2.0 * (qw * qy - qz * qx), -1.0, 1.0))
        acc[w, 0] = acc[w, 0] + z
        acc[w, 1] = wp.min(acc[w, 1], z)
        acc[w, 2] = acc[w, 2] + wp.abs(roll) * _RAD2DEG
        acc[w, 3] = acc[w, 3] + wp.abs(pitch) * _RAD2DEG
        if wp.isnan(z):
            acc[w, 9] = 1.0
        if k >= warmup:
            mx = float(0.0)
            for j in range(nu):
                a = wp.abs(actuator_force[w, j])
                servo_sum[w, j] = servo_sum[w, j] + a
                mx = wp.max(mx, a)
            acc[w, 4] = acc[w, 4] + mx
            acc[w, 5] = wp.max(acc[w, 5], mx)
            peak_hist[k - warmup, w] = mx
        for leg in range(6):
            p = site_xpos[w, foot_site[leg]]
            cur = wp.vec2(p[0], p[1])
            if k >= warmup:
                if sensordata[w, touch_adr[leg]] > stance_n:
                    acc[w, 6] = acc[w, 6] + wp.length(cur - prev_xy[w, leg]) * inv_dt * 1000.0
                    zc = geom_xpos[w, foot_geom[leg]][2]
                    acc[w, 7] = acc[w, 7] + wp.max(0.0, foot_r - zc) * 1000.0
                    acc[w, 8] = acc[w, 8] + 1.0
            prev_xy[w, leg] = cur

    @wp.kernel
    def _init_prev_xy_kernel(
        foot_site: wp.array(dtype=wp.int32),
        site_xpos: wp.array2d(dtype=wp.vec3),
        prev_xy: wp.array2d(dtype=wp.vec2),
    ):
        w, leg = wp.tid()
        p = site_xpos[w, foot_site[leg]]
        prev_xy[w, leg] = wp.vec2(p[0], p[1])

    @wp.kernel
    def _increment_kernel(step: wp.array(dtype=wp.int32)):
        step[0] = step[0] + 1


def _buffers(batch: int, n_metric_steps: int, nu: int, params: Dict[str, np.ndarray], idx: Dict[str, np.ndarray]):
    f32 = wp.float32
    acc = np.zeros((batch, N_ACC), dtype=np.float32)
    acc[:, 1] = 1.0e9
    return {
        "step": wp.zeros(1, dtype=wp.int32),
        "freq": wp.array(params["freq"], dtype=f32),
        "yaw": wp.array(params["yaw"], dtype=f32),
        "lift": wp.array(params["lift"], dtype=f32),
        "duty": wp.array(params["duty"], dtype=f32),
        "st_lift": wp.array(params["st_lift"], dtype=f32),
        "offs": wp.array(params["offs"], dtype=f32),
        "yaw_sign": wp.array(params["yaw_sign"], dtype=f32),
        "yaw_lo": wp.array(params["yaw_lo"], dtype=f32),
        "yaw_hi": wp.array(params["yaw_hi"], dtype=f32),
        "leg_body": wp.array(idx["leg_body"].astype(np.int32), dtype=wp.int32),
        "foot_site": wp.array(idx["foot_site"].astype(np.int32), dtype=wp.int32),
        "foot_geom": wp.array(idx["foot_geom"].astype(np.int32), dtype=wp.int32),
        "touch_adr": wp.array(idx["touch_adr"].astype(np.int32), dtype=wp.int32),
        "prev_xy": wp.zeros((batch, 6), dtype=wp.vec2),
        "acc": wp.array(acc, dtype=f32),
        "servo": wp.zeros((batch, nu), dtype=f32),
        "hist": wp.zeros((max(1, n_metric_steps), batch), dtype=f32),
    }


def _one_step(mjw, m, d, b: Dict, cfg: Dict) -> None:
    batch = cfg["batch"]
    wp.launch(
        _gait_ctrl_kernel,
        dim=(batch, 6),
        inputs=[b["step"], cfg["dt"], b["freq"], b["yaw"], b["lift"], b["duty"], b["st_lift"], b["offs"],
                b["yaw_sign"], b["yaw_lo"], b["yaw_hi"], cfg["lift_lo"], cfg["lift_hi"]],
        outputs=[d.ctrl],
    )
    if cfg["k_drag"] > 0.0:
        wp.launch(
            _granular_drag_kernel,
            dim=(batch, 6),
            inputs=[cfg["k_drag"], b["leg_body"], b["touch_adr"], d.sensordata, d.cvel],
            outputs=[d.xfrc_applied],
        )
    mjw.step(m, d)
    wp.launch(
        _metrics_kernel,
        dim=batch,
        inputs=[b["step"], cfg["warmup"], cfg["nu"], cfg["foot_r"], cfg["inv_dt"], cfg["stance_n"],
                b["foot_site"], b["foot_geom"], b["touch_adr"], d.qpos, d.sensordata, d.site_xpos,
                d.geom_xpos, d.actuator_force],
        outputs=[b["prev_xy"], b["acc"], b["servo"], b["hist"]],
    )
    wp.launch(_increment_kernel, dim=1, inputs=[b["step"]])


def batched_gait_rollout_warp(
    scene_path: Path | str,
    freq_hz: Sequence[float] | np.ndarray,
    yaw_amp_deg: Sequence[float] | np.ndarray,
    lift_amp_deg: Sequence[float] | np.ndarray,
    duty_factor: Optional[Sequence[float] | np.ndarray] = None,
    stance_lift_deg: Optional[Sequence[float] | np.ndarray] = None,
    phase_offsets: str | Sequence[str] | np.ndarray | None = None,
    n_steps: int = 2000,
    settle_steps: int = 50,
    warmup_steps: int = 100,
    granular_drag: bool = True,
    nconmax: Optional[int] = None,
    njmax: Optional[int] = None,
    graph_chunk: int = 50,
    device: Optional[str] = None,
    record_qpos_every: int = 0,
) -> Tuple[List[Dict[str, float]], Dict]:
    """Run `B` gait configurations in parallel on the GPU; returns (per-world metrics, backend info).

    `record_qpos_every > 0` copies every world's qpos to the host every that many steps (use a
    multiple of `graph_chunk`) into `info["qpos_frames"]` (frames, B, nq) for visualisation;
    the extra syncs make `env_steps_per_s` unrepresentative for such runs.
    """
    if wp is None:
        raise ImportError("MuJoCo Warp backend requires `pip install mujoco-warp` (warp-lang + CUDA GPU).")
    import mujoco
    import mujoco_warp as mjw

    scene_path = Path(scene_path)
    freq = np.asarray(freq_hz, dtype=np.float32).reshape(-1)
    batch = int(freq.shape[0])
    params = {
        "freq": freq,
        "yaw": _as_batch(yaw_amp_deg, batch, 11.0),
        "lift": _as_batch(lift_amp_deg, batch, 24.0),
        "duty": _as_batch(duty_factor, batch, 0.52),
        "st_lift": _as_batch(stance_lift_deg, batch, -2.0),
        "offs": resolve_phase_offsets(phase_offsets, batch),
        "yaw_sign": np.asarray(yaw_sign_array(), dtype=np.float32),
    }
    yaw_lo, yaw_hi, lift_lo, lift_hi = joint_limit_arrays()
    params["yaw_lo"], params["yaw_hi"] = yaw_lo, yaw_hi

    mjm, mjd = settled_model_and_data(scene_path, settle_steps)
    idx = model_indices(mjm)
    dt = float(mjm.opt.timestep)
    nconmax = int(nconmax or max(32, 4 * int(mjd.ncon) + 8))
    njmax = int(njmax or max(192, 4 * int(mjd.nefc) + 32))
    cfg = {
        "batch": batch,
        "dt": dt,
        "inv_dt": 1.0 / dt,
        "lift_lo": float(lift_lo),
        "lift_hi": float(lift_hi),
        "k_drag": float(scene_granular_drag_k(scene_path)) if granular_drag else 0.0,
        "warmup": int(warmup_steps),
        "nu": int(mjm.nu),
        "foot_r": float(SCUTTLE_CONFIG.foot_radius_m),
        "stance_n": float(STANCE_TOUCH_N),
    }
    n_metric = max(0, n_steps - warmup_steps)

    with wp.ScopedDevice(device):
        t0 = time.perf_counter()
        m = mjw.put_model(mjm)
        # Warm-up on a throwaway batch: compiles/loads every kernel outside the timed run.
        d_w = mjw.put_data(mjm, mjd, nworld=batch, nconmax=nconmax, njmax=njmax)
        b_w = _buffers(batch, n_metric, cfg["nu"], params, idx)
        _one_step(mjw, m, d_w, b_w, cfg)
        wp.synchronize()
        del d_w, b_w

        d = mjw.put_data(mjm, mjd, nworld=batch, nconmax=nconmax, njmax=njmax)
        b = _buffers(batch, n_metric, cfg["nu"], params, idx)
        wp.launch(_init_prev_xy_kernel, dim=(batch, 6), inputs=[b["foot_site"], d.site_xpos], outputs=[b["prev_xy"]])
        graph, capture_error = None, None
        if graph_chunk and graph_chunk > 0 and wp.get_device().is_cuda and n_steps >= graph_chunk:
            try:
                with wp.ScopedCapture() as capture:
                    for _ in range(graph_chunk):
                        _one_step(mjw, m, d, b, cfg)
                graph = capture.graph
            except Exception as exc:  # fall back to eager launches
                capture_error = f"{type(exc).__name__}: {exc}"
                d = mjw.put_data(mjm, mjd, nworld=batch, nconmax=nconmax, njmax=njmax)
                b = _buffers(batch, n_metric, cfg["nu"], params, idx)
                wp.launch(_init_prev_xy_kernel, dim=(batch, 6), inputs=[b["foot_site"], d.site_xpos], outputs=[b["prev_xy"]])
        wp.synchronize()
        setup_s = time.perf_counter() - t0

        frames: List[np.ndarray] = []
        done = 0

        def _maybe_record() -> None:
            if record_qpos_every > 0 and done % record_qpos_every == 0:
                frames.append(d.qpos.numpy().astype(np.float32).copy())

        _maybe_record()
        t1 = time.perf_counter()
        remaining = n_steps
        if graph is not None:
            for _ in range(n_steps // graph_chunk):
                wp.capture_launch(graph)
                done += graph_chunk
                _maybe_record()
            remaining = n_steps % graph_chunk
        for _ in range(remaining):
            _one_step(mjw, m, d, b, cfg)
            done += 1
            _maybe_record()
        wp.synchronize()
        run_s = time.perf_counter() - t1

        acc = b["acc"].numpy().astype(np.float64)
        servo = b["servo"].numpy().astype(np.float64)
        hist = b["hist"].numpy().astype(np.float64)
        qpos = d.qpos.numpy().astype(np.float64)
        steps_done = int(b["step"].numpy()[0])
        nefc_max = int(np.max(d.nefc.numpy())) if hasattr(d, "nefc") else -1
        nacon = int(d.nacon.numpy()[0]) if hasattr(d, "nacon") else -1
        naconmax = int(getattr(d, "naconmax", nconmax * batch))

    stall = float(SCUTTLE_CONFIG.servo.stall_torque_nm)
    duration = n_steps * dt
    x0 = float(mjd.qpos[0])
    n_t = max(1, n_metric)
    results: List[Dict[str, float]] = []
    p95 = np.percentile(hist[:n_metric], 95, axis=0) if n_metric > 0 else np.zeros(batch)
    for i in range(batch):
        n_st = max(1.0, acc[i, 8])
        diverged = bool(acc[i, 9] > 0 or not np.all(np.isfinite(qpos[i])))
        results.append(
            {
                "freq_hz": float(params["freq"][i]),
                "yaw_amp_deg": float(params["yaw"][i]),
                "lift_amp_deg": float(params["lift"][i]),
                "duty_factor": float(params["duty"][i]),
                "stance_lift_deg": float(params["st_lift"][i]),
                "forward_disp_mm": (qpos[i, 0] - x0) * 1000.0,
                "speed_mm_s": (qpos[i, 0] - x0) / duration * 1000.0,
                "lateral_drift_mm": (qpos[i, 1] - float(mjd.qpos[1])) * 1000.0,
                "mean_torso_z_mm": acc[i, 0] / n_steps * 1000.0,
                "min_torso_z_mm": acc[i, 1] * 1000.0,
                "mean_abs_roll_deg": acc[i, 2] / n_steps,
                "mean_abs_pitch_deg": acc[i, 3] / n_steps,
                "mean_stance_slip_mm_s": acc[i, 6] / n_st if acc[i, 8] > 0 else 0.0,
                "mean_sinkage_mm": acc[i, 7] / n_st if acc[i, 8] > 0 else 0.0,
                "mean_torque_pct_stall": acc[i, 4] / n_t / stall * 100.0,
                "p95_torque_pct_stall": float(p95[i]) / stall * 100.0,
                "peak_torque_pct_stall": acc[i, 5] / stall * 100.0,
                "max_servo_mean_torque_pct_stall": float(servo[i].max()) / n_t / stall * 100.0,
                "diverged": diverged,
            }
        )
    import mujoco_warp as _mjw_mod

    info = {
        "engine": "mujoco_warp",
        "mujoco_warp_version": getattr(_mjw_mod, "__version__", "unknown"),
        "warp_version": wp.config.version,
        "mujoco_version": mujoco.__version__,
        "device": str(wp.get_device(device)),
        "device_name": wp.get_device(device).name,
        "batch_size": batch,
        "steps_per_env": n_steps,
        "steps_executed": steps_done,
        "setup_compile_s": round(setup_s, 3),
        "run_s": round(run_s, 4),
        "env_steps_per_s": round(batch * n_steps / max(run_s, 1e-9), 1),
        "cuda_graph": graph is not None,
        "graph_chunk": graph_chunk if graph is not None else 0,
        "capture_error": capture_error,
        "nconmax_per_world": nconmax,
        "njmax_per_world": njmax,
        "max_nefc_final": nefc_max,
        "nacon_final": nacon,
        "naconmax": naconmax,
        "granular_drag_k": cfg["k_drag"],
    }
    if frames:
        info["qpos_frames"] = np.stack(frames)
        info["qpos_frame_dt_s"] = record_qpos_every * float(mjm.opt.timestep)
    return results, info
