"""Reference CPU MuJoCo gait-trial metrics shared by validation scripts and GPU sweeps.

The metric definitions here are the single source of truth: the MJX (JAX) and
MuJoCo Warp batched rollouts compute the same quantities so that GPU screening
results can be re-validated 1:1 on the reference C MuJoCo simulator.

Metric definitions (after a `warmup_steps` transient is discarded):
  - speed_mm_s: torso x displacement / trial duration.
  - mean/min torso z, mean |roll|, mean |pitch| from the free-joint quaternion.
  - mean_stance_slip_mm_s: horizontal speed of each foot site while that foot is
    loaded (touch > 0.2 N), averaged over all loaded foot-samples.
  - mean_sinkage_mm: penetration depth of loaded foot spheres below the surface
    plane z = 0 (r - z_center, clipped at 0), averaged over loaded foot-samples.
  - torque: per step the maximum |actuator force| over the 12 MG90S servos,
    reported as mean / p95 / peak in % of the 0.2157 N·m stall torque. The
    per-servo mean (worst servo) is reported as `max_servo_mean_torque_pct_stall`.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np

from scuttle.config import LEG_NAMES, SCUTTLE_CONFIG
from scuttle.simulation.env import ScuttleSimEnv
from scuttle.simulation.gaits import GaitGenerator, GaitPreset

STANCE_TOUCH_N = 0.2


def quat_to_roll_pitch_deg(q_wxyz: np.ndarray):
    """Return (roll, pitch) in degrees from a MuJoCo (w, x, y, z) quaternion."""
    w, x, y, z = map(float, q_wxyz)
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.degrees(math.atan2(sinr, cosr))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.degrees(math.asin(sinp))
    return roll, pitch


def run_gait_trial(
    scene: str,
    preset: str | GaitPreset,
    duration_s: float = 4.0,
    settle_steps: int = 50,
    warmup_steps: int = 100,
    granular_drag: bool = True,
) -> Dict[str, float | str]:
    """Run one open-loop gait on a terrain scene with the reference C MuJoCo engine."""
    env = ScuttleSimEnv(scene=scene, granular_drag=granular_drag)
    try:
        gait = GaitGenerator(initial_preset=preset)
        gait_name = preset.name if isinstance(preset, GaitPreset) else preset
        st0 = env.reset(settle_steps=settle_steps)
        x0 = float(st0.base_pos_m[0])
        steps = int(round(duration_s / env.dt))
        mj = env._mj
        site_ids = {
            leg: mj.mj_name2id(env.model, mj.mjtObj.mjOBJ_SITE, f"{leg}_foot_site") for leg in LEG_NAMES
        }
        geom_ids = {
            leg: mj.mj_name2id(env.model, mj.mjtObj.mjOBJ_GEOM, f"{leg}_foot_geom") for leg in LEG_NAMES
        }
        foot_r = SCUTTLE_CONFIG.foot_radius_m
        prev_site_xy = {leg: env.data.site_xpos[sid][:2].copy() for leg, sid in site_ids.items()}

        zs, rolls, pitches, step_peak_torques, stance_slips, sinkages = [], [], [], [], [], []
        servo_abs_sum = np.zeros(12, dtype=float)
        n_torque = 0
        for k in range(steps):
            ctrl = gait.targets_to_array(gait.step(env.dt))
            st = env.step(ctrl)
            zs.append(float(st.base_pos_m[2]))
            r, p = quat_to_roll_pitch_deg(st.base_quat_wxyz)
            rolls.append(abs(r))
            pitches.append(abs(p))

            if k >= warmup_steps:
                forces = np.abs(np.asarray(env.data.actuator_force, dtype=float))
                step_peak_torques.append(float(forces.max()))
                servo_abs_sum += forces
                n_torque += 1

            for leg, sid in site_ids.items():
                cur_xy = env.data.site_xpos[sid][:2].copy()
                if st.foot_contact_n[leg] > STANCE_TOUCH_N and k >= warmup_steps:
                    slip_v = float(np.linalg.norm(cur_xy - prev_site_xy[leg])) / env.dt
                    stance_slips.append(slip_v * 1000.0)
                    z_c = float(env.data.geom_xpos[geom_ids[leg]][2])
                    sinkages.append(max(0.0, foot_r - z_c) * 1000.0)
                prev_site_xy[leg] = cur_xy

        xf = float(env.get_state().base_pos_m[0])
        # C MuJoCo auto-resets the state after NaN/Inf; flag it so callers never trust such a run.
        w = mj.mjtWarning
        n_warn = int(sum(env.data.warning[i].number for i in (w.mjWARN_BADQACC, w.mjWARN_BADQVEL, w.mjWARN_BADQPOS)))
        stall = SCUTTLE_CONFIG.servo.stall_torque_nm
        t_arr = np.asarray(step_peak_torques, dtype=float)
        servo_mean = servo_abs_sum / max(1, n_torque)
        return {
            "terrain": scene,
            "gait": gait_name,
            "duration_s": duration_s,
            "forward_disp_mm": round((xf - x0) * 1000.0, 2),
            "speed_mm_s": round(((xf - x0) / duration_s) * 1000.0, 2),
            "mean_torso_z_mm": round(float(np.mean(zs)) * 1000.0, 2),
            "min_torso_z_mm": round(float(np.min(zs)) * 1000.0, 2),
            "mean_abs_roll_deg": round(float(np.mean(rolls)), 2),
            "mean_abs_pitch_deg": round(float(np.mean(pitches)), 2),
            "mean_stance_slip_mm_s": round(float(np.mean(stance_slips)) if stance_slips else 0.0, 2),
            "mean_sinkage_mm": round(float(np.mean(sinkages)) if sinkages else 0.0, 3),
            "mean_torque_pct_stall": round(float(np.mean(t_arr) / stall) * 100.0, 1),
            "p95_torque_pct_stall": round(float(np.percentile(t_arr, 95) / stall) * 100.0, 1),
            "peak_torque_pct_stall": round(float(np.max(t_arr) / stall) * 100.0, 1),
            "max_servo_mean_torque_pct_stall": round(float(servo_mean.max() / stall) * 100.0, 1),
            "sim_instability_warnings": n_warn,
        }
    finally:
        env.close()
