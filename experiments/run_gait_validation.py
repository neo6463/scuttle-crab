"""Reproducible MuJoCo gait validation across terrains and fault-tolerant modes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

from scuttle.config import LEG_NAMES, SCUTTLE_CONFIG
from scuttle.simulation.adaptive_controller import AdaptiveGaitController, ControllerMode, TERRAIN_TO_GAIT
from scuttle.simulation.build_model import build_all_models
from scuttle.simulation.env import ScuttleSimEnv
from scuttle.simulation.gaits import GaitGenerator
from scuttle.simulation.scenes import build_all_scenes

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _quat_to_roll_pitch_deg(q_wxyz: np.ndarray):
    w, x, y, z = map(float, q_wxyz)
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.degrees(math.atan2(sinr, cosr))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.degrees(math.asin(sinp))
    return roll, pitch


def run_single_terrain(scene: str, gait_name: str, duration_s: float = 4.0) -> Dict[str, float | str]:
    env = ScuttleSimEnv(scene=scene)
    try:
        gait = GaitGenerator(initial_preset=gait_name)
        st0 = env.reset(settle_steps=50)
        x0 = float(st0.base_pos_m[0])
        steps = int(round(duration_s / env.dt))
        zs, rolls, pitches, step_peak_torques, stance_slips = [], [], [], [], []
        site_ids = {
            leg: env._mj.mj_name2id(env.model, env._mj.mjtObj.mjOBJ_SITE, f"{leg}_foot_site")
            for leg in LEG_NAMES
        }
        prev_site_xy = {leg: env.data.site_xpos[sid][:2].copy() for leg, sid in site_ids.items()}

        for k in range(steps):
            ctrl = gait.targets_to_array(gait.step(env.dt))
            st = env.step(ctrl)
            zs.append(float(st.base_pos_m[2]))
            r, p = _quat_to_roll_pitch_deg(st.base_quat_wxyz)
            rolls.append(abs(r))
            pitches.append(abs(p))

            # Skip initial 0.2 s settling transient when reporting steady-state torque
            if k >= 100:
                max_t = max(max(abs(yt), abs(lt)) for yt, lt in st.actuator_torque_nm.values())
                step_peak_torques.append(max_t)

            for leg, sid in site_ids.items():
                cur_xy = env.data.site_xpos[sid][:2].copy()
                if st.foot_contact_n[leg] > 0.2 and k >= 100:
                    slip_v = float(np.linalg.norm(cur_xy - prev_site_xy[leg])) / env.dt
                    stance_slips.append(slip_v * 1000.0)
                prev_site_xy[leg] = cur_xy

        xf = float(env.get_state().base_pos_m[0])
        stall = SCUTTLE_CONFIG.servo.stall_torque_nm
        t_arr = np.asarray(step_peak_torques, dtype=float)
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
            "mean_torque_pct_stall": round(float(np.mean(t_arr) / stall) * 100.0, 1),
            "p95_torque_pct_stall": round(float(np.percentile(t_arr, 95) / stall) * 100.0, 1),
            "peak_torque_pct_stall": round(float(np.max(t_arr) / stall) * 100.0, 1),
        }
    finally:
        env.close()


def _oracle_terrain_at_x(x_m: float) -> str:
    if x_m < 0.20:
        return "paving"
    if x_m < 0.55:
        return "grass"
    if x_m < 0.90:
        return "sand"
    return "tile"


def run_course_comparison(duration_s: float = 22.0) -> List[Dict[str, float | str]]:
    out = []
    for mode in (ControllerMode.FIXED_TRIPOD, ControllerMode.ORACLE):
        env = ScuttleSimEnv(scene="multi_terrain_course")
        try:
            ctrl_mgr = AdaptiveGaitController(mode=mode)
            st0 = env.reset(settle_steps=50)
            x0 = float(st0.base_pos_m[0])
            steps = int(round(duration_s / env.dt))
            switches = 0
            last_gait = ctrl_mgr.last_status.active_gait
            rolls, pitches, gaits_seen = [], [], [last_gait]
            for k in range(steps):
                st = env.get_state()
                if k % 25 == 0:
                    terr = _oracle_terrain_at_x(float(st.base_pos_m[0]) + 0.14)
                    status = ctrl_mgr.update_perception(oracle_terrain=terr, imu_accel_z=st.imu_accel_m_s2[2])
                    if status.active_gait != last_gait:
                        switches += 1
                        last_gait = status.active_gait
                        gaits_seen.append(last_gait)
                act = ctrl_mgr.step_action(env.dt)
                st = env.step(act)
                r, p = _quat_to_roll_pitch_deg(st.base_quat_wxyz)
                rolls.append(abs(r))
                pitches.append(abs(p))

            xf = float(env.get_state().base_pos_m[0])
            out.append(
                {
                    "mode": mode.value,
                    "duration_s": duration_s,
                    "forward_disp_mm": round((xf - x0) * 1000.0, 2),
                    "speed_mm_s": round(((xf - x0) / duration_s) * 1000.0, 2),
                    "gait_switches": switches,
                    "gaits_sequence": gaits_seen,
                    "mean_abs_roll_deg": round(float(np.mean(rolls)), 2),
                    "mean_abs_pitch_deg": round(float(np.mean(pitches)), 2),
                }
            )
        finally:
            env.close()
    return out


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    build_all_models()
    build_all_scenes()

    terrains = ("paving", "tile", "grass", "gravel", "sand", "ice")
    trials = []
    for terr in terrains:
        trials.append(run_single_terrain(terr, "tripod"))
        matched = TERRAIN_TO_GAIT[terr]
        if matched != "tripod":
            trials.append(run_single_terrain(terr, matched))
    trials.append(run_single_terrain("paving", "crawl_4leg"))

    course = run_course_comparison(duration_s=22.0)
    payload = {"single_terrain_trials": trials, "multi_terrain_course": course}
    json_path = RESULTS_DIR / "gait_validation.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    labels = [f"{r['terrain']}\n({r['gait']})" for r in trials]
    speeds = [float(r["speed_mm_s"]) for r in trials]
    mean_t = [float(r["mean_torque_pct_stall"]) for r in trials]
    p95_t = [float(r["p95_torque_pct_stall"]) for r in trials]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.2), sharex=True)
    x = np.arange(len(labels))
    ax1.bar(x, speeds, color="#2A7B76")
    ax1.set_ylabel("Forward Speed (mm/s)")
    ax1.set_title("SCUTTLE v3 MuJoCo Locomotion Validation Across Terrains & Gaits")
    ax1.grid(axis="y", alpha=0.3)

    w = 0.38
    ax2.bar(x - w / 2, mean_t, width=w, color="#1F3A5F", label="Mean Actuator Torque")
    ax2.bar(x + w / 2, p95_t, width=w, color="#4C72B0", label="P95 Actuator Torque")
    ax2.axhline(40.0, color="#2A7B76", linestyle="--", label="40% Continuous Target")
    ax2.axhline(70.0, color="#C85A32", linestyle="--", label="70% Dynamic Limit")
    ax2.set_ylabel("MG90S Torque (% of 2.2 kgf·cm Stall)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper right", ncol=2, fontsize=8)

    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "gait_validation.png", dpi=150)
    plt.close(fig)
    print(f"Saved {json_path} and gait_validation.png")


if __name__ == "__main__":
    main()
