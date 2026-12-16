"""Second-stage check for `tripod_short` (tile + ice) candidates: course, heading, torque.

Single-terrain 4 s trials miss heading drift that appears at the sand -> tile boundary on
`multi_terrain_course` (mixed contact: drag on sand legs, mu 0.28 on tile legs): the first
GPU pick (sweep cfg 94, yaw 14.1 deg) yawed to -59 deg and walked off the 1.6 m-wide course.
For every candidate this script records
  * oracle controller over the whole course: goal / fall, time, max |yaw|, max |y|;
  * C MuJoCo `run_gait_trial` on the full tile and ice scenes (speed, torque, slip);
  * 30 s straight-line heading drift on tile and ice;
and picks the fastest candidate (worst of tile/ice speed) that reaches the goal with
max |yaw| <= 15 deg and max |y| <= 100 mm, drifts <= 15 deg in 30 s, and keeps p95 <= 65 %
and worst-servo mean <= 36 % of MG90S stall on both terrains. MuJoCo simulation only.
Output: experiments/results/gpu_gait_sweep/course_check_tripod_short.json
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import replace

import numpy as np

from scuttle.config import REPO_ROOT
from scuttle.simulation import gaits
from scuttle.simulation.adaptive_controller import AdaptiveGaitController, ControllerMode
from scuttle.simulation.env import ScuttleSimEnv
from scuttle.simulation.evaluation import run_gait_trial
from scuttle.simulation.scenes import course_terrain_at_x

OUT = REPO_ROOT / "experiments" / "results" / "gpu_gait_sweep"
OLD = dict(cycle_hz=1.15, yaw_amp_deg=6.5, lift_amp_deg=18.0, stance_lift_deg=-2.0, duty_factor=0.55)
CFG94 = dict(cycle_hz=1.91, yaw_amp_deg=14.1, lift_amp_deg=18.2, stance_lift_deg=-3.8, duty_factor=0.50)


def straight_drift(scene: str, params: dict, seconds: float = 30.0) -> dict:
    preset = replace(gaits.GAIT_PRESETS["tripod_short"], **params)
    env = ScuttleSimEnv(scene=scene)
    st = env.reset(settle_steps=50)
    g = gaits.GaitGenerator(initial_preset=preset)
    x0, y0, m = float(st.base_pos_m[0]), float(st.base_pos_m[1]), 0.0
    for _ in range(int(seconds / env.dt)):
        st = env.step(g.targets_to_array(g.step(env.dt)))
        m = max(m, abs(yaw_deg(st.base_quat_wxyz)))
    env.close()
    return {"seconds": seconds, "x_mm": round(1000 * (float(st.base_pos_m[0]) - x0), 1),
            "y_mm": round(1000 * (float(st.base_pos_m[1]) - y0), 1), "max_abs_yaw_deg": round(m, 1)}


def passes(r: dict) -> bool:
    c, t = r["course_oracle"], r["single_terrain_cpu"]
    ok = c["reached_goal"] and c["max_abs_yaw_deg"] <= 15.0 and c["max_abs_y_mm"] <= 100.0
    ok &= all(d["max_abs_yaw_deg"] <= 15.0 for d in r["drift_30s"].values())
    ok &= all(v["p95_torque_pct_stall"] <= 65.0 and v["max_servo_mean_torque_pct_stall"] <= 36.0
              and not v["sim_instability_warnings"] for v in t.values())
    return bool(ok)


def yaw_deg(q) -> float:
    w, x, y, z = q
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def oracle_course(params: dict, max_time: float = 180.0) -> dict:
    base = gaits.GAIT_PRESETS["tripod_short"]
    gaits.GAIT_PRESETS["tripod_short"] = replace(base, **params)
    try:
        env = ScuttleSimEnv(scene="multi_terrain_course")
        ctrl = AdaptiveGaitController(mode=ControllerMode.ORACLE)
        st = env.reset(settle_steps=50)
        yaws, ys, out = [], [], {"reached_goal": False, "fell": False, "time_s": None}
        for k in range(int(max_time / env.dt)):
            st = env.get_state()
            if k % 25 == 0:
                ctrl.update_perception(oracle_terrain=course_terrain_at_x(float(st.base_pos_m[0]) + 0.14),
                                       imu_accel_z=st.imu_accel_m_s2[2])
            st = env.step(ctrl.step_action(env.dt))
            yaws.append(abs(yaw_deg(st.base_quat_wxyz)))
            ys.append(abs(float(st.base_pos_m[1])))
            if st.base_pos_m[2] < 0.045:
                out.update(fell=True, time_s=round((k + 1) * env.dt, 2))
                break
            if st.base_pos_m[0] >= 1.30:
                out.update(reached_goal=True, time_s=round((k + 1) * env.dt, 2))
                break
        out.update(max_abs_yaw_deg=round(float(np.max(yaws)), 1), max_abs_y_mm=round(1000 * float(np.max(ys)), 1),
                   final_x_m=round(float(st.base_pos_m[0]), 3))
        env.close()
        return out
    finally:
        gaits.GAIT_PRESETS["tripod_short"] = base


def main() -> None:
    cands = [("previous preset", OLD), ("sweep cfg 94 (first GPU pick)", CFG94)]
    by = {}
    with (OUT / "gait_sweep_warp_all.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["terrain"] in ("tile", "ice") and r["pattern"] == "tripod":
                by.setdefault(int(r["config_id"]), {})[r["terrain"]] = r
    pool = []
    for cid, t in by.items():
        if len(t) == 2 and all(t[x]["feasible"] == "True" for x in t) and float(t["tile"]["yaw_amp_deg"]) <= 10.0:
            pool.append((min(float(t[x]["speed_mm_s"]) for x in t), cid, t["tile"]))
    for _, cid, r in sorted(pool, reverse=True)[:4]:
        cands.append((f"sweep cfg {cid} (yaw <= 10 deg)", dict(cycle_hz=round(float(r["freq_hz"]), 2), yaw_amp_deg=round(float(r["yaw_amp_deg"]), 1),
                      lift_amp_deg=round(float(r["lift_amp_deg"]), 1), stance_lift_deg=round(float(r["stance_lift_deg"]), 1),
                      duty_factor=round(float(r["duty_factor"]), 2))))
    keys = ("speed_mm_s", "min_torso_z_mm", "mean_stance_slip_mm_s", "max_servo_mean_torque_pct_stall",
            "p95_torque_pct_stall", "sim_instability_warnings")
    rows = []
    for name, p in cands:
        preset = replace(gaits.GAIT_PRESETS["tripod_short"], **p)
        row = {"candidate": name, "params": p, "course_oracle": oracle_course(p),
               "single_terrain_cpu": {t: {k: run_gait_trial(t, preset)[k] for k in keys} for t in ("tile", "ice")},
               "drift_30s": {t: straight_drift(t, p) for t in ("tile", "ice")}}
        row["passes"] = passes(row)
        rows.append(row)
        sc = row["single_terrain_cpu"]
        print(f"{name:30s} course={row['course_oracle']} | tile v={sc['tile']['speed_mm_s']} p95={sc['tile']['p95_torque_pct_stall']} "
              f"| ice v={sc['ice']['speed_mm_s']} p95={sc['ice']['p95_torque_pct_stall']} | drift={row['drift_30s']} | pass={row['passes']}", flush=True)
    ok = [r for r in rows if r["passes"] and r["candidate"] != "previous preset"]
    chosen = max(ok, key=lambda r: min(v["speed_mm_s"] for v in r["single_terrain_cpu"].values())) if ok else None
    print("chosen:", chosen["candidate"] if chosen else None, chosen["params"] if chosen else "")
    (OUT / "course_check_tripod_short.json").write_text(json.dumps(
        {"label": "MuJoCo simulation (C MuJoCo, full scenes); oracle controller on multi_terrain_course",
         "rule": __doc__.split("and picks")[1].split("MuJoCo simulation only")[0].strip(),
         "runs": rows, "chosen": chosen["candidate"] if chosen else None}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
