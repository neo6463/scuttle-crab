"""Large GPU-parallel gait sweep over the MJX terrain scenes + C MuJoCo re-validation.

Backends
--------
* ``warp`` (default): NVIDIA MuJoCo Warp, one CUDA world per gait config. Runs on
  native Windows / Linux with any CUDA GPU.
* ``mjx``: MuJoCo MJX on JAX (`batched_gait_rollout`). GPU on Linux/Colab with
  ``jax[cuda12]``; CPU-only on native Windows (slow, use small ``--batch``).

Pipeline
--------
1. Build one Sobol design of ``--batch`` configs (the 5 current presets first):
   pattern in {tripod, ripple, wave}, cycle 0.4-2.0 Hz, yaw 4-16 deg, lift 12-46 deg,
   duty per pattern, stance lift -8..0 deg.
2. Roll every config out for ``--duration`` s on each ``<terrain>_mjx`` scene.
3. Feasibility (MG90S budget from `SCUTTLE_CONFIG`): worst-servo time-mean |tau|
   <= 40 % stall (continuous) and 95th-percentile per-step max |tau| < 70 % stall
   (dynamic); min torso z >= 70 mm, mean |roll|,|pitch| <= 5 deg, |lateral drift|
   <= max(30 mm, 25 % of forward travel), speed > 5 mm/s. A *strict* flag also
   requires the mean of the per-step max |tau| (README column) <= 40 %.
4. Pareto front (speed up, stance slip down, worst-servo torque down) + plots.
5. Re-validate the fastest feasible GPU candidates and the current presets with the
   C MuJoCo reference (`run_gait_trial`) on the full mesh scenes, and check
   Warp-vs-C parity for the presets on the identical MJX scenes.

Every number is a MuJoCo simulation result (MJWarp/MJX on a GPU workstation, or C
MuJoCo on CPU); none are hardware measurements.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import qmc

from scuttle.config import REPO_ROOT, SCUTTLE_CONFIG, SIM_SCENES_DIR
from scuttle.simulation.adaptive_controller import TERRAIN_TO_GAIT
from scuttle.simulation.build_model import build_all_models
from scuttle.simulation.evaluation import run_gait_trial
from scuttle.simulation.gaits import GAIT_PRESETS, PHASE_PATTERNS, GaitPreset
from scuttle.simulation.scenes import build_all_scenes

OUT_DIR = REPO_ROOT / "experiments" / "results" / "gpu_gait_sweep"
TERRAINS = ("paving", "tile", "grass", "gravel", "sand", "ice")
PATTERNS = ("tripod", "ripple", "wave")
BASE_PRESETS = ("tripod", "tripod_short", "tripod_high", "ripple", "wave")
DUTY_RANGE = {"tripod": (0.50, 0.66), "ripple": (0.60, 0.78), "wave": (0.75, 0.90)}
RANGES = {"freq_hz": (0.4, 2.0), "yaw_amp_deg": (4.0, 16.0), "lift_amp_deg": (12.0, 46.0), "stance_lift_deg": (-8.0, 0.0)}
CONT_PCT = SCUTTLE_CONFIG.servo.continuous_torque_frac * 100.0
DYN_PCT = SCUTTLE_CONFIG.servo.dynamic_torque_frac * 100.0
MIN_Z_MM, MAX_TILT_DEG, MIN_SPEED = 70.0, 5.0, 5.0
PARAM_KEYS = ("freq_hz", "yaw_amp_deg", "lift_amp_deg", "duty_factor", "stance_lift_deg")


def preset_pattern(p: GaitPreset) -> str:
    for name, offs in PHASE_PATTERNS.items():
        if all(abs(offs[leg] - p.phase_offsets[leg]) < 1e-9 for leg in offs):
            return name
    return "custom"


def make_configs(n: int, seed: int) -> List[Dict]:
    rows: List[Dict] = []
    for name in BASE_PRESETS:
        p = GAIT_PRESETS[name]
        rows.append({"config_id": len(rows), "source": f"preset:{name}", "pattern": preset_pattern(p),
                     "freq_hz": p.cycle_hz, "yaw_amp_deg": p.yaw_amp_deg, "lift_amp_deg": p.lift_amp_deg,
                     "duty_factor": p.duty_factor, "stance_lift_deg": p.stance_lift_deg})
    m = int(np.ceil(np.log2(max(2, n))))
    u = qmc.Sobol(d=6, scramble=True, seed=seed).random_base2(m)[: max(0, n - len(rows))]

    def lerp(key, x):
        lo, hi = RANGES[key]
        return float(lo + (hi - lo) * x)

    for r in u:
        pat = PATTERNS[min(2, int(r[0] * 3))]
        dlo, dhi = DUTY_RANGE[pat]
        rows.append({"config_id": len(rows), "source": "sobol", "pattern": pat,
                     "freq_hz": lerp("freq_hz", r[1]), "yaw_amp_deg": lerp("yaw_amp_deg", r[2]),
                     "lift_amp_deg": lerp("lift_amp_deg", r[3]), "duty_factor": float(dlo + (dhi - dlo) * r[4]),
                     "stance_lift_deg": lerp("stance_lift_deg", r[5])})
    return rows[:n]


def feasibility(m: Dict) -> Dict[str, bool]:
    drift_ok = not np.isfinite(m.get("lateral_drift_mm", np.nan)) or abs(m["lateral_drift_mm"]) <= max(30.0, 0.25 * abs(m["forward_disp_mm"]))
    basic = (not m.get("diverged", False)) and m["min_torso_z_mm"] >= MIN_Z_MM and m["mean_abs_roll_deg"] <= MAX_TILT_DEG \
        and m["mean_abs_pitch_deg"] <= MAX_TILT_DEG and m["speed_mm_s"] > MIN_SPEED and drift_ok
    torque = m["max_servo_mean_torque_pct_stall"] <= CONT_PCT and m["p95_torque_pct_stall"] < DYN_PCT
    return {"feasible": bool(basic and torque), "feasible_strict": bool(basic and torque and m["mean_torque_pct_stall"] <= CONT_PCT)}


def pareto_mask(rows: List[Dict]) -> np.ndarray:
    """Non-dominated set: maximize speed, minimize slip and worst-servo mean torque."""
    if not rows:
        return np.zeros(0, dtype=bool)
    f = np.array([[-r["speed_mm_s"], r["mean_stance_slip_mm_s"], r["max_servo_mean_torque_pct_stall"]] for r in rows])
    keep = np.ones(len(rows), dtype=bool)
    for i in range(len(rows)):
        dom = np.all(f <= f[i], axis=1) & np.any(f < f[i], axis=1)
        keep[i] = not dom.any()
    return keep


def rollout(backend: str, scene: Path, cfgs: List[Dict], n_steps: int):
    arr = {k: np.array([c[k] for c in cfgs], dtype=np.float32) for k in PARAM_KEYS}
    pats = [c["pattern"] for c in cfgs]
    if backend == "warp":
        from scuttle.simulation.warp_rollout import batched_gait_rollout_warp

        return batched_gait_rollout_warp(scene, arr["freq_hz"], arr["yaw_amp_deg"], arr["lift_amp_deg"],
                                         arr["duty_factor"], arr["stance_lift_deg"], pats, n_steps=n_steps)
    from scuttle.simulation.mjx_rollout import batched_gait_rollout

    res, info = batched_gait_rollout(scene, arr["freq_hz"], arr["yaw_amp_deg"], arr["lift_amp_deg"], n_steps=n_steps,
                                     duty_factor=arr["duty_factor"], stance_lift_deg=arr["stance_lift_deg"], phase_offsets=pats)
    out = []
    for r in res:
        d = r.to_dict()
        out.append({**{k: d[k] for k in PARAM_KEYS}, "forward_disp_mm": d["forward_disp_m"] * 1e3, "speed_mm_s": d["mean_speed_m_s"] * 1e3,
                    "lateral_drift_mm": float("nan"), "mean_torso_z_mm": d["mean_torso_z_m"] * 1e3, "min_torso_z_mm": d["min_torso_z_m"] * 1e3,
                    **{k: d[k] for k in ("mean_abs_roll_deg", "mean_abs_pitch_deg", "mean_stance_slip_mm_s", "mean_sinkage_mm",
                                         "mean_torque_pct_stall", "p95_torque_pct_stall", "peak_torque_pct_stall",
                                         "max_servo_mean_torque_pct_stall")},
                    "diverged": not np.isfinite(d["forward_disp_m"])})
    return out, {"engine": "mjx", **info}


def to_preset(row: Dict, name: str) -> GaitPreset:
    return GaitPreset(name=name, cycle_hz=round(row["freq_hz"], 3), yaw_amp_deg=round(row["yaw_amp_deg"], 2),
                      lift_amp_deg=round(row["lift_amp_deg"], 2), stance_lift_deg=round(row["stance_lift_deg"], 2),
                      duty_factor=round(row["duty_factor"], 3), phase_offsets=dict(PHASE_PATTERNS[row["pattern"]]))


def cpu_trial(scene: str, preset: GaitPreset, duration: float) -> Dict:
    t0 = time.perf_counter()
    r = run_gait_trial(scene, preset, duration_s=duration)
    r["wall_s"] = round(time.perf_counter() - t0, 2)
    r["diverged"] = r.get("sim_instability_warnings", 0) > 0
    r.update(feasibility({**r, "lateral_drift_mm": float("nan")}))
    return r


def plot_pareto(all_rows: Dict[str, List[Dict]], path: Path, backend: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6), sharey=False)
    for ax, terrain in zip(axes.ravel(), TERRAINS):
        rows = all_rows[terrain]
        tq = np.array([r["max_servo_mean_torque_pct_stall"] for r in rows])
        sp = np.array([r["speed_mm_s"] for r in rows])
        sl = np.array([r["mean_stance_slip_mm_s"] for r in rows])
        feas = np.array([r["feasible"] for r in rows])
        par = np.array([r["pareto"] for r in rows])
        ax.scatter(tq[~feas], sp[~feas], s=6, c="#BBBBBB", label="infeasible", rasterized=True)
        sc = ax.scatter(tq[feas], sp[feas], s=12, c=sl[feas], cmap="viridis_r", label="feasible", rasterized=True)
        ax.scatter(tq[par], sp[par], s=34, facecolors="none", edgecolors="#C0392B", linewidths=1.0, label="Pareto (feasible)")
        for r in rows:
            if r["source"].startswith("preset:"):
                ax.scatter(r["max_servo_mean_torque_pct_stall"], r["speed_mm_s"], marker="*", s=130, c="#E67E22", edgecolors="k", linewidths=0.6, zorder=5)
                ax.annotate(r["source"][7:], (r["max_servo_mean_torque_pct_stall"], r["speed_mm_s"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.axvline(CONT_PCT, ls="--", c="k", lw=0.8)
        ax.set_title(f"{terrain}_mjx: {feas.sum()} / {len(rows)} feasible")
        ax.set_xlabel("worst-servo mean |torque| (% stall)")
        ax.set_ylabel("forward speed (mm/s)")
        if feas.any():
            fig.colorbar(sc, ax=ax, label="stance slip (mm/s)", fraction=0.046)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"SCUTTLE gait sweep ({backend}, MuJoCo simulation) - stars: current presets, dashed: 40 % continuous budget")
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("warp", "mjx"), default="warp")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--duration", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--terrains", nargs="*", default=list(TERRAINS))
    ap.add_argument("--validate-top", type=int, default=4, help="GPU candidates per terrain re-run on CPU MuJoCo")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    build_all_models()
    build_all_scenes()
    args.out.mkdir(parents=True, exist_ok=True)
    cfgs = make_configs(args.batch, args.seed)
    n_steps = int(round(args.duration / 0.002))
    all_rows: Dict[str, List[Dict]] = {}
    infos: Dict[str, Dict] = {}
    for terrain in args.terrains:
        scene = SIM_SCENES_DIR / f"{terrain}_mjx.xml"
        t0 = time.perf_counter()
        res, info = rollout(args.backend, scene, cfgs, n_steps)
        info["wall_s"] = round(time.perf_counter() - t0, 2)
        rows = []
        for c, r in zip(cfgs, res):
            row = {"terrain": terrain, **c, **{k: v for k, v in r.items() if k not in PARAM_KEYS}}
            row.update(feasibility(row))
            rows.append(row)
        feas_idx = [i for i, r in enumerate(rows) if r["feasible"]]
        mask = pareto_mask([rows[i] for i in feas_idx])
        for r in rows:
            r["pareto"] = False
        for j, i in enumerate(feas_idx):
            rows[i]["pareto"] = bool(mask[j])
        all_rows[terrain], infos[terrain] = rows, info
        print(f"{terrain:7s}: {info.get('env_steps_per_s', float('nan')):>12,.0f} env-steps/s, {len(feas_idx)}/{len(rows)} feasible "
              f"({sum(r['feasible_strict'] for r in rows)} strict), wall {info['wall_s']} s")

    csv_path = args.out / f"gait_sweep_{args.backend}_all.csv"
    keys = list(next(iter(all_rows.values()))[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for rows in all_rows.values():
            for r in rows:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    # --- CPU (C MuJoCo) re-validation on full mesh scenes + Warp/C parity on MJX scenes ---
    summary_terrains = {}
    parity = []
    for terrain, rows in all_rows.items():
        feas = sorted((r for r in rows if r["feasible"]), key=lambda r: -r["speed_mm_s"])
        cands = feas[: args.validate_top]
        validated = []
        for r in cands:
            cpu = cpu_trial(terrain, to_preset(r, f"cand_{terrain}_{r['config_id']}"), args.duration)
            validated.append({"config_id": r["config_id"], "pattern": r["pattern"], **{k: round(r[k], 3) for k in PARAM_KEYS},
                              "gpu_speed_mm_s": round(r["speed_mm_s"], 2), "gpu_worst_servo_pct": round(r["max_servo_mean_torque_pct_stall"], 1),
                              "cpu_full_scene": cpu})
        current_name = TERRAIN_TO_GAIT.get(terrain, "tripod")
        current_cpu = cpu_trial(terrain, GAIT_PRESETS[current_name], args.duration)
        for r in rows:
            if r["source"].startswith("preset:"):
                name = r["source"][7:]
                ref = cpu_trial(f"{terrain}_mjx", GAIT_PRESETS[name], args.duration)
                parity.append({"terrain": terrain, "preset": name,
                               **{f"{args.backend}_{k}": round(r[k], 2) for k in ("speed_mm_s", "mean_torso_z_mm", "mean_stance_slip_mm_s", "mean_torque_pct_stall", "max_servo_mean_torque_pct_stall")},
                               **{f"cpu_{k}": ref[k] for k in ("speed_mm_s", "mean_torso_z_mm", "mean_stance_slip_mm_s", "mean_torque_pct_stall", "max_servo_mean_torque_pct_stall")}})
        best_valid = next((v for v in validated if v["cpu_full_scene"]["feasible"]), None)
        summary_terrains[terrain] = {
            "n_configs": len(rows),
            "n_feasible": sum(r["feasible"] for r in rows),
            "n_feasible_strict": sum(r["feasible_strict"] for r in rows),
            "n_pareto": sum(r["pareto"] for r in rows),
            "presets_on_gpu": {r["source"][7:]: {k: round(r[k], 2) for k in ("speed_mm_s", "max_servo_mean_torque_pct_stall", "mean_torque_pct_stall", "p95_torque_pct_stall", "mean_stance_slip_mm_s")} | {"feasible": r["feasible"]}
                               for r in rows if r["source"].startswith("preset:")},
            "current_mapped_preset": current_name,
            "current_preset_cpu_full_scene": current_cpu,
            "gpu_candidates_cpu_validated": validated,
            "best_cpu_validated_candidate": best_valid,
            "backend_info": infos[terrain],
        }

    summary = {
        "benchmark": "SCUTTLE open-loop gait sweep - MuJoCo SIMULATION (GPU workstation), not hardware",
        "backend": args.backend,
        "host": {"platform": platform.platform(), "python": platform.python_version()},
        "design": {"batch": args.batch, "duration_s": args.duration, "seed": args.seed, "sampler": "scrambled Sobol (scipy.stats.qmc)",
                   "ranges": RANGES, "duty_ranges": DUTY_RANGE, "patterns": PATTERNS, "base_presets": BASE_PRESETS},
        "constraints": {"continuous": f"worst-servo time-mean |tau| <= {CONT_PCT:.0f} % stall", "dynamic": f"p95 per-step max |tau| < {DYN_PCT:.0f} % stall",
                        "strict_extra": f"mean per-step max |tau| <= {CONT_PCT:.0f} % stall", "min_torso_z_mm": MIN_Z_MM,
                        "max_mean_abs_roll_pitch_deg": MAX_TILT_DEG, "min_speed_mm_s": MIN_SPEED, "lateral_drift": "<= max(30 mm, 25 % forward)",
                        "stall_torque_nm": SCUTTLE_CONFIG.servo.stall_torque_nm},
        "terrains": summary_terrains,
        "parity_presets_gpu_vs_cpu_same_mjx_scene": parity,
        "csv": csv_path.name,
    }
    (args.out / f"gait_sweep_{args.backend}_summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    plot_pareto(all_rows, args.out / f"gait_sweep_{args.backend}_pareto.png", args.backend)
    print(f"Saved {csv_path} and summary/pareto to {args.out}")


if __name__ == "__main__":
    main()
