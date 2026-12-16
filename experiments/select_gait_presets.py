"""Pick margin-safe replacements for GAIT_PRESETS from the GPU sweep, re-validated on C MuJoCo.

For every preset, only configs with the preset's own phase pattern are considered, on
the terrain(s) the preset is mapped to in `TERRAIN_TO_GAIT`. A candidate must be
GPU-feasible with margin (p95 per-step max |tau| <= 65 % stall, worst-servo mean
<= 36 % stall) on every mapped terrain; the fastest few (by worst-terrain speed) are
re-run with `run_gait_trial` on the full mesh scenes. A preset is replaced only if the
CPU result meets the same margin on all its terrains AND either the current preset
violates the MG90S budget there or the candidate is >= 10 % faster on every terrain.

MuJoCo simulation only. Output: experiments/results/gpu_gait_sweep/preset_selection.json
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict

from scuttle.config import REPO_ROOT
from scuttle.simulation.adaptive_controller import TERRAIN_TO_GAIT
from scuttle.simulation.evaluation import run_gait_trial
from scuttle.simulation.gaits import GAIT_PRESETS, PHASE_PATTERNS, GaitPreset

SWEEP = REPO_ROOT / "experiments" / "results" / "gpu_gait_sweep"
P95_MARGIN, WORST_MARGIN, CONT, DYN = 65.0, 36.0, 40.0, 70.0
TERRAINS = ("paving", "tile", "grass", "gravel", "sand", "ice")
PRESETS = ("tripod", "tripod_short", "tripod_high", "ripple", "wave")


def pattern_of(p: GaitPreset) -> str:
    return next(n for n, o in PHASE_PATTERNS.items() if all(abs(o[k] - p.phase_offsets[k]) < 1e-9 for k in o))


def ok(r, p95=DYN, worst=CONT, strict_lt=True) -> bool:
    good = r["min_torso_z_mm"] >= 70 and r["mean_abs_roll_deg"] <= 5 and r["mean_abs_pitch_deg"] <= 5 and r["speed_mm_s"] > 5
    good &= r["max_servo_mean_torque_pct_stall"] <= worst and (r["p95_torque_pct_stall"] < p95 if strict_lt else r["p95_torque_pct_stall"] <= p95)
    return bool(good and not r.get("sim_instability_warnings", 0) and not r.get("diverged", False))


def main() -> None:
    rows = defaultdict(dict)  # config_id -> terrain -> row
    with (SWEEP / "gait_sweep_warp_all.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            for k, v in r.items():
                try:
                    r[k] = float(v)
                except ValueError:
                    r[k] = {"True": True, "False": False}.get(v, v)
            r["config_id"] = int(r["config_id"])
            rows[r["config_id"]][r["terrain"]] = r
    out = {"criteria": {"gpu_and_cpu_margin": f"p95 <= {P95_MARGIN} %, worst-servo mean <= {WORST_MARGIN} %, min z >= 70 mm, |roll|,|pitch| <= 5 deg",
                        "replace_if": "current preset violates MG90S budget (worst-servo > 40 % or p95 >= 70 %) on a mapped terrain, or candidate >= 10 % faster on all"},
           "presets": {}}
    for name in PRESETS:
        cur = GAIT_PRESETS[name]
        terrains = [t for t in TERRAINS if TERRAIN_TO_GAIT.get(t) == name]
        if not terrains:
            continue
        pat = pattern_of(cur)
        cands = []
        for cid, by_t in rows.items():
            if any(t not in by_t for t in terrains):
                continue
            rs = [by_t[t] for t in terrains]
            if rs[0]["pattern"] != pat or not all(ok(r, P95_MARGIN, WORST_MARGIN, strict_lt=False) for r in rs):
                continue
            cands.append((min(r["speed_mm_s"] for r in rs), cid, rs[0]))
        cands.sort(reverse=True)
        current_cpu = {t: run_gait_trial(t, cur) for t in terrains}
        cur_violates = any(not ok(r) for r in current_cpu.values())
        tried, chosen = [], None
        for _, cid, r in cands[:4]:
            preset = GaitPreset(name=name, cycle_hz=round(r["freq_hz"], 2), yaw_amp_deg=round(r["yaw_amp_deg"], 1),
                                lift_amp_deg=round(r["lift_amp_deg"], 1), stance_lift_deg=round(r["stance_lift_deg"], 1),
                                duty_factor=round(r["duty_factor"], 2), phase_offsets=dict(cur.phase_offsets))
            cpu = {t: run_gait_trial(t, preset) for t in terrains}
            margin_ok = all(ok(c, P95_MARGIN, WORST_MARGIN, strict_lt=False) for c in cpu.values())
            faster = all(cpu[t]["speed_mm_s"] >= 1.10 * current_cpu[t]["speed_mm_s"] for t in terrains)
            accept = margin_ok and (cur_violates or faster)
            tried.append({"config_id": cid, "params": {k: getattr(preset, k) for k in ("cycle_hz", "yaw_amp_deg", "lift_amp_deg", "stance_lift_deg", "duty_factor")},
                          "cpu_full_scene": cpu, "accepted": accept})
            if accept:
                chosen = tried[-1]
                break
        out["presets"][name] = {"pattern": pat, "terrains": terrains, "n_gpu_margin_candidates": len(cands),
                                "current": {k: getattr(cur, k) for k in ("cycle_hz", "yaw_amp_deg", "lift_amp_deg", "stance_lift_deg", "duty_factor")},
                                "current_cpu_full_scene": current_cpu, "current_violates_budget": cur_violates,
                                "tried": tried, "chosen": chosen}
        c = chosen["params"] if chosen else None
        print(f"{name:12s} on {terrains}: current violates={cur_violates} | {len(cands)} GPU margin candidates | chosen={c}")
        for t in terrains:
            cc = current_cpu[t]
            line = f"   {t:7s} current v={cc['speed_mm_s']:6.1f} worst={cc['max_servo_mean_torque_pct_stall']:5.1f} p95={cc['p95_torque_pct_stall']:5.1f}"
            if chosen:
                n = chosen["cpu_full_scene"][t]
                line += f" -> new v={n['speed_mm_s']:6.1f} worst={n['max_servo_mean_torque_pct_stall']:5.1f} p95={n['p95_torque_pct_stall']:5.1f} slip={n['mean_stance_slip_mm_s']:6.1f} (was {cc['mean_stance_slip_mm_s']:6.1f})"
            print(line)
    (SWEEP / "preset_selection.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
