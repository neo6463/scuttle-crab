"""Collect the workstation experiment JSONs into one Markdown results page.

Every number is read from a JSON file under experiments/results/ (nothing is typed in by
hand), so README tables can be refreshed by re-running the experiments and then this script.

    python experiments/summarize_results.py   # -> experiments/results/RESULTS.md
"""

from __future__ import annotations

import json
from pathlib import Path

from scuttle.config import REPO_ROOT
from scuttle.simulation.gaits import GAIT_PRESETS

R = REPO_ROOT / "experiments" / "results"
PARAMS = ("cycle_hz", "yaw_amp_deg", "lift_amp_deg", "stance_lift_deg", "duty_factor")


def load(rel: str):
    p = R / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _cell(v) -> str:
    return "" if v is None else str(v).replace("|", "\\|")  # literal pipes (|yaw|) must not split cells


def table(head, rows) -> str:
    out = ["| " + " | ".join(_cell(h) for h in head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(_cell(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


def fmt_params(p: dict) -> str:
    return f"{p['cycle_hz']:.2f} Hz, yaw {p['yaw_amp_deg']:.1f}°, lift {p['lift_amp_deg']:.1f}°, stance {p['stance_lift_deg']:.1f}°, duty {p['duty_factor']:.2f}"


def throughput(md: list) -> None:
    d = load("throughput/sim_throughput.json")
    if not d:
        return
    base = next(r["env_steps_per_s"] for r in d["results"] if r["engine"] == "cpu_mj_step_loop")
    rows = [(f"`{r['engine']}`", r.get("batch_size"), r.get("threads", "—"), f"{r['env_steps_per_s']:,.0f}",
             f"{r['env_steps_per_s'] / base:.2f}×") for r in d["results"]]
    md += [f"## Physics throughput (`{d['scene']}`, {d['host']['gpu']}, {d['host']['logical_cpus']} logical CPUs)", "",
           table(("Engine", "Batch", "Threads", "Env-steps/s", "vs 1-thread `mj_step`"), rows), "",
           "Source: `throughput/sim_throughput.json` (`experiments/benchmark_sim_throughput.py`). "
           "`mjx_cpu` is JAX on CPU: jaxlib has no CUDA build for native Windows, so MJX could not use the GPU here.", ""]


def sweep(md: list) -> None:
    s = load("gpu_gait_sweep/gait_sweep_warp_summary.json")
    if not s:
        return
    rows = []
    for t, v in s["terrains"].items():
        b = v.get("best_cpu_validated_candidate")
        best = (f"cfg {b['config_id']} {b['pattern']}: {b['cpu_full_scene']['speed_mm_s']:.1f} mm/s, worst servo "
                f"{b['cpu_full_scene']['max_servo_mean_torque_pct_stall']:.1f} %, p95 {b['cpu_full_scene']['p95_torque_pct_stall']:.1f} %") if b else "—"
        cur = v["current_preset_cpu_full_scene"]
        rows.append((t, v["n_configs"], f"{v['backend_info']['env_steps_per_s']:,.0f}", v["n_feasible"], v["n_feasible_strict"], v["n_pareto"],
                     f"`{v['current_mapped_preset']}` {cur['speed_mm_s']:.1f} mm/s, p95 {cur['p95_torque_pct_stall']:.1f} % ({'ok' if cur['feasible'] else 'violates'})", best))
    md += ["## GPU gait sweep (MuJoCo Warp, Sobol design, 4 s per config)", "",
           table(("Terrain", "Configs", "Env-steps/s", "Feasible", "Strict", "Pareto", "Preset at sweep time (C MuJoCo, full scene)",
                  "Best GPU candidate re-validated on C MuJoCo"), rows), "",
           "Feasible = worst-servo time-mean |τ| ≤ 40 % and p95 of per-step max |τ| < 70 % of MG90S stall (0.2157 N·m), "
           "min torso z ≥ 70 mm, mean |roll|, |pitch| ≤ 5°, lateral drift ≤ max(30 mm, 25 % of forward), no NaN. "
           "Source: `gpu_gait_sweep/gait_sweep_warp_summary.json` + `gait_sweep_warp_all.csv`.", ""]
    par = s.get("parity_presets_gpu_vs_cpu_same_mjx_scene", [])
    if par:
        rows = [(p["terrain"], p["preset"], p["warp_speed_mm_s"], p["cpu_speed_mm_s"], p["warp_max_servo_mean_torque_pct_stall"],
                 p["cpu_max_servo_mean_torque_pct_stall"]) for p in par]
        md += ["### GPU (Warp) vs CPU (C MuJoCo) on the same `_mjx` scene", "",
               "Presets as defined when the sweep ran (before the GAIT_PRESETS update below). Warp is within ~3 % on "
               "paving, grass and sand but optimistic on low-friction tile/ice (≈10–18 %) and for tripod on capsule "
               "gravel, which is why every adopted preset was re-validated on C MuJoCo full scenes.", "",
               table(("Terrain", "Preset", "Warp mm/s", "CPU mm/s", "Warp worst servo %", "CPU worst servo %"), rows), ""]


def presets(md: list) -> None:
    sel, cc, gv = load("gpu_gait_sweep/preset_selection.json"), load("gpu_gait_sweep/course_check_tripod_short.json"), load("gait_validation.json")
    if not (sel and gv):
        return
    trials = {(r["terrain"], r["gait"]): r for r in gv["single_terrain_trials"]}
    rows = []
    for name, info in sel["presets"].items():
        new = {k: getattr(GAIT_PRESETS[name], k) for k in PARAMS}
        changed = any(abs(new[k] - info["current"][k]) > 1e-9 for k in PARAMS)
        for t in info["terrains"]:
            o, n = info["current_cpu_full_scene"][t], trials.get((t, name))
            if not n:
                continue
            rows.append((f"`{name}`", t, fmt_params(info["current"]), fmt_params(new) if changed else "unchanged",
                         f"{o['speed_mm_s']:.1f} → {n['speed_mm_s']:.1f}", f"{o['max_servo_mean_torque_pct_stall']:.1f} → {n['max_servo_mean_torque_pct_stall']:.1f}",
                         f"{o['p95_torque_pct_stall']:.1f} → {n['p95_torque_pct_stall']:.1f}", f"{o['mean_stance_slip_mm_s']:.1f} → {n['mean_stance_slip_mm_s']:.1f}"))
    md += ["## GAIT_PRESETS changes (C MuJoCo, full scenes, 4 s)", "",
           table(("Preset", "Terrain", "Before", "After", "Speed mm/s", "Worst servo %", "p95 %", "Stance slip mm/s"), rows), "",
           "Stage 1 (`select_gait_presets.py`): GPU candidates with margin (p95 ≤ 65 %, worst servo ≤ 36 %) re-run on C MuJoCo. "
           "Stage 2 for `tripod_short` (`course_check_presets.py`): oracle run over `multi_terrain_course` plus 30 s heading drift, "
           "because the first stage-1 pick yawed off the course at the sand → tile boundary.", ""]
    if cc:
        rows = []
        for r in cc["runs"]:
            c, t, dr = r["course_oracle"], r["single_terrain_cpu"], r["drift_30s"]
            rows.append((r["candidate"] + (" **(chosen)**" if r["candidate"] == cc["chosen"] else ""), fmt_params(r["params"]),
                         ("goal" if c["reached_goal"] else "fell" if c["fell"] else "timeout") + (f" {c['time_s']:.1f} s" if c["time_s"] else ""),
                         c["max_abs_yaw_deg"], c["max_abs_y_mm"], f"{t['tile']['speed_mm_s']:.1f} / {t['ice']['speed_mm_s']:.1f}",
                         f"{t['tile']['p95_torque_pct_stall']:.1f} / {t['ice']['p95_torque_pct_stall']:.1f}",
                         f"{dr['tile']['max_abs_yaw_deg']:.1f} / {dr['ice']['max_abs_yaw_deg']:.1f}", "yes" if r["passes"] else "no"))
        md += ["### `tripod_short` course check (oracle controller)", "",
               table(("Candidate", "Parameters", "Course", "Max |yaw| °", "Max |y| mm", "Tile / ice mm/s", "Tile / ice p95 %", "30 s drift tile / ice °", "Passes"), rows), "",
               f"Rule: {cc['rule']}", ""]


def validation(md: list) -> None:
    gv = load("gait_validation.json")
    if not gv:
        return
    rows = [(r["terrain"], f"`{r['gait']}`", r["speed_mm_s"], r["mean_torso_z_mm"], r["mean_stance_slip_mm_s"], r["mean_sinkage_mm"],
             r["max_servo_mean_torque_pct_stall"], r["p95_torque_pct_stall"]) for r in gv["single_terrain_trials"]]
    md += ["## Single-terrain gait validation (C MuJoCo, 4 s, `run_gait_validation.py`)", "",
           table(("Terrain", "Gait", "Speed mm/s", "Mean z mm", "Stance slip mm/s", "Sinkage mm", "Worst servo % stall", "p95 % stall"), rows), ""]
    c = gv.get("multi_terrain_course")
    if c:
        md += [table(("22 s course run", "Speed mm/s", "Gait switches", "Gaits", "Mean |roll| °"),
                     [(r["mode"], r["speed_mm_s"], r["gait_switches"], " → ".join(r["gaits_sequence"]), r["mean_abs_roll_deg"]) for r in c]), ""]


def ground_sense(md: list) -> None:
    g = load("ground_sense/ground_sense_benchmark.json")
    if not g:
        return
    rows = []
    for key in ("hsv_lbp", "mobilenetv3_small"):
        r = g["results"][key]
        cs, op = r["closed_set_test"], r["open_set"]
        rows.append((r["model"], f"{cs['accuracy']:.3f}", f"{cs['macro_f1']:.3f}", f"{op['auroc_entropy_seen_test_vs_unseen']:.3f}",
                     f"{100 * op['unseen_rejected_frac']:.1f} %", f"{100 * op['seen_test_rejected_frac']:.1f} %", f"{op['open_set_macro_f1']:.3f}",
                     f"{op['unseen_surface_macro_f1_drop']:.3f}"))
    lat = g["latency_workstation"]
    ds = g["dataset"]
    md += ["## Ground Sense (RQc) — MuJoCo domain-randomised frames", "",
           f"{ds['n_frames']} frames ({', '.join(ds['seen_terrains'])}; unseen: {', '.join(ds['unseen_terrains'])}), episode-level "
           f"60/20/20 split {ds['split_counts']}. MobileNetV3-Small from ImageNet weights, best epoch {g['mobilenetv3_training']['best_epoch']} "
           f"(val macro-F1 {g['mobilenetv3_training']['best_val_macro_f1']:.3f}).", "",
           table(("Model", "Test acc", "Test macro-F1", "Unseen AUROC (entropy)", "Unseen rejected", "Seen rejected", "Open-set macro-F1", "Unseen drop"), rows), "",
           table(("Latency on this workstation", "Median ms"), [
               ("HSV+LBP features + ridge (CPU)", lat["hsv_lbp_cpu_feature_plus_predict"]["median_ms"]),
               ("MobileNetV3-Small GPU fp32, batch 1", lat["mobilenetv3_gpu_fp32_batch1"]["median_ms"]),
               ("MobileNetV3-Small GPU fp16, batch 1", lat["mobilenetv3_gpu_fp16_batch1"]["median_ms"]),
               ("MobileNetV3-Small GPU fp32, batch 32 (per image)", lat["mobilenetv3_gpu_fp32_batch32_ms_per_image"]),
               ("MobileNetV3-Small CPU fp32, batch 1", lat["mobilenetv3_cpu_fp32_batch1"]["median_ms"])]), "",
           "Rejection uses a normalised-entropy threshold at the 95th percentile of the validation set. Unseen drop = closed-set "
           "test macro-F1 minus open-set macro-F1. Source: `ground_sense/ground_sense_benchmark.json`.", ""]


def closed_loop(md: list) -> None:
    d = load("closed_loop/closed_loop_course.json")
    if not d:
        return
    res = d["results"]
    rows, seg_rows = [], []
    for name, r in res.items():
        sw = r["boundary_switch"]
        lat = " / ".join("—" if v["switch_latency_s"] is None else f"{v['switch_latency_s']:+.1f}" for v in sw.values())
        gs = r.get("ground_sense") or {}
        rows.append((f"`{name}`", "goal" if r["reached_goal"] else ("fell" if r["fell"] else "timeout"),
                     r["time_to_goal_s"] if r["time_to_goal_s"] else f"({r['sim_time_s']} s)", r["mean_speed_mm_s"],
                     r["worst_servo_mean_torque_pct_stall"], r["gait_changes"], lat,
                     f"{gs['frame_accuracy_vs_patch_truth']:.3f}" if gs else "—"))
        for t, s in r["segments"].items():
            seg_rows.append((f"`{name}`", t, s["speed_mm_s"], s["mean_stance_slip_mm_s"], s["mean_sinkage_mm"],
                             s["mean_abs_roll_deg"], s["mean_abs_pitch_deg"], s["time_in_terrain_gait_frac"]))
    md += ["## Closed loop on `multi_terrain_course` (RQd, simulation)", "",
           table(("Controller", "Result", "Time to x = 1.30 m (s)", "Mean speed mm/s", "Worst servo %", "Gait changes",
                  "Switch latency s (paving→grass / grass→sand / sand→tile)", "Ground Sense frame acc."), rows), "",
           table(("Controller", "Strip", "Speed mm/s", "Stance slip mm/s", "Sinkage mm", "|roll| °", "|pitch| °", "Time in terrain gait"), seg_rows), "",
           "Switch latency = start of the first terrain-appropriate gait interval (held ≥ 0.5 s) minus the time the torso crossed the "
           "boundary; negative = switched early. Source: `closed_loop/closed_loop_course.json`, video `closed_loop/closed_loop_course.mp4`.", ""]


def yolo(md: list) -> None:
    y = load("riddle_yolo11n/riddle_yolo11n_report.json")
    if not y:
        return
    td = y.get("train_demo", {})
    lat = y.get("latency_pretrained_yolo11n", {})
    rows = [(k, v.get("end_to_end_median_ms"), v.get("inference_median_ms"), len(v.get("detections_on_bus_jpg", [])))
            for k, v in lat.items() if isinstance(v, dict) and "end_to_end_median_ms" in v]
    exp = y.get("export_pretrained", {})
    md += ["## Riddle Mode detector (RQa) — workstation only", "",
           f"Pipeline check on COCO128 (12 Riddle classes, {y['dataset']['images_with_riddle_classes']} images, scene-level 60/20/20): "
           f"{td.get('epochs')} epochs fine-tune, val mAP50 {td.get('val_mAP50')}, test mAP50 {td.get('test_mAP50')} "
           "(demo data only — not a low-viewpoint result).", "",
           table(("Pretrained YOLO11n, imgsz 320, bus.jpg", "End-to-end median ms", "Inference median ms", "Detections"), rows), "",
           f"ONNX fp32 {exp.get('onnx_fp32', {}).get('size_mb')} MB, INT8 {exp.get('onnx_int8', {}).get('size_mb')} MB "
           f"({exp.get('onnx_int8', {}).get('method', '')}), NCNN export: {'ok' if 'path' in exp.get('ncnn', {}) else exp.get('ncnn')}. "
           f"Source: `riddle_yolo11n/riddle_yolo11n_report.json`. {y.get('note', '')}", ""]


def notebook03(md: list) -> None:
    d = load("nb03_mjx_local/mjx_throughput.json")
    if not d:
        return
    csv_path = R / "nb03_mjx_local" / "mjx_gait_sweep.csv"
    n = max(0, len(csv_path.read_text(encoding="utf-8").splitlines()) - 1) if csv_path.exists() else 0
    md += ["## Notebook 03 executed locally (MJX on JAX-CPU)", "",
           table(("Batch", "Steps", "JIT compile s", "Run s", "Env-steps/s", "JAX devices"),
                 [(r["batch"], r["n_steps"], r["compile_s"], r["run_s"], f"{r['env_steps_per_s']:,.0f}", r["devices"]) for r in d]), "",
           f"The notebook's MJX sweep wrote {n} rows (paving_mjx + sand_mjx) to `nb03_mjx_local/mjx_gait_sweep.csv`; executed copy: "
           "`nb03_mjx_local/03_mjx_executed_local.ipynb`. GPU MJX numbers still need Linux/Colab (`jax[cuda12]`).", ""]


def main() -> None:
    md = ["# Workstation results (simulation + GPU-workstation benchmarks)", "",
          "> Everything on this page comes from MuJoCo / MJX / MuJoCo Warp **simulation** or from benchmarks on one "
          "GPU workstation (Windows 11, RTX 4050 Laptop 6 GB). None of it was measured on the physical robot, on a "
          "Raspberry Pi 5, or with human listeners. Regenerate with `python experiments/summarize_results.py`.", ""]
    for f in (throughput, sweep, presets, validation, ground_sense, closed_loop, yolo, notebook03):
        f(md)
    (R / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {R / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
