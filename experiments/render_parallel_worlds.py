"""Grid video of gait configurations simulated *in parallel* in one batched GPU rollout.

Every tile is one world of the same MuJoCo Warp batch (same `<terrain>_mjx` physics scene,
different gait parameters taken from the GPU sweep CSV). The recorded per-world qpos is then
replayed through the CPU MuJoCo renderer using the full CAD visual scene (identical joint
layout, nq = 19), so the video shows exactly what the GPU computed.

MuJoCo simulation only (GPU workstation); not a real-robot recording.

Usage:
    python experiments/render_parallel_worlds.py --terrain sand --n 16 --seconds 6
Outputs (experiments/results/gpu_gait_sweep/):
    parallel_worlds_<terrain>.mp4, parallel_worlds_<terrain>.png (last frame), parallel_worlds_<terrain>.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math

import cv2
import numpy as np

import scuttle  # noqa: F401  (sets MUJOCO_GL=egl on Linux before mujoco is imported)
import mujoco
from scuttle.config import REPO_ROOT, SIM_SCENES_DIR
from scuttle.simulation.warp_rollout import batched_gait_rollout_warp, warp_available

OUT = REPO_ROOT / "experiments" / "results" / "gpu_gait_sweep"
TILE_W, TILE_H, HEADER = 320, 240, 48
GREEN, RED, WHITE, GREY = (60, 200, 90), (70, 70, 230), (255, 255, 255), (190, 190, 190)


def pick_configs(terrain: str, n: int) -> list[dict]:
    """Half from the fastest feasible configs, half spread over the remaining speed ranks."""
    rows = []
    with (OUT / "gait_sweep_warp_all.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["terrain"] != terrain:
                continue
            for k in ("freq_hz", "yaw_amp_deg", "lift_amp_deg", "duty_factor", "stance_lift_deg", "speed_mm_s",
                      "max_servo_mean_torque_pct_stall", "p95_torque_pct_stall", "mean_stance_slip_mm_s"):
                r[k] = float(r[k])
            r["config_id"] = int(r["config_id"])
            r["feasible"] = r["feasible"] == "True"
            rows.append(r)
    if not rows:
        raise SystemExit(f"no sweep rows for terrain {terrain!r}; run experiments/run_gpu_gait_sweep.py first")
    feas = sorted((r for r in rows if r["feasible"]), key=lambda r: -r["speed_mm_s"])[: n // 2]
    rest = sorted((r for r in rows if r not in feas), key=lambda r: -r["speed_mm_s"])
    k = n - len(feas)
    idx = np.linspace(0, len(rest) - 1, k).round().astype(int) if k > 0 else []
    picked = feas + [rest[i] for i in idx]
    return sorted(picked, key=lambda r: -r["speed_mm_s"])


def text(img, s, org, scale=0.42, color=WHITE, thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--terrain", default="sand")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()
    if not warp_available():
        raise SystemExit("MuJoCo Warp + CUDA GPU required")

    cfgs = pick_configs(args.terrain, args.n)
    n = len(cfgs)
    phys_scene = SIM_SCENES_DIR / f"{args.terrain}_mjx.xml"
    dt = 0.002
    every = max(1, int(round(1.0 / (args.fps * dt))))
    n_steps = int(round(args.seconds / dt)) // every * every
    results, info = batched_gait_rollout_warp(
        phys_scene,
        [c["freq_hz"] for c in cfgs], [c["yaw_amp_deg"] for c in cfgs], [c["lift_amp_deg"] for c in cfgs],
        duty_factor=[c["duty_factor"] for c in cfgs], stance_lift_deg=[c["stance_lift_deg"] for c in cfgs],
        phase_offsets=[c["pattern"] for c in cfgs], n_steps=n_steps, graph_chunk=every, record_qpos_every=every,
    )
    frames = info.pop("qpos_frames")  # (F, n, nq)
    frame_dt = info.pop("qpos_frame_dt_s")

    vis = mujoco.MjModel.from_xml_path(str(SIM_SCENES_DIR / f"{args.terrain}.xml"))
    vd = mujoco.MjData(vis)
    assert vis.nq == frames.shape[2], "visual scene must share the physics joint layout"
    renderer = mujoco.Renderer(vis, height=TILE_H, width=TILE_W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    # Fixed camera per tile (same framing for all worlds) so speed differences are visible.
    cam.azimuth, cam.elevation = 112.0, -30.0  # -30 deg keeps the horizon (black void) out of frame

    cols = int(math.ceil(math.sqrt(n)))
    rows_n = int(math.ceil(n / cols))
    W, H = cols * TILE_W, rows_n * TILE_H + HEADER
    OUT.mkdir(parents=True, exist_ok=True)
    mp4 = OUT / f"parallel_worlds_{args.terrain}.mp4"
    import imageio_ffmpeg

    gen = imageio_ffmpeg.write_frames(str(mp4), (W, H), fps=args.fps, codec="libx264", pix_fmt_out="yuv420p",
                                      output_params=["-crf", "26", "-preset", "medium"], macro_block_size=16)
    gen.send(None)
    x0 = frames[0, :, 0].copy()
    y0 = frames[0, :, 1].copy()
    span = float(np.clip(np.max(frames[-1, :, 0] - x0), 0.05, 0.80))
    cam.distance = 0.45 + 0.8 * span  # widen the shot when the fastest world walks further
    canvas = None
    for f in range(frames.shape[0]):
        t = f * frame_dt
        canvas = np.zeros((H, W, 3), np.uint8)
        canvas[:HEADER] = (32, 36, 40)
        text(canvas, f"MuJoCo Warp, {info['device_name']}: {n} gait configs in ONE batched GPU rollout ({args.terrain})",
             (10, 20), 0.55)
        text(canvas, f"t = {t:4.1f} s   |   MuJoCo simulation, sweep configs from gait_sweep_warp_all.csv   |   "
             "green = meets MG90S budget + stability, red = violates", (10, 40), 0.42, GREY)
        for w, c in enumerate(cfgs):
            vd.qpos[:] = frames[f, w]
            mujoco.mj_forward(vis, vd)
            cam.lookat[:] = [x0[w] + 0.5 * span, y0[w], 0.05]
            renderer.update_scene(vd, camera=cam)
            tile = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            col = GREEN if c["feasible"] else RED
            cv2.rectangle(tile, (1, 1), (TILE_W - 2, TILE_H - 2), col, 3)
            text(tile, f"#{c['config_id']} {c['pattern']}  {c['freq_hz']:.2f} Hz", (8, 18))
            text(tile, f"yaw {c['yaw_amp_deg']:.1f}  lift {c['lift_amp_deg']:.1f}  duty {c['duty_factor']:.2f}", (8, 36), 0.38, GREY)
            text(tile, f"x {1000 * (frames[f, w, 0] - x0[w]):6.0f} mm", (8, TILE_H - 30), 0.45)
            text(tile, f"{c['speed_mm_s']:.1f} mm/s  servo {c['max_servo_mean_torque_pct_stall']:.0f}%  p95 {c['p95_torque_pct_stall']:.0f}%",
                 (8, TILE_H - 10), 0.38, col)
            r, cc = divmod(w, cols)
            canvas[HEADER + r * TILE_H: HEADER + (r + 1) * TILE_H, cc * TILE_W: (cc + 1) * TILE_W] = tile
        gen.send(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    gen.close()
    renderer.close()
    cv2.imwrite(str(OUT / f"parallel_worlds_{args.terrain}.png"), canvas)

    disp = [(float(frames[-1, w, 0] - x0[w]) * 1000.0) for w in range(n)]
    meta = {
        "label": "MuJoCo Warp GPU simulation replayed through the MuJoCo renderer (not a real-robot recording)",
        "terrain": args.terrain, "physics_scene": phys_scene.name, "visual_scene": f"{args.terrain}.xml",
        "n_worlds": n, "sim_seconds": n_steps * dt, "frames": int(frames.shape[0]), "fps": args.fps,
        "backend": {k: v for k, v in info.items() if k in ("engine", "device_name", "batch_size", "steps_per_env", "cuda_graph", "mujoco_warp_version")},
        "note": "per-frame host copies make this run's env-steps/s unrepresentative; see gait_sweep_warp_summary.json",
        "worlds": [{"config_id": c["config_id"], "pattern": c["pattern"], "freq_hz": c["freq_hz"], "yaw_amp_deg": c["yaw_amp_deg"],
                    "lift_amp_deg": c["lift_amp_deg"], "duty_factor": c["duty_factor"], "stance_lift_deg": c["stance_lift_deg"],
                    "sweep_speed_mm_s": c["speed_mm_s"], "sweep_feasible": c["feasible"],
                    "this_run_disp_mm": round(disp[w], 1), "this_run_speed_mm_s": round(results[w]["speed_mm_s"], 2)}
                   for w, c in enumerate(cfgs)],
    }
    (OUT / f"parallel_worlds_{args.terrain}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {mp4} ({mp4.stat().st_size / 1e6:.1f} MB, {frames.shape[0]} frames, {n} worlds)")


if __name__ == "__main__":
    main()
