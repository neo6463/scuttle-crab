"""RQd closed-loop course benchmark (MuJoCo SIMULATION): fixed_tripod vs vision_imu vs oracle.

All three controllers walk `multi_terrain_course.xml` (paving -> grass -> sand -> tile)
in lock-step from x = 0 until x >= 1.30 m (or a time limit / fall):

* fixed_tripod - always the `tripod` preset.
* vision_imu   - live 320x240 `cam_left` renders at ~15 Hz -> trained Ground Sense
                 MobileNetV3-Small (`experiments/train_ground_sense.py`) with per-frame
                 entropy rejection -> `AdaptiveGaitController` (vote window, confidence
                 threshold, IMU vibration gate on the simulated accelerometer).
* oracle       - ground-truth terrain 0.14 m ahead of the torso, every 25 steps.

Per course segment it records speed, stance slip, sinkage, |roll|/|pitch| and servo
torque, plus gait switch latency at each boundary (negative = switched before the
torso crossed it) and Ground Sense frame accuracy against the terrain actually under
the camera's ground patch (ray-cast onto z = 0). Also renders a 2x3 MP4: three
tracking overviews, the vision robot's left camera with the patch overlay, its SGBM
stereo depth and a live gait/terrain telemetry panel.

Simulation benchmark only - no real-world or Raspberry Pi 5 claims.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from dataclasses import replace
from typing import Dict, List, Optional

import cv2
import numpy as np

from scuttle.config import LEG_NAMES, REPO_ROOT, SCUTTLE_CONFIG
from scuttle.simulation.adaptive_controller import TERRAIN_TO_GAIT, AdaptiveGaitController
from scuttle.simulation.build_model import build_all_models
from scuttle.simulation.env import ScuttleSimEnv
from scuttle.simulation.evaluation import STANCE_TOUCH_N, quat_to_roll_pitch_deg
from scuttle.simulation.scenes import COURSE_SCENE, COURSE_STRIPS, build_all_scenes, course_terrain_at_x
from scuttle.vision.stereo import StereoCameraConfig, StereoDepthEstimator
from scuttle.vision.terrain import GroundSenseMonitor, HSVLBPTerrainClassifier, MobileNetV3TerrainClassifier

OUT_DIR = REPO_ROOT / "experiments" / "results" / "closed_loop"
GS_DIR = REPO_ROOT / "experiments" / "results" / "ground_sense"
BOUNDARIES = [(COURSE_STRIPS[i][2], COURSE_STRIPS[i][0], COURSE_STRIPS[i + 1][0]) for i in range(len(COURSE_STRIPS) - 1)]
PATCH_ROWS, PATCH_COLS = (0.65, 0.98), (0.15, 0.85)
COLORS = {"fixed_tripod": (66, 135, 245), "vision_imu": (46, 204, 113), "vision_imu_hsv": (155, 89, 182), "oracle": (230, 126, 34),
          "vision_imu_delayed": (241, 196, 15)}
TERRAIN_RGB = {"paving": (135, 138, 145), "grass": (56, 122, 48), "sand": (209, 184, 128), "tile": (219, 222, 227)}


class Runner:
    def __init__(self, label: str, mode: str, classifier, args) -> None:
        self.label, self.mode, self.args = label, mode, args
        self.env = ScuttleSimEnv(scene=COURSE_SCENE, render_width=args.cam_w, render_height=args.cam_h)
        self.ctrl = AdaptiveGaitController(mode=mode, vote_window_frames=args.vote)
        self.monitor = GroundSenseMonitor(classifier, window_frames=1) if classifier is not None else None
        self.state = self.env.reset()
        self.ctrl.reset()
        self.dt = self.env.dt
        self.k = 0
        self.x0 = self.x
        self.done_t: Optional[float] = None
        self.fell = False
        self.cross_t: Dict[float, float] = {}
        self.gait_log = [(0.0, "tripod")]
        self.percept_log: List[Dict] = []
        self.infer_ms: List[float] = []
        self.last_rgb, self.last_pred = None, None
        mj = self.env._mj
        self.site_ids = {leg: mj.mj_name2id(self.env.model, mj.mjtObj.mjOBJ_SITE, f"{leg}_foot_site") for leg in LEG_NAMES}
        self.geom_ids = {leg: mj.mj_name2id(self.env.model, mj.mjtObj.mjOBJ_GEOM, f"{leg}_foot_geom") for leg in LEG_NAMES}
        self.cam_id = mj.mj_name2id(self.env.model, mj.mjtObj.mjOBJ_CAMERA, "cam_left")
        self.K = self.env.camera_intrinsics("cam_left", args.cam_w, args.cam_h)
        self.prev_xy = {leg: self.env.data.site_xpos[sid][:2].copy() for leg, sid in self.site_ids.items()}
        # `*_delayed`: apply each Ground Sense label only when the front feet reach the patch it saw
        # (patch x from camera geometry; torso x from the simulator = ideal odometry assumption).
        self.delayed = label.endswith("_delayed")
        self.pending: deque = deque()
        self.front_offset = float(np.mean([self.env.data.site_xpos[self.site_ids[leg]][0] for leg in ("LF", "RF")])) - self.x
        self.seg = {name: {"n": 0, "roll": 0.0, "pitch": 0.0, "torque": 0.0, "slip": 0.0, "sink": 0.0, "n_stance": 0,
                           "correct_gait": 0, "t_first": None, "x_first": None, "t_last": None, "x_last": None}
                    for name, _, _ in COURSE_STRIPS}
        self.servo_sum = np.zeros(12)
        self.n_servo = 0
        if mode == "fixed_tripod":
            self.ctrl.update_perception()
        elif mode == "oracle":
            self.ctrl.update_perception(oracle_terrain=course_terrain_at_x(self.x + args.lookahead))

    @property
    def t(self) -> float:
        return self.k * self.dt

    @property
    def x(self) -> float:
        return float(self.state.base_pos_m[0])

    @property
    def finished(self) -> bool:
        return self.done_t is not None or self.fell

    def patch_ground_x(self) -> float:
        """World x where the ray through the ground-patch centre pixel meets z = 0."""
        d = self.env.data
        u = 0.5 * (PATCH_COLS[0] + PATCH_COLS[1]) * self.args.cam_w
        v = 0.5 * (PATCH_ROWS[0] + PATCH_ROWS[1]) * self.args.cam_h
        ray_cam = np.array([(u - self.K[0, 2]) / self.K[0, 0], -(v - self.K[1, 2]) / self.K[1, 1], -1.0])
        ray = d.cam_xmat[self.cam_id].reshape(3, 3) @ ray_cam
        p = d.cam_xpos[self.cam_id]
        if ray[2] >= -1e-6:
            return float("nan")
        return float(p[0] + ray[0] * (-p[2] / ray[2]))

    def step(self) -> None:
        if self.finished:
            return
        a, k = self.args, self.k
        if self.mode == "oracle" and k % a.oracle_every == 0:
            self.ctrl.update_perception(oracle_terrain=course_terrain_at_x(self.x + a.lookahead))
        elif self.mode == "vision_imu" and k % a.cam_every == 0:
            rgb = self.env.render_camera("cam_left", width=a.cam_w, height=a.cam_h, depth=False)
            t0 = time.perf_counter()
            pred = self.monitor.process_frame(rgb)
            self.infer_ms.append((time.perf_counter() - t0) * 1000.0)
            gx = self.patch_ground_x()
            imu_z = float(self.state.imu_accel_m_s2[2])
            if self.delayed:
                self.pending.append((gx, pred.smoothed_label, pred.confidence))
                st = self.ctrl.last_status
                while self.pending and (not np.isfinite(self.pending[0][0]) or self.pending[0][0] <= self.x + self.front_offset):
                    _, lab, cf = self.pending.popleft()
                    st = self.ctrl.update_perception(predicted_terrain=lab, confidence=cf, imu_accel_z=imu_z)
            else:
                st = self.ctrl.update_perception(predicted_terrain=pred.smoothed_label, confidence=pred.confidence, imu_accel_z=imu_z)
            self.percept_log.append({"t": round(self.t, 3), "x": round(self.x, 4), "patch_x": round(gx, 4),
                                     "true_patch_terrain": course_terrain_at_x(gx) if np.isfinite(gx) else None,
                                     "pred": pred.smoothed_label, "raw": pred.raw_label, "conf": round(pred.confidence, 3),
                                     "entropy": round(pred.entropy, 3), "gait": st.active_gait, "vib_rms": round(st.imu_vibration_rms, 3),
                                     "fallback": st.fallback_triggered})
            self.last_rgb, self.last_pred = rgb, pred
        gait = self.ctrl.last_status.active_gait
        if gait != self.gait_log[-1][1]:
            self.gait_log.append((round(self.t, 4), gait))
        self.state = self.env.step(self.ctrl.step_action(self.dt))
        self.k += 1

        name = course_terrain_at_x(self.x)
        s = self.seg[name]
        if s["t_first"] is None:
            s["t_first"], s["x_first"] = self.t, self.x
        s["t_last"], s["x_last"] = self.t, self.x
        r, p = quat_to_roll_pitch_deg(self.state.base_quat_wxyz)
        forces = np.abs(np.asarray(self.env.data.actuator_force, dtype=float))
        s["n"] += 1
        s["roll"] += abs(r)
        s["pitch"] += abs(p)
        s["torque"] += float(forces.max())
        s["correct_gait"] += int(gait == TERRAIN_TO_GAIT[name])
        self.servo_sum += forces
        self.n_servo += 1
        for leg, sid in self.site_ids.items():
            cur = self.env.data.site_xpos[sid][:2].copy()
            if self.state.foot_contact_n[leg] > STANCE_TOUCH_N and self.k > a.warmup:
                s["slip"] += float(np.linalg.norm(cur - self.prev_xy[leg])) / self.dt * 1000.0
                s["sink"] += max(0.0, SCUTTLE_CONFIG.foot_radius_m - float(self.env.data.geom_xpos[self.geom_ids[leg]][2])) * 1000.0
                s["n_stance"] += 1
            self.prev_xy[leg] = cur
        for bx, _, _ in BOUNDARIES:
            if bx not in self.cross_t and self.x >= bx:
                self.cross_t[bx] = round(self.t, 4)
        if self.x >= a.goal_x:
            self.done_t = round(self.t, 4)
        if float(self.state.base_pos_m[2]) < 0.045:
            self.fell = True

    def switch_latency(self, t_cross: float, target: str, t_next: Optional[float]) -> Optional[float]:
        """Start of the first `target`-gait interval still active after the crossing (held >= 0.5 s)."""
        t_end = self.done_t if self.done_t is not None else self.t
        log = self.gait_log + [(t_end, None)]
        for (t0, g), (t1, _) in zip(log, log[1:]):
            if g != target or t1 <= t_cross:
                continue
            reaches_next = t_next is not None and t1 >= t_next
            if t1 - t0 >= 0.5 or reaches_next or t1 >= t_end:
                return round(t0 - t_cross, 3)
        return None

    def summary(self) -> Dict:
        stall = SCUTTLE_CONFIG.servo.stall_torque_nm
        segs = {}
        for name, _, _ in COURSE_STRIPS:
            s = self.seg[name]
            if s["n"] == 0:
                continue
            dt_seg = max(1e-9, s["t_last"] - s["t_first"])
            segs[name] = {
                "time_s": round(s["n"] * self.dt, 2),
                "speed_mm_s": round((s["x_last"] - s["x_first"]) / dt_seg * 1000.0, 2),
                "mean_stance_slip_mm_s": round(s["slip"] / max(1, s["n_stance"]), 2),
                "mean_sinkage_mm": round(s["sink"] / max(1, s["n_stance"]), 3),
                "mean_abs_roll_deg": round(s["roll"] / s["n"], 2),
                "mean_abs_pitch_deg": round(s["pitch"] / s["n"], 2),
                "mean_torque_pct_stall": round(s["torque"] / s["n"] / stall * 100.0, 1),
                "time_in_terrain_gait_frac": round(s["correct_gait"] / s["n"], 3),
            }
        lat = {}
        bx_list = [b[0] for b in BOUNDARIES]
        for i, (bx, a_t, b_t) in enumerate(BOUNDARIES):
            tc = self.cross_t.get(bx)
            t_next = self.cross_t.get(bx_list[i + 1]) if i + 1 < len(bx_list) else self.done_t
            target = TERRAIN_TO_GAIT[b_t]
            lat[f"{a_t}->{b_t}@{bx:.2f}m"] = {
                "crossed_t_s": tc,
                "target_gait": target,
                "switch_latency_s": self.switch_latency(tc, target, t_next) if tc is not None else None,
            }
        t_end = self.done_t if self.done_t is not None else self.t
        out = {
            "label": self.label,
            "mode": self.mode,
            "reached_goal": self.done_t is not None,
            "fell": self.fell,
            "time_to_goal_s": self.done_t,
            "sim_time_s": round(t_end, 2),
            "distance_m": round(self.x - self.x0, 4),
            "mean_speed_mm_s": round((self.x - self.x0) / max(1e-9, t_end) * 1000.0, 2),
            "worst_servo_mean_torque_pct_stall": round(float(self.servo_sum.max()) / max(1, self.n_servo) / stall * 100.0, 1),
            "segments": segs,
            "boundary_switch": lat,
            "gait_changes": len(self.gait_log) - 1,
            "gait_log": self.gait_log,
        }
        if self.percept_log:
            valid = [p for p in self.percept_log if p["true_patch_terrain"] is not None]
            conf = [p for p in valid if p["pred"] != "unsure"]
            out["ground_sense"] = {
                "frames": len(self.percept_log),
                "frame_accuracy_vs_patch_truth": round(float(np.mean([p["pred"] == p["true_patch_terrain"] for p in valid])), 4) if valid else None,
                "accuracy_on_non_unsure_frames": round(float(np.mean([p["pred"] == p["true_patch_terrain"] for p in conf])), 4) if conf else None,
                "unsure_frac": round(1.0 - len(conf) / max(1, len(valid)), 4),
                "imu_gate_or_fallback_frac": round(float(np.mean([p["fallback"] for p in self.percept_log])), 4),
                "inference_ms_median": round(float(np.median(self.infer_ms)), 3),
                "mean_patch_lookahead_m": round(float(np.nanmean([p["patch_x"] - p["x"] for p in self.percept_log])), 3),
                "per_terrain_accuracy": {
                    t: round(float(np.mean([p["pred"] == t for p in valid if p["true_patch_terrain"] == t])), 4)
                    for t in sorted({p["true_patch_terrain"] for p in valid})
                },
            }
        return out


def overview(env: ScuttleSimEnv, renderer, x: float, y: float) -> np.ndarray:
    mj = env._mj
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [x + 0.06, y, 0.03]
    cam.distance, cam.azimuth, cam.elevation = 0.62, 125.0, -24.0
    renderer.update_scene(env.data, camera=cam)
    return renderer.render()


def put(img, text, org, scale=0.42, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 1, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def compose(runners: List[Runner], renderers, depth_est, args) -> np.ndarray:
    W, H = args.cam_w, args.cam_h
    top = []
    for r in runners[:3]:
        img = overview(r.env, renderers[r.label], r.x, float(r.state.base_pos_m[1])).copy()
        put(img, r.label, (6, 16), 0.5, COLORS[r.label], 1)
        put(img, f"gait {r.ctrl.last_status.active_gait}", (6, 34))
        put(img, f"x {r.x:5.2f} m  on {course_terrain_at_x(r.x)}", (6, 52))
        if r.done_t is not None:
            put(img, f"GOAL {r.done_t:.1f} s", (6, H - 10), 0.55, (120, 255, 120), 1)
        top.append(img)
    vis = next(r for r in runners if r.label == "vision_imu")
    left = (vis.last_rgb if vis.last_rgb is not None else vis.env.render_camera("cam_left", W, H, depth=False)).copy()
    r0, r1 = int(PATCH_ROWS[0] * H), int(PATCH_ROWS[1] * H)
    c0, c1 = int(PATCH_COLS[0] * W), int(PATCH_COLS[1] * W)
    cv2.rectangle(left, (c0, r0), (c1, r1), (255, 255, 0), 1)
    if vis.last_pred is not None:
        p = vis.last_pred
        put(left, f"Ground Sense: {p.smoothed_label} ({p.confidence:.2f})", (6, 16), 0.45, (255, 255, 0))
        put(left, f"H_norm {p.entropy:.2f}  vib {vis.ctrl.last_status.imu_vibration_rms:.2f} m/s2", (6, 34))
    put(left, "vision_imu cam_left (live render)", (6, H - 10), 0.4)
    lrgb, rrgb, _, _ = vis.env.render_stereo(W, H, depth=False)
    res = depth_est.estimate(lrgb, rrgb)
    dep = np.nan_to_num(res.depth_m, nan=0.0)
    norm = np.clip((dep - 0.15) / (1.5 - 0.15), 0, 1)
    depth_img = cv2.applyColorMap((255 * (1 - norm)).astype(np.uint8), cv2.COLORMAP_TURBO)[:, :, ::-1].copy()
    depth_img[dep <= 0] = 0
    put(depth_img, "SGBM stereo depth 0.15-1.5 m", (6, 16), 0.45)
    put(depth_img, "clearance L/C/R " + "/".join(f"{v:.2f}" if np.isfinite(v) else "-" for v in res.clearances_m.values()), (6, H - 10), 0.38)
    panel = np.full((H, W, 3), 24, np.uint8)
    put(panel, f"t = {vis.t if not vis.finished else max(r.t for r in runners):5.1f} s sim  ({args.speedup:.0f}x)", (8, 18), 0.47)
    y = 40
    for r in runners:
        put(panel, f"{r.label:13s} x {r.x:4.2f}  {r.ctrl.last_status.active_gait}", (8, y), 0.4, COLORS[r.label])
        y += 18
    if vis.last_pred is not None:
        put(panel, f"vision pred: {vis.last_pred.smoothed_label}  truth@patch: {course_terrain_at_x(vis.patch_ground_x())}", (8, y + 4), 0.38)
    x_lo, x_hi, bar_y = -0.05, args.goal_x + 0.05, H - 46
    px = lambda xv: int(8 + (W - 16) * (xv - x_lo) / (x_hi - x_lo))  # noqa: E731
    for name, a0, a1 in COURSE_STRIPS:
        cv2.rectangle(panel, (px(max(a0, x_lo)), bar_y), (px(min(a1, x_hi)), bar_y + 18), TERRAIN_RGB[name], -1)
    cv2.line(panel, (px(args.goal_x), bar_y - 6), (px(args.goal_x), bar_y + 24), (255, 255, 255), 1)
    for i, r in enumerate(runners):
        cv2.circle(panel, (px(min(max(r.x, x_lo), x_hi)), bar_y - 8 - 6 * i), 4, COLORS[r.label], -1)
    put(panel, "paving | grass | sand | tile    goal", (8, H - 12), 0.38)
    put(panel, "MuJoCo simulation", (W - 150, 18), 0.4, (200, 200, 200))
    return np.vstack([np.hstack(top), np.hstack([left, depth_img, panel])])


class VideoOut:
    def __init__(self, path, size, fps):
        self.gen, self.cv = None, None
        try:
            import imageio_ffmpeg

            self.gen = imageio_ffmpeg.write_frames(str(path), size, fps=fps, codec="libx264", pix_fmt_out="yuv420p",
                                                   output_params=["-crf", "27", "-preset", "medium"], macro_block_size=16)
            self.gen.send(None)
            self.codec = "h264 (imageio-ffmpeg)"
        except Exception:
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            self.codec = "mp4v (OpenCV)"

    def write(self, rgb):
        if self.gen is not None:
            self.gen.send(np.ascontiguousarray(rgb))
        else:
            self.cv.write(rgb[:, :, ::-1])

    def close(self):
        if self.gen is not None:
            self.gen.close()
        else:
            self.cv.release()


def load_classifier(kind: str):
    if kind == "hsv":
        return HSVLBPTerrainClassifier.load(GS_DIR / "hsv_lbp_terrain.npz")
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return MobileNetV3TerrainClassifier.load(GS_DIR / "mobilenetv3_small_terrain_fp16.pt", device=dev)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goal-x", type=float, default=1.30)
    ap.add_argument("--max-time", type=float, default=180.0)
    ap.add_argument("--cam-w", type=int, default=320)
    ap.add_argument("--cam-h", type=int, default=240)
    ap.add_argument("--cam-every", type=int, default=33, help="physics steps per camera frame (33 -> ~15 Hz)")
    ap.add_argument("--vote", type=int, default=15)
    ap.add_argument("--oracle-every", type=int, default=25)
    ap.add_argument("--lookahead", type=float, default=0.14)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--rec-every", type=int, default=50, help="physics steps per video frame (50 -> 10 Hz sim)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--with-hsv", action="store_true", help="also run vision_imu with the HSV+LBP baseline (metrics only)")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    args.speedup = args.fps * args.rec_every * 0.002

    build_all_models()
    build_all_scenes()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runners = [Runner("fixed_tripod", "fixed_tripod", None, args),
               Runner("vision_imu", "vision_imu", load_classifier("mobilenet"), args),
               Runner("oracle", "oracle", None, args)]
    runners.append(Runner("vision_imu_delayed", "vision_imu", runners[1].monitor.classifier, args))
    if args.with_hsv:
        runners.append(Runner("vision_imu_hsv", "vision_imu", load_classifier("hsv"), args))
    import mujoco

    renderers = {r.label: mujoco.Renderer(r.env.model, height=args.cam_h, width=args.cam_w) for r in runners[:3]}
    K = runners[1].K
    base = StereoCameraConfig.from_scuttle_config()
    depth_est = StereoDepthEstimator(replace(base, width_px=args.cam_w, height_px=args.cam_h, fx_px=float(K[0, 0]),
                                             fy_px=float(K[1, 1]), cx_px=float(K[0, 2]), cy_px=float(K[1, 2])), num_disparities=64)
    video = None if args.no_video else VideoOut(OUT_DIR / "closed_loop_course.mp4", (3 * args.cam_w, 2 * args.cam_h), args.fps)
    n_max = int(round(args.max_time / 0.002))
    t_wall = time.perf_counter()
    recording, stop_rec_k, n_frames = video is not None, None, 0
    for k in range(n_max):
        for r in runners:
            r.step()
        if recording and k % args.rec_every == 0:
            video.write(compose(runners, renderers, depth_est, args))
            n_frames += 1
        key_done = all(r.finished for r in runners if r.label in ("vision_imu", "oracle"))
        if recording and key_done and stop_rec_k is None:
            stop_rec_k = k + int(2.0 / 0.002)
        if recording and stop_rec_k is not None and k >= stop_rec_k:
            recording = False
        if all(r.finished for r in runners) and not recording:
            break
    wall = time.perf_counter() - t_wall
    if video is not None:
        video.close()
    for rd in renderers.values():
        rd.close()

    results = {r.label: r.summary() for r in runners}
    for r in runners:
        r.env.close()
    payload = {
        "benchmark": "RQd closed-loop multi-terrain course - MuJoCo SIMULATION (not hardware)",
        "scene": f"{COURSE_SCENE}.xml", "course_strips": COURSE_STRIPS, "goal_x_m": args.goal_x,
        "settings": {k: v for k, v in vars(args).items()},
        "classifier": "MobileNetV3-Small fp16 checkpoint from experiments/results/ground_sense (trained on single-terrain renders)",
        "notes": [
            "Course textures/lighting differ from the single-terrain training scenes (domain shift).",
            "Granular drag on the course uses the strip under each leg (env._apply_granular_drag).",
            "vision_imu_delayed queues each label until the front feet reach the ground patch it came from; it uses the simulator torso x (ideal odometry).",
            "switch_latency_s < 0 means the controller switched before the torso crossed the boundary.",
        ],
        "wall_time_s": round(wall, 1),
        "video": None if video is None else {"file": "closed_loop_course.mp4", "frames": n_frames, "fps": args.fps,
                                              "speedup_vs_sim": args.speedup, "codec": video.codec},
        "results": results,
    }
    (OUT_DIR / "closed_loop_course.json").write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    for r in results.values():
        print(f"{r['label']:15s} goal={r['reached_goal']} t={r['time_to_goal_s']} mean v={r['mean_speed_mm_s']} mm/s "
              f"latency={[v['switch_latency_s'] for v in r['boundary_switch'].values()]}")
        if "ground_sense" in r:
            print("   ground sense:", r["ground_sense"])
    print(f"wall {wall:.1f} s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
