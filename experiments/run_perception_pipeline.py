"""Reproducible end-to-end validation of Riddle Mode & Ground Sense perception."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from scuttle.simulation.build_model import build_all_models
from scuttle.simulation.env import ScuttleSimEnv
from scuttle.simulation.scenes import build_all_scenes
from scuttle.vision.perception import ScuttlePerceptionPipeline
from scuttle.vision.riddle import ATTRIBUTE_CARDS, RiddleGenerator
from scuttle.vision.stereo import StereoCameraConfig
from scuttle.vision.terrain import (
    GroundSenseMonitor,
    HSVLBPTerrainClassifier,
    SEEN_TERRAINS,
    extract_ground_patch,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def evaluate_ground_sense():
    rng = np.random.default_rng(123)
    train_p, train_y, test_p, test_y = [], [], [], []
    for terr in SEEN_TERRAINS:
        env = ScuttleSimEnv(scene=terr)
        try:
            for idx in range(16):
                env.data.qpos[0] = rng.uniform(-0.8, 0.8)
                env.data.qpos[1] = rng.uniform(-0.8, 0.8)
                env.data.qpos[7::2] = rng.uniform(-0.25, 0.25, size=6)
                env._mj.mj_forward(env.model, env.data)
                rgb = env.render_camera("cam_left", width=320, height=240, depth=False)
                patch = extract_ground_patch(rgb)
                if idx < 10:
                    train_p.append(patch)
                    train_y.append(terr)
                else:
                    test_p.append(patch)
                    test_y.append(terr)
        finally:
            env.close()

    clf = HSVLBPTerrainClassifier().fit(train_p, train_y)
    preds = [clf.predict(p)[0] for p in test_p]
    overall_acc = float(np.mean([p == y for p, y in zip(preds, test_y)]))

    per_class = {}
    for terr in SEEN_TERRAINS:
        idxs = [i for i, y in enumerate(test_y) if y == terr]
        per_class[terr] = round(float(np.mean([preds[i] == terr for i in idxs])), 3)

    # Check unseen domain (`rubber` mat acting as held-out surface) entropy behavior
    env_unseen = ScuttleSimEnv(scene="rubber")
    try:
        unseen_rgb = env_unseen.render_camera("cam_left", width=320, height=240, depth=False)
        mon = GroundSenseMonitor(clf, window_frames=3)
        unseen_pred = mon.process_frame(unseen_rgb)
    finally:
        env_unseen.close()

    return clf, {
        "n_train_patches": len(train_p),
        "n_test_patches": len(test_p),
        "held_out_accuracy": round(overall_acc, 4),
        "per_class_accuracy": per_class,
        "unseen_rubber_probe": {
            "raw_label": unseen_pred.raw_label,
            "entropy": round(unseen_pred.entropy, 3),
            "uncertain_fallback": unseen_pred.uncertain,
        },
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    build_all_models()
    build_all_scenes()

    clf, terrain_eval = evaluate_ground_sense()

    # Check all 12 riddle classes for zero name leakage
    rgen = RiddleGenerator()
    riddle_audit = {}
    for cls_name in ATTRIBUTE_CARDS:
        out = rgen.generate(cls_name, color_cue="red", bearing="center", distance_m=0.8)
        riddle_audit[cls_name] = {
            "clue1": out.clue1,
            "clue2": out.clue2,
            "leaked_forbidden_term": out.leaked_forbidden_term,
        }

    # Run unified perception pipeline on stereo_objects
    env = ScuttleSimEnv(scene="stereo_objects")
    try:
        st = env.reset(settle_steps=50)
        left_rgb, right_rgb, _, _ = env.render_stereo(width=640, height=480, depth=False)
        cam_cfg = StereoCameraConfig.from_scuttle_config()
        pipeline = ScuttlePerceptionPipeline(
            cam_cfg=cam_cfg,
            ground_sense=GroundSenseMonitor(clf, window_frames=5),
        )
        for _ in range(5):
            pstate = pipeline.process(
                left_rgb,
                right_rgb,
                imu_accel_m_s2=st.imu_accel_m_s2,
                imu_gyro_rad_s=st.imu_gyro_rad_s,
                tof_distances_m=st.tof_distances_m,
            )

        # Render annotated demo figure
        annotated = left_rgb.copy()
        for det in pstate.detections:
            x1, y1, x2, y2 = map(int, det.bbox_xyxy)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (42, 123, 118), 2)
            cv2.putText(
                annotated,
                f"{det.class_name} ({det.confidence:.2f})",
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
        ax1.imshow(annotated)
        ax1.set_title(
            f"Riddle Mode + Ground Sense ({pstate.terrain.smoothed_label} -> {pstate.terrain.recommended_gait})"
        )
        ax1.axis("off")

        ax2.imshow(np.clip(pstate.stereo.depth_m, 0.2, 2.0), cmap="turbo", vmin=0.2, vmax=2.0)
        ax2.set_title(
            f"Stereo Depth | L={pstate.stereo.clearances_m['left']:.2f}m "
            f"C={pstate.stereo.clearances_m['center']:.2f}m "
            f"R={pstate.stereo.clearances_m['right']:.2f}m"
        )
        ax2.axis("off")
        plt.tight_layout()
        fig.savefig(RESULTS_DIR / "perception_demo.png", dpi=150)
        plt.close(fig)

        payload = {
            "ground_sense_eval": terrain_eval,
            "riddle_12class_leakage_count": sum(1 for v in riddle_audit.values() if v["leaked_forbidden_term"]),
            "stereo_objects_pipeline_riddles": [
                {
                    "class": r.target_class,
                    "color": r.color_cue,
                    "bearing": r.bearing,
                    "distance_m": round(r.distance_m, 3),
                    "clue1": r.clue1,
                    "clue2": r.clue2,
                    "leaked": r.leaked_forbidden_term,
                }
                for r in pstate.riddles
            ],
            "oled_expression": pstate.oled_expression,
        }
        (RESULTS_DIR / "perception_validation.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print("Saved perception_validation.json and perception_demo.png")
    finally:
        env.close()


if __name__ == "__main__":
    main()
