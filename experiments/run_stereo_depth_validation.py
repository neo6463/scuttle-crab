"""Reproducible validation of OV9281 StereoSGBM depth and Eq. (1) ground homography."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scuttle.simulation.build_model import build_all_models
from scuttle.simulation.env import ScuttleSimEnv
from scuttle.simulation.scenes import build_all_scenes
from scuttle.vision.homography import project_pixel_to_ground
from scuttle.vision.riddle import ColorBlobDetector, localize_detection
from scuttle.vision.stereo import (
    StereoCameraConfig,
    StereoDepthEstimator,
    evaluate_depth_against_ground_truth,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Known target centers in stereo_objects.xml (robot starts at x=0, y=0)
GROUND_TRUTH_TARGETS = {
    "chair": ("target_red_box", 0.46, 0.13),
    "bottle": ("target_green_cyl", 0.72, -0.14),
    "backpack": ("target_blue_box", 0.98, 0.03),
}


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    build_all_models()
    build_all_scenes()

    env = ScuttleSimEnv(scene="stereo_objects")
    try:
        st = env.reset(settle_steps=50)
        left_rgb, right_rgb, gt_depth, _ = env.render_stereo(width=640, height=480, depth=True)
        cam_cfg = StereoCameraConfig.from_scuttle_config()
        estimator = StereoDepthEstimator(cam_cfg)
        stereo_res = estimator.estimate(left_rgb, right_rgb)
        depth_metrics = evaluate_depth_against_ground_truth(stereo_res.depth_m, gt_depth)

        dets = ColorBlobDetector().detect(left_rgb)
        target_eval = []
        for det in dets:
            if det.class_name not in GROUND_TRUTH_TARGETS:
                continue
            gt_name, gx, gy = GROUND_TRUTH_TARGETS[det.class_name]
            gt_dist_from_cam = float(np.hypot(gx - 0.06, gy - 0.026))
            x1, y1, x2, y2 = det.bbox_xyxy
            homog = project_pixel_to_ground(0.5 * (x1 + x2), y2, cam_cfg.K, camera_height_m=0.113)
            stereo_dist, bearing = localize_detection(det.bbox_xyxy, cam_cfg.K, depth_m=stereo_res.depth_m)
            target_eval.append(
                {
                    "geom": gt_name,
                    "class": det.class_name,
                    "gt_cam_dist_m": round(gt_dist_from_cam, 3),
                    "stereo_median_dist_m": round(stereo_dist, 3),
                    "homography_dist_m": round(homog.distance_m, 3),
                    "bearing": bearing,
                }
            )

        payload = {
            "stereo_sgbm_vs_mujoco_gt": {k: round(v, 4) if isinstance(v, float) else v for k, v in depth_metrics.items()},
            "clearances_m": {k: round(v, 3) if np.isfinite(v) else None for k, v in stereo_res.clearances_m.items()},
            "tof_readings_m": {k: round(v, 3) if np.isfinite(v) else None for k, v in st.tof_distances_m.items()},
            "target_localization": target_eval,
        }
        (RESULTS_DIR / "stereo_depth_validation.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
        axes[0].imshow(left_rgb)
        axes[0].set_title("OV9281 Left Camera")
        axes[0].axis("off")

        im1 = axes[1].imshow(np.clip(stereo_res.depth_m, 0.2, 2.0), cmap="turbo", vmin=0.2, vmax=2.0)
        axes[1].set_title(f"StereoSGBM Depth (MAE={depth_metrics['mae_m']:.3f} m)")
        axes[1].axis("off")
        fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="m")

        im2 = axes[2].imshow(np.clip(gt_depth, 0.2, 2.0), cmap="turbo", vmin=0.2, vmax=2.0)
        axes[2].set_title("MuJoCo Ground-Truth Depth")
        axes[2].axis("off")
        fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04, label="m")

        plt.tight_layout()
        fig.savefig(RESULTS_DIR / "stereo_depth_validation.png", dpi=150)
        plt.close(fig)
        print("Saved stereo_depth_validation.json and stereo_depth_validation.png")
    finally:
        env.close()


if __name__ == "__main__":
    main()
