"""Tests for OV9281 stereo depth estimation and Paper Eq. (1) ground homography."""

import math
import numpy as np

from scuttle.simulation.env import ScuttleSimEnv
from scuttle.vision.homography import IMUComplementaryFilter, project_pixel_to_ground
from scuttle.vision.stereo import (
    StereoCameraConfig,
    StereoDepthEstimator,
    evaluate_depth_against_ground_truth,
)


def test_stereo_sgbm_depth_accuracy_in_mujoco():
    env = ScuttleSimEnv(scene="stereo_objects")
    try:
        env.reset()
        left_rgb, right_rgb, gt_depth, _ = env.render_stereo(width=640, height=480, depth=True)
        assert left_rgb.shape == (480, 640, 3)
        assert right_rgb.shape == (480, 640, 3)

        cam_cfg = StereoCameraConfig.from_scuttle_config()
        est = StereoDepthEstimator(cam_cfg)
        res = est.estimate(left_rgb, right_rgb)
        metrics = evaluate_depth_against_ground_truth(res.depth_m, gt_depth)

        assert metrics["n_valid_pixels"] > 20000
        assert metrics["mae_m"] < 0.08, f"Stereo MAE too high: {metrics['mae_m']:.3f} m"
        assert metrics["delta_1_25"] > 0.85, f"Stereo delta<1.25 too low: {metrics['delta_1_25']:.3f}"

        pc = est.depth_to_body_pointcloud(res.depth_m, stride=8)
        assert pc.ndim == 2 and pc.shape[1] == 3 and len(pc) > 500
    finally:
        env.close()


def test_ground_homography_and_imu_compensation():
    cam_cfg = StereoCameraConfig.from_scuttle_config()
    h = 0.113  # eye height
    # Pixel below horizon (v = cy + 60 px) should hit ground ahead (+X)
    proj = project_pixel_to_ground(cam_cfg.cx_px, cam_cfg.cy_px + 60.0, cam_cfg.K, camera_height_m=h)
    assert proj.valid
    expected_x = h * (cam_cfg.fy_px / 60.0) + 0.05922
    assert abs(proj.x_forward_m - expected_x) < 0.02
    assert abs(proj.y_lateral_m - 0.026) < 0.02
    assert proj.bearing_label == "center"

    # Left-side pixel projects to +Y (left bearing)
    proj_left = project_pixel_to_ground(cam_cfg.cx_px - 150.0, cam_cfg.cy_px + 60.0, cam_cfg.K, camera_height_m=h)
    assert proj_left.valid and proj_left.y_lateral_m > 0.15 and proj_left.bearing_label == "left"

    # IMU complementary filter tracks pitch tilt
    filt = IMUComplementaryFilter(alpha=0.98)
    pitch_gt = math.radians(8.0)
    accel = np.array([-9.81 * math.sin(pitch_gt), 0.0, 9.81 * math.cos(pitch_gt)])
    roll, pitch = filt.update(accel, np.zeros(3), dt=0.01)
    assert abs(roll) < 1e-3
    assert abs(pitch - pitch_gt) < 1e-3
