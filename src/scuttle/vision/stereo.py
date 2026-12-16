"""OV9281 stereo vision depth estimation and 3D point cloud perception."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import yaml

from scuttle.config import SCUTTLE_CONFIG, ScuttleConfig


@dataclass(frozen=True)
class StereoCameraConfig:
    """Calibrated pinhole stereo camera intrinsics and baseline."""

    width_px: int
    height_px: int
    fx_px: float
    fy_px: float
    cx_px: float
    cy_px: float
    baseline_m: float

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [
                [self.fx_px, 0.0, self.cx_px],
                [0.0, self.fy_px, self.cy_px],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

    @classmethod
    def from_scuttle_config(cls, cfg: ScuttleConfig = SCUTTLE_CONFIG) -> "StereoCameraConfig":
        cam = cfg.camera
        # Match MuJoCo square-pixel fovy projection exactly
        fy = (cam.height_px / 2.0) / math.tan(math.radians(cam.vfov_deg) / 2.0)
        return cls(
            width_px=cam.width_px,
            height_px=cam.height_px,
            fx_px=fy,
            fy_px=fy,
            cx_px=cam.width_px / 2.0,
            cy_px=cam.height_px / 2.0,
            baseline_m=cam.baseline_m,
        )

    @classmethod
    def from_yaml(cls, path: Path | str) -> "StereoCameraConfig":
        """Load Zhang checkerboard calibration parameters from YAML."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        K = np.asarray(data["camera_matrix"], dtype=float)
        return cls(
            width_px=int(data["image_width"]),
            height_px=int(data["image_height"]),
            fx_px=float(K[0, 0]),
            fy_px=float(K[1, 1]),
            cx_px=float(K[0, 2]),
            cy_px=float(K[1, 2]),
            baseline_m=float(data["baseline_m"]),
        )


@dataclass
class StereoDepthResult:
    """Outputs of stereo block-matching and obstacle clearance summary."""

    disparity_px: np.ndarray  # float32 HxW (invalid <= 0)
    depth_m: np.ndarray  # float32 HxW (invalid = NaN)
    clearances_m: Dict[str, float]  # left, center, right min obstacle distances


class StereoDepthEstimator:
    """Semi-Global Block Matching (StereoSGBM) depth estimator for dual OV9281 frames."""

    def __init__(
        self,
        cam_cfg: Optional[StereoCameraConfig] = None,
        num_disparities: int = 112,
        block_size: int = 5,
        min_depth_m: float = 0.15,
        max_depth_m: float = 3.50,
    ) -> None:
        self.cam_cfg = cam_cfg or StereoCameraConfig.from_scuttle_config()
        if num_disparities % 16 != 0 or num_disparities <= 0:
            raise ValueError("num_disparities must be a positive multiple of 16.")
        self.num_disparities = num_disparities
        self.block_size = block_size
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m

        cn = 1
        p1 = 8 * cn * (block_size ** 2)
        p2 = 32 * cn * (block_size ** 2)
        self._sgbm = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=num_disparities,
            blockSize=block_size,
            P1=p1,
            P2=p2,
            disp12MaxDiff=2,
            uniquenessRatio=8,
            speckleWindowSize=120,
            speckleRange=2,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    @staticmethod
    def _to_gray(img: np.ndarray) -> np.ndarray:
        if img.ndim == 2:
            return img
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    def estimate(self, left_img: np.ndarray, right_img: np.ndarray) -> StereoDepthResult:
        """Compute metric disparity, depth map (m), and left/center/right clearances."""
        left_g = self._to_gray(left_img)
        right_g = self._to_gray(right_img)

        raw_disp = self._sgbm.compute(left_g, right_g).astype(np.float32) / 16.0
        # Median smooth valid disparities to remove isolated matching specks
        disp = cv2.medianBlur(raw_disp, 5)
        disp[raw_disp <= 1.0] = 0.0

        depth = np.full(disp.shape, np.nan, dtype=np.float32)
        valid = disp > 1.0
        fb = self.cam_cfg.fx_px * self.cam_cfg.baseline_m
        depth[valid] = fb / disp[valid]

        # Clamp out-of-range measurements to NaN
        out_of_range = (depth < self.min_depth_m) | (depth > self.max_depth_m)
        depth[out_of_range] = np.nan

        clearances = self.obstacle_clearances(depth)
        return StereoDepthResult(disparity_px=disp, depth_m=depth, clearances_m=clearances)

    @staticmethod
    def obstacle_clearances(depth_m: np.ndarray) -> Dict[str, float]:
        """Compute robust 5th-percentile forward obstacle distance in left/center/right bands."""
        h, w = depth_m.shape
        # Horizon band (upper-middle region avoids reading the flat floor immediately below)
        y0, y1 = int(0.28 * h), int(0.62 * h)
        x1, x2 = w // 3, (2 * w) // 3
        zones = {
            "left": depth_m[y0:y1, :x1],
            "center": depth_m[y0:y1, x1:x2],
            "right": depth_m[y0:y1, x2:],
        }
        out: Dict[str, float] = {}
        for name, patch in zones.items():
            vals = patch[np.isfinite(patch)]
            out[name] = float(np.percentile(vals, 5)) if vals.size >= 25 else float("inf")
        return out

    def depth_to_body_pointcloud(
        self, depth_m: np.ndarray, stride: int = 4
    ) -> np.ndarray:
        """Unproject valid depth pixels into (N, 3) points in body frame (+X fwd, +Y left, +Z up)."""
        h, w = depth_m.shape
        ys, xs = np.mgrid[0:h:stride, 0:w:stride]
        z_cam = depth_m[0:h:stride, 0:w:stride]
        mask = np.isfinite(z_cam)
        if not np.any(mask):
            return np.zeros((0, 3), dtype=np.float32)

        u = xs[mask].astype(np.float32)
        v = ys[mask].astype(np.float32)
        z = z_cam[mask].astype(np.float32)

        x_cam = (u - self.cam_cfg.cx_px) * z / self.cam_cfg.fx_px
        y_cam = (v - self.cam_cfg.cy_px) * z / self.cam_cfg.fy_px

        # Body frame: +X = +z_cam, +Y = -x_cam, +Z = -y_cam
        pts_body = np.stack([z, -x_cam, -y_cam], axis=-1)
        return pts_body


def evaluate_depth_against_ground_truth(
    pred_depth_m: np.ndarray,
    gt_depth_m: np.ndarray,
    min_m: float = 0.20,
    max_m: float = 2.50,
) -> Dict[str, float]:
    """Compute standard stereo depth benchmarks against MuJoCo ground-truth Z-depth."""
    gt_valid = np.isfinite(gt_depth_m) & (gt_depth_m >= min_m) & (gt_depth_m <= max_m)
    pred_valid = np.isfinite(pred_depth_m) & (pred_depth_m >= min_m) & (pred_depth_m <= max_m)
    mask = gt_valid & pred_valid

    n_gt = int(np.sum(gt_valid))
    n_valid = int(np.sum(mask))
    if n_valid == 0 or n_gt == 0:
        return {
            "mae_m": float("nan"),
            "rmse_m": float("nan"),
            "abs_rel": float("nan"),
            "delta_1_25": 0.0,
            "valid_coverage": 0.0,
            "n_valid_pixels": 0,
        }

    p = pred_depth_m[mask].astype(np.float64)
    g = gt_depth_m[mask].astype(np.float64)
    err = np.abs(p - g)
    ratio = np.maximum(p / g, g / p)

    return {
        "mae_m": float(np.mean(err)),
        "rmse_m": float(np.sqrt(np.mean((p - g) ** 2))),
        "abs_rel": float(np.mean(err / g)),
        "delta_1_25": float(np.mean(ratio < 1.25)),
        "valid_coverage": float(n_valid / n_gt),
        "n_valid_pixels": n_valid,
    }
