"""Unified dual-branch perception pipeline combining Stereo, Riddle Mode, and Ground Sense."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from scuttle.config import SCUTTLE_CONFIG, ScuttleConfig
from scuttle.vision.homography import IMUComplementaryFilter
from scuttle.vision.riddle import (
    ColorBlobDetector,
    Detection,
    GreedyIoUTracker,
    RiddleGenerator,
    RiddleOutput,
    dominant_hsv_color_name,
    localize_detection,
)
from scuttle.vision.stereo import StereoCameraConfig, StereoDepthEstimator, StereoDepthResult
from scuttle.vision.terrain import GroundSenseMonitor, TerrainPrediction


@dataclass
class PerceptionState:
    """Combined outputs from a single forward visual + IMU + ToF perception tick."""

    stereo: StereoDepthResult
    detections: List[Detection]
    riddles: List[RiddleOutput]
    terrain: Optional[TerrainPrediction]
    roll_rad: float
    pitch_rad: float
    oled_expression: str
    tof_distances_m: Dict[str, float] = field(default_factory=dict)


class ScuttlePerceptionPipeline:
    """End-to-end dual-branch perception pipeline (Riddle Mode + Ground Sense + Stereo)."""

    def __init__(
        self,
        cam_cfg: Optional[StereoCameraConfig] = None,
        detector=None,
        ground_sense: Optional[GroundSenseMonitor] = None,
        cfg: ScuttleConfig = SCUTTLE_CONFIG,
    ) -> None:
        self.cfg = cfg
        self.cam_cfg = cam_cfg or StereoCameraConfig.from_scuttle_config(cfg)
        self.stereo_estimator = StereoDepthEstimator(self.cam_cfg)
        self.imu_filter = IMUComplementaryFilter(alpha=0.98)
        self.detector = detector or ColorBlobDetector()
        self.tracker = GreedyIoUTracker(iou_threshold=0.3, max_age=5)
        self.riddle_gen = RiddleGenerator()
        self.ground_sense = ground_sense

    def reset(self) -> None:
        self.imu_filter.reset()
        self.tracker.reset()
        if self.ground_sense is not None:
            self.ground_sense.reset()

    def process(
        self,
        left_rgb: np.ndarray,
        right_rgb: np.ndarray,
        imu_accel_m_s2: Optional[np.ndarray] = None,
        imu_gyro_rad_s: Optional[np.ndarray] = None,
        dt: float = 0.1,
        tof_distances_m: Optional[Dict[str, float]] = None,
    ) -> PerceptionState:
        """Run one synchronous perception cycle over stereo, IMU, and ToF inputs."""
        if imu_accel_m_s2 is not None and imu_gyro_rad_s is not None:
            roll_rad, pitch_rad = self.imu_filter.update(imu_accel_m_s2, imu_gyro_rad_s, dt)
        else:
            roll_rad, pitch_rad = self.imu_filter.roll_rad, self.imu_filter.pitch_rad

        stereo_res = self.stereo_estimator.estimate(left_rgb, right_rgb)
        detections = self.detector.detect(left_rgb)
        tracks = self.tracker.update(detections)

        riddles: List[RiddleOutput] = []
        oled_expr = "idle"
        for tr in tracks:
            confirmed = tr.confirmed_class
            if confirmed is not None:
                dist_m, bearing = localize_detection(
                    tr.bbox_xyxy,
                    self.cam_cfg.K,
                    depth_m=stereo_res.depth_m,
                    camera_height_m=self.cfg.camera.eye_height_standing_m,
                    roll_rad=roll_rad,
                    pitch_rad=pitch_rad,
                )
                color_cue = dominant_hsv_color_name(left_rgb, tr.bbox_xyxy)
                riddle = self.riddle_gen.generate(
                    confirmed,
                    color_cue=color_cue,
                    bearing=bearing,
                    distance_m=dist_m,
                    confidence=tr.mean_confidence,
                )
                riddles.append(riddle)
                oled_expr = "oops" if riddle.needs_closer_look else "happy"
            elif len(tr.class_history) >= 2:
                oled_expr = "curious"

        terrain_pred = None
        if self.ground_sense is not None:
            terrain_pred = self.ground_sense.process_frame(left_rgb)
            if oled_expr == "idle":
                oled_expr = "working"

        return PerceptionState(
            stereo=stereo_res,
            detections=detections,
            riddles=riddles,
            terrain=terrain_pred,
            roll_rad=roll_rad,
            pitch_rad=pitch_rad,
            oled_expression=oled_expr,
            tof_distances_m=dict(tof_distances_m or {}),
        )
