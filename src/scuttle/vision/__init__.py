"""Modular computer vision package for SCUTTLE v3."""

from scuttle.vision.homography import GroundProjection, IMUComplementaryFilter, project_pixel_to_ground
from scuttle.vision.perception import PerceptionState, ScuttlePerceptionPipeline
from scuttle.vision.riddle import (
    ATTRIBUTE_CARDS,
    ColorBlobDetector,
    Detection,
    GreedyIoUTracker,
    RiddleGenerator,
    RiddleOutput,
    YOLO11Detector,
)
from scuttle.vision.stereo import (
    StereoCameraConfig,
    StereoDepthEstimator,
    StereoDepthResult,
    evaluate_depth_against_ground_truth,
)
from scuttle.vision.terrain import (
    GroundSenseMonitor,
    HSVLBPTerrainClassifier,
    MobileNetV3TerrainClassifier,
    SEEN_TERRAINS,
    TerrainPrediction,
    extract_ground_patch,
    extract_hsv_lbp_features,
)

__all__ = [
    "ATTRIBUTE_CARDS",
    "ColorBlobDetector",
    "Detection",
    "GreedyIoUTracker",
    "GroundProjection",
    "GroundSenseMonitor",
    "HSVLBPTerrainClassifier",
    "IMUComplementaryFilter",
    "MobileNetV3TerrainClassifier",
    "PerceptionState",
    "RiddleGenerator",
    "RiddleOutput",
    "SEEN_TERRAINS",
    "ScuttlePerceptionPipeline",
    "StereoCameraConfig",
    "StereoDepthEstimator",
    "StereoDepthResult",
    "TerrainPrediction",
    "YOLO11Detector",
    "evaluate_depth_against_ground_truth",
    "extract_ground_patch",
    "extract_hsv_lbp_features",
    "project_pixel_to_ground",
]
