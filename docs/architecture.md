# SCUTTLE v3 System Architecture

This document describes the modular software, simulation, perception, and hardware architecture of **SCUTTLE v3** as grounded in the midterm IEEE paper (`research/paper/SCUTTLE_IEEE_Paper.pdf`) and parametric CAD pipeline (`hardware/cad/`).

## 1. End-to-End Dual-Branch Architecture

```
                         +-----------------------------+
                         |   Forward OV9281 Stereo     |
                         |   640x480 @ 15 fps (52 mm)  |
                         +--------------+--------------+
                                        |
              +-------------------------+-------------------------+
              |                                                   |
              v                                                   v
+---------------------------+                       +---------------------------+
| Branch 1: Riddle Mode     |                       | Branch 2: Ground Sense    |
| 1. Detect (YOLO11n / Sim) |                       | 1. Crop Bottom Band (ROI) |
| 2. Greedy IoU Track (5f)  |                       | 2. Terrain Classifier     |
| 3. Stereo Depth + Eq.(1)  |<--- MPU-6050 IMU ---->|    (HSV+LBP / MobileNetV3)|
|    Ground Homography      |     (100 Hz)          | 3. 1s Vote + IMU Gate     |
| 4. Attribute Card + HSV   |                       | 4. Gait Preset Select     |
| 5. 2-Clue Non-Naming Gen  |                       |    (or Wave Fallback)     |
+-------------+-------------+                       +-------------+-------------+
              |                                                   |
              v                                                   v
+---------------------------+                       +---------------------------+
| Express: TTS + SH1106 OLED|                       | 12-Ch Servo Bus + Watchdog|
| (6 pixel states)          |                       | 12x MG90S @ 6V (500 ms)   |
+---------------------------+                       +---------------------------+
                                                                  ^
                                                    3x VL53L1X ToF (Layout B)
```

## 2. Package Layout (`src/scuttle/`)

| Module | Responsibility | Key Types / Functions |
|---|---|---|
| `scuttle.config` | Single source of truth for SCUTTLE v3 dimensions, joint limits, MG90S specs, camera intrinsics, and Layout B ToF poses | `SCUTTLE_CONFIG`, `ScuttleConfig`, `LEG_NAMES` |
| `scuttle.simulation.build_model` | Programmatic MJCF builder for full CAD visual model (`scuttle_v3.xml`) and MJX GPU primitive model (`scuttle_v3_mjx.xml`) | `build_mjcf_xml`, `build_all_models` |
| `scuttle.simulation.scenes` | MuJoCo terrain scene composer with `priority=2` ground overrides | `TERRAIN_PARAMS`, `build_all_scenes` |
| `scuttle.simulation.env` | Headless simulation wrapper (`egl`/`osmesa`), sensors, stereo RGB/depth rendering, and granular drag | `ScuttleSimEnv`, `SimState` |
| `scuttle.simulation.gaits` | Phase-continuous 6-leg & 4-leg gait synthesis with smooth blending and `LM/RM` ±45° clamping | `GaitGenerator`, `GAIT_PRESETS` |
| `scuttle.simulation.adaptive_controller` | `fixed_tripod`, `vision_imu` (temporal vote + IMU vibration gate), and `oracle` controllers | `AdaptiveGaitController`, `ControllerMode` |
| `scuttle.simulation.mjx_rollout` | JAX `vmap` + `jit` parallel MuJoCo MJX rollout engine for GPU gait parameter sweeps | `batched_gait_rollout`, `mjx_available` |
| `scuttle.vision.stereo` | OpenCV `StereoSGBM` disparity/depth, body-frame point cloud, and obstacle zone clearances | `StereoDepthEstimator`, `evaluate_depth_against_ground_truth` |
| `scuttle.vision.homography` | MPU-6050 complementary filter + Paper Eq. (1) ray-to-ground intersection | `IMUComplementaryFilter`, `project_pixel_to_ground` |
| `scuttle.vision.terrain` | Bottom-band look-ahead ROI, HSV+LBP classical baseline, MobileNetV3-Small wrapper, and entropy monitor | `HSVLBPTerrainClassifier`, `MobileNetV3TerrainClassifier`, `GroundSenseMonitor` |
| `scuttle.vision.riddle` | Greedy IoU tracker (5-frame vote), 12-class COCO attribute cards, HSV hue cues, and zero-leakage riddle generator | `GreedyIoUTracker`, `RiddleGenerator`, `ATTRIBUTE_CARDS` |
| `scuttle.vision.perception` | Unified synchronous perception tick fusing stereo, homography, Riddle Mode, Ground Sense, and ToF | `ScuttlePerceptionPipeline`, `PerceptionState` |
| `scuttle.hardware` | Hardware `Protocol` interfaces, MuJoCo simulation adapters, and Raspberry Pi 5 drivers | `Sim*`, `Pi5*`, `rad_to_mg90s_pulse_us` |

## 3. Kinematic & Coordinate Conventions

- **Body Frame `B`:** `+X` forward, `+Y` left, `+Z` up. In the CAD standing pose, ground is `z_B = 0` and the tray underside is `z_B = 0.0936 m`.
- **Pod Frame `P`:** Origin at the yaw servo axis (`z_B = 0.0575 m`, `-0.0361 m` below tray underside), `+P_x` pointing radially outward at hip azimuth (`±45°`, `±90°`, `±135°`).
- **Lift Frame `L`:** Located at `(c = 0.028 m, 0, z_L = 0.009 m)` in `P`. Lift hinge axis is `(0, -1, 0)` so positive lift angle raises the TPU foot upward (`+58°` yields `49.9 mm` step height, `+68°` yields `62.0 mm` vertical lift).
- **Software Safety Bounds:** Corner yaw (`LF/RF/LR/RR`) `±70°`; middle yaw (`LM/RM`) **`±45°`** (enforced across CAD checks, MuJoCo `jnt_range`, `GaitGenerator`, and `Pi5ServoController`); lift `[-30°, +68°]`.
