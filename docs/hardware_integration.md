# Raspberry Pi 5 Hardware Integration Guide

SCUTTLE v3 separates high-level perception on a **Raspberry Pi 5** from deterministic servo PWM generation via a clean Python `Protocol` boundary (`src/scuttle/hardware/interfaces.py`). Because all vision and locomotion modules talk strictly to these protocols, the exact same perception and gait stack runs against either `Sim*` adapters (MuJoCo) or `Pi5*` drivers (physical hardware).

## 1. Hardware Component Mapping

| Subsystem | Physical Part | Bus / Interface | Software Driver (`src/scuttle/hardware/pi5_drivers.py`) |
|---|---|---|---|
| **Compute** | Raspberry Pi 5 + Active Cooler | CSI, I2C, UART | Host runtime |
| **Stereo Vision** | 2× Arducam OV9281 (52 mm baseline, 75° B0165 lens) | Dual MIPI CSI-2 / V4L2 | `Pi5OV9281StereoCamera` |
| **ToF Clearance** | 3× VL53L1X (Layout B: Left, Right, Rear, 8° up) | I2C (`0x30`, `0x31`, `0x32` via XSHUT/mux) | `Pi5VL53L1XArray` |
| **IMU** | MPU-6050 6-axis accel + gyro | I2C (`0x68`, 100 Hz) | `Pi5MPU6050IMU` |
| **Servo Bus** | 12× TowerPro MG90S @ 6 V (Pololu Mini Maestro 12-ch / PCA9685) | UART `/dev/ttyAMA0` (115200 bps) / I2C | `Pi5ServoController` |
| **Face Display** | 1.3" 128×64 SH1106 OLED | I2C (`0x3C`) | `Pi5SH1106OLED` |
| **Power** | 18650 cell (Keystone 1042) + 5 V/5 A+ regulator + 6 V servo rail | Power rail | Hardware e-stop + 500 ms watchdog |

## 2. Built-In Safety Protections (`Pi5ServoController`)

1. **Middle-Leg Yaw Clamp:** `LM` and `RM` yaw commands are clamped to **`±45°`** before PWM pulse conversion (`checks_v3.json` confirmed `body/tray` interference beyond `±45°` at `+68°` lift).
2. **Corner-Leg & Lift Clamp:** Corner legs (`LF/RF/LR/RR`) clamp to `±70°` yaw; all lifts clamp to `[-30°, +68°]`.
3. **MG90S PWM Bounds:** Angles map linearly onto `[500, 2500] µs` centered at `1500 µs` via `rad_to_mg90s_pulse_us()`.
4. **500 ms Watchdog & E-Stop:** Calling `check_watchdog()` disables all 12 servo PWM channels (`target = 0` on Pololu Maestro) if no fresh command arrives within `0.500 s`.

## 3. Camera Calibration Integration

Run Zhang's planar checkerboard calibration (`cv2.calibrateCamera` / `cv2.stereoCalibrate`) on the physical OV9281 pair, export `camera_matrix`, `image_width`, `image_height`, and `baseline_m` to YAML, and load it directly via:

```python
from scuttle.vision.stereo import StereoCameraConfig, StereoDepthEstimator

cam_cfg = StereoCameraConfig.from_yaml("calib/ov9281_stereo.yaml")
depth_estimator = StereoDepthEstimator(cam_cfg)
```

## 4. Current Physical Integration Status

- **Completed:** Full parametric CAD (`hardware/cad/`), Snapmaker U1 3MF print plates (`hardware/models/v3/3mf/`), BOM (`docs/BOM.md`), and simulation-verified HAL protocols (`tests/test_hardware_interfaces.py`).
- **Pending:** 3D printing Snapmaker U1 plates E–M, finalizing the 12-ch servo controller and 5 V/5 A regulator mounts in the 14.5 mm upper-tray pocket, running live I2C/CSI bring-up on the Raspberry Pi 5, and capturing the 1,500-frame dataset.
