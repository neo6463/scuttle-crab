# Google Colab NVIDIA T4 GPU Guide

The `notebooks/` directory provides three reproducible notebooks tailored for **Google Colab (T4 GPU runtime)** with persistent output saving to Google Drive (`/content/drive/MyDrive/scuttle_crab_experiments/`).

## 1. How GPU Acceleration Is Used (and What Stays on CPU)

A critical distinction in MuJoCo workflows:

| Component | Standard MuJoCo (`01`, `02`) | MuJoCo MJX (`03`) | Where It Runs |
|---|---|---|---|
| Rigid-body physics step (`mj_step`) | C engine (`Mjsim`) | JAX/XLA (`mjx.step`) | **CPU** in `01`/`02`; **NVIDIA T4 GPU** (`jax.vmap`) in `03` |
| Headless camera & depth rendering | `mujoco.Renderer` (`MUJOCO_GL=egl`) | Not inside `vmap(mjx.step)` | **NVIDIA T4 GPU** (OpenGL EGL) |
| StereoSGBM depth & HSV+LBP | OpenCV / NumPy | — | **CPU** |
| MobileNetV3-Small & YOLO11n | PyTorch (`cuda`) | — | **NVIDIA T4 GPU** |

**Rule of thumb:** Use standard MuJoCo (`ScuttleSimEnv`) with `MUJOCO_GL=egl` whenever you need stereo RGB/depth camera frames or `Rangefinder` ToF sensors, and use **MuJoCo MJX** (`scuttle.simulation.mjx_rollout`) when running high-throughput parallel physics sweeps across hundreds of gait configurations on the T4 GPU.

## 2. Notebooks Overview

1. [`notebooks/01_scuttle_mujoco_setup_and_simulation.ipynb`](../notebooks/01_scuttle_mujoco_setup_and_simulation.ipynb)
   - Installs dependencies, builds `scuttle_v3.xml` + terrain scenes, renders overview & stereo images, and benchmarks locomotion across `paving`, `tile`, `grass`, `gravel`, `sand`, and `ice`.
2. [`notebooks/02_stereo_vision_depth_and_perception.ipynb`](../notebooks/02_stereo_vision_depth_and_perception.ipynb)
   - Evaluates OV9281 `StereoSGBM` depth against MuJoCo ground truth, runs Eq. (1) homography + Riddle Mode, and trains **MobileNetV3-Small** on the T4 GPU alongside the classical **HSV + LBP** baseline, saving `.pt` and `.npz` checkpoints to Google Drive.
3. [`notebooks/03_mjx_gpu_parallel_locomotion_experiments.ipynb`](../notebooks/03_mjx_gpu_parallel_locomotion_experiments.ipynb)
   - Installs `mujoco-mjx` + `jax[cuda12]`, verifies `jax.devices()` detects the T4 GPU, benchmarks parallel throughput across batch sizes (`1..256`), and sweeps `frequency × yaw_amplitude × lift_amplitude` across `paving_mjx.xml` and `sand_mjx.xml`.

## 3. Colab Quickstart Snippet

In a Colab cell with **Runtime → Change runtime type → T4 GPU**:

```bash
%env MUJOCO_GL=egl
!git clone https://github.com/neo6463/scuttle-crab.git /content/scuttle-crab
%cd /content/scuttle-crab
!pip install -q -r requirements-colab.txt
!pip install -q --no-deps -e .
```
