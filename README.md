# SCUTTLE v3 — Embodied Computer Vision Hexapod

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![MuJoCo 3.3](https://img.shields.io/badge/Physics-MuJoCo%20%2B%20MJX-2A7B76.svg)](simulation/assets/scuttle_v3.xml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Colab T4 GPU](https://img.shields.io/badge/Google%20Colab-T4%20GPU%20Notebooks-orange.svg)](docs/colab_gpu_guide.md)

**SCUTTLE** is a compact, low-cost, six-legged (12-DOF, 2-DOF/leg) embodied computer vision hexapod designed at Central Asian University for the 4th-year Computer Vision course (*Category B: Robotics and Embodied Computer Vision*). From a single forward-facing visual stream paired with an MPU-6050 IMU and three Layout-B VL53L1X Time-of-Flight (ToF) sensors, SCUTTLE drives two tightly coupled behaviours:

1. **Riddle Mode** — Detects everyday objects from a low near-ground viewpoint (`11.3 cm` eye height), stabilizes detections via 5-frame IoU tracking, estimates metric distance via stereo depth or IMU-compensated ground homography, fuses live HSV color and bearing cues with per-class semantic attribute cards, and speaks non-naming two-clue riddles (0% name/synonym leakage).
2. **Ground Sense** — Classifies the look-ahead ground patch 1–2 steps ahead (`paving`, `tile`, `grass`, `gravel`, `sand`, plus unseen-domain rejection) and switches gait presets proactively before foot-ground contact, falling back conservatively to a 5-feet-down `wave` gait on high uncertainty or IMU shock.

<p align="center">
  <img src="docs/renders/v3/hero.png" alt="SCUTTLE v3 Spider Hero Render" width="48%"/>
  <img src="docs/renders/v3/showcase_v3.png" alt="SCUTTLE v3 Mechanical Showcase" width="48%"/>
</p>

---

## Table of Contents

- [Project Objectives & Academic Foundation](#project-objectives--academic-foundation)
- [Repository Structure](#repository-structure)
- [System Architecture & Modular Design](#system-architecture--modular-design)
- [Verified Mechanical, Simulation & CV Results](#verified-mechanical-simulation--cv-results)
- [Verification Matrix: Verified vs. Pending](#verification-matrix-verified-vs-pending)
- [Local Installation & Quickstart](#local-installation--quickstart)
- [Google Colab NVIDIA T4 GPU Notebooks](#google-colab-nvidia-t4-gpu-notebooks)
- [Raspberry Pi 5 Hardware Integration](#raspberry-pi-5-hardware-integration)
- [Citation & Acknowledgements](#citation--acknowledgements)

---

## Project Objectives & Academic Foundation

All original academic deliverables, midterm submissions, and literature references are preserved in [`research/`](research/):

- **Midterm IEEE Paper:** [`research/paper/SCUTTLE_IEEE_Paper.pdf`](research/paper/SCUTTLE_IEEE_Paper.pdf) (LaTeX source: [`SCUTTLE_IEEE_Paper.tex`](research/paper/SCUTTLE_IEEE_Paper.tex))
- **Academic Poster:** [`SCUTTLE_Academic_Poster_A0.pdf`](research/poster/SCUTTLE_Academic_Poster_A0.pdf) (ISO A0), [`SCUTTLE_Academic_Poster_A1.pdf`](research/poster/SCUTTLE_Academic_Poster_A1.pdf) (ISO A1), [`preview.png`](research/poster/SCUTTLE_Academic_Poster_preview.png), and reproducible generator [`build_poster.py`](research/poster/build_poster.py)
- **Initial Project Proposal:** [`research/proposal/SCUTTLE_proposal.pdf`](research/proposal/SCUTTLE_proposal.pdf) (documents the evolution from the 2 Nov litter-pickup scope to the focused Category B Riddle Mode + Ground Sense system)
- **Presentation & Speaker Notes:** [`SCUTTLE_presentation.html`](research/presentation/SCUTTLE_presentation.html) (interactive HTML deck), [`SCUTTLE_presentation.pdf`](research/presentation/SCUTTLE_presentation.pdf), [`SCUTTLE_speaker_notes.md`](research/presentation/SCUTTLE_speaker_notes.md), and simulation clips in [`research/presentation/clips/`](research/presentation/clips/)
- **Literature References (`[1]`–`[15]`):** [`research/references/INDEX.md`](research/references/INDEX.md) and [`references.bib`](research/references/references.bib)
- **Course Guidelines:** [`research/course_guidelines/`](research/course_guidelines/)

The project investigates three falsifiable hypotheses from the paper:
- **H1 (See):** Low-viewpoint fine-tuning of quantised YOLO11n dominates model capacity over COCO-only weights ($\text{mAP}@0.5 \ge 0.60$ at $\ge 8\text{ Hz}$ on Raspberry Pi 5).
- **H2 (Describe):** Attribute cards + live camera cues achieve $\ge 70\%$ blind-listener solve rate within two clues with $0\%$ name leakage.
- **H3 (Sense & Adapt):** Look-ahead terrain classification (`MobileNetV3-Small` vs. `HSV+LBP` baseline, $\text{macro-F1} \ge 0.85$) enables proactive gait switching that reduces slip and sinkage on compliant/slippery surfaces compared to a fixed tripod gait.

---

## Repository Structure

```text
scuttle-crab/
├── README.md                     # Project overview, benchmarks, and setup guide
├── LICENSE                       # MIT License
├── NOTICE                        # Third-party library & research attributions
├── CITATION.cff                  # Machine-readable citation metadata
├── pyproject.toml                # Python package definition (src/ layout)
├── requirements.txt              # Local simulation, CV & testing dependencies
├── requirements-colab.txt        # Google Colab T4 GPU dependencies (incl. MJX & JAX)
├── research/                     # Midterm IEEE paper, academic poster, proposal, slides, clips & 15 references
├── hardware/
│   ├── cad/                      # Parametric CadQuery B-rep scripts (v1, v2, v3)
│   ├── analysis/                 # Verified JSON/CSV/PNG checks & gait studies (v1, v2, v3)
│   └── models/                   # Watertight STL (v1-v3), Snapmaker U1 3MF (v3), STEP (v3)
├── simulation/
│   └── assets/                   # Self-contained SCUTTLE v3 MJCFs, STL meshes & 19 terrain/perception scenes
├── src/scuttle/
│   ├── config.py                 # Single source of truth for v3 CAD dimensions, limits & sensors
│   ├── simulation/               # MuJoCo env, MJCF builder, terrain scenes, gaits, MJX + MuJoCo Warp batched rollouts
│   ├── vision/                   # StereoSGBM, Eq.(1) homography, Ground Sense & Riddle Mode
│   └── hardware/                 # Hardware Protocols, MuJoCo sim adapters & Pi 5 driver layer
├── notebooks/                    # 3 reproducible Google Colab NVIDIA T4 GPU notebooks
├── experiments/                  # Reproducible validation scripts & verified JSON/PNG/MP4 results (see results/RESULTS.md)
├── tests/                        # 17 pytest unit & integration tests (incl. MJX/Warp parity)
└── docs/                         # Architecture, Pi 5 integration, Colab GPU, status & CAD versions
```

---

## System Architecture & Modular Design

See [`docs/architecture.md`](docs/architecture.md) for the complete architecture diagram and coordinate frame definitions. Key design principles:

- **Simulation (`scuttle.simulation`):** Programmatic MJCF generation (`build_model.py`, `scenes.py`) using CAD-accurate masses (`832.1 g` in MJCF vs `832.2 g` CAD estimate), `LM/RM` ±45° software yaw limits, TowerPro MG90S `0.2157 N·m` stall torque bounds, dual OV9281 stereo cameras (`52 mm` baseline, `75°` HFOV), MPU-6050 IMU, and Layout-B 3× VL53L1X rangefinders tilted `8°` upward. Terrain geoms use `priority="2"` to override foot `priority="1"` contact parameters cleanly.
- **Computer Vision (`scuttle.vision`):**
  - *Stereo Depth (`stereo.py`):* OpenCV `StereoSGBM` disparity-to-metric depth, body-frame 3D point clouds, and left/center/right obstacle clearance zones.
  - *Ground Homography (`homography.py`):* Exact implementation of Paper Eq. (1) intersecting camera rays with an IMU complementary-filtered ground plane.
  - *Ground Sense (`terrain.py`):* Bottom-band look-ahead ROI cropper, classical HSV + 8-neighbor LBP baseline (`HSVLBPTerrainClassifier`), optional PyTorch `MobileNetV3TerrainClassifier`, and temporal/entropy voting (`GroundSenseMonitor`).
  - *Riddle Mode (`riddle.py`):* `GreedyIoUTracker` (`IoU >= 0.3`, 5-frame majority vote), 12-class COCO attribute cards with regex word-boundary forbidden-term guards, HSV color extraction, and active-vision fallback.
- **Hardware Abstraction (`scuttle.hardware`):** `Protocol` interfaces (`StereoCameraInterface`, `ToFArrayInterface`, `IMUInterface`, `ServoBusInterface`, `OLEDDisplayInterface`) implemented identically by MuJoCo `Sim*` adapters and Raspberry Pi 5 `Pi5*` drivers (with `500 ms` watchdog, `LM/RM ±45°` clamp, and `estop()`).

---

## Verified Mechanical, Simulation & CV Results

> All numbers below are directly observed from the deterministic CAD verification logs (`hardware/analysis/v3/`) and the runnable simulation/CV experiments in `experiments/results/`. **No real-world or neural benchmark numbers are fabricated.**

### 1. Mechanical Evolution & CAD Verification (`hardware/analysis/v3/`)

| Metric | v1 (Tub) | v2 (Crab) | v3 (Spider) | Source |
|---|---:|---:|---:|---|
| Total mass (est.) | 1214 g | 866.6 g | **832.2 g** | `checks_v3.json` |
| Max vertical foot lift | — | 54.3 mm | **62.0 mm** | `checks_v3.json` |
| 6-leg tripod min stability margin | 47.4 mm | 32.5 mm | **37.01 mm** | `gait_results_v3.json` |
| 6-leg wave min stability margin | 53.5 mm | 31.8 mm | **39.40 mm** | `gait_results_v3.json` |
| Static interference (standing pose) | 0 | 0 | **0 (633 pairs)** | `checks_v3.json` |
| ToF leg occlusion (Layout B, tripod) | — | 0.35% | **0.35%** | `tof_layout_comparison.json` |

### 2. MuJoCo Physics & Terrain Locomotion Validation (`experiments/results/gait_validation.json`)

Measured over 4.0 s continuous walking trials (`dt = 0.002 s`) in C MuJoCo on the full scenes, **after** the GPU-sweep preset update in Section 4 (MuJoCo simulation only). Torque columns use the MG90S budget applied throughout: worst-servo time-mean |τ| (continuous, target ≤ 40 %) and the 95th percentile of the per-step maximum |τ| over all 12 servos (dynamic, limit < 70 %).

| Terrain | Gait Preset | Speed (mm/s) | Mean Torso Z (mm) | Mean Stance Slip (mm/s) | Worst-Servo Mean (% Stall) | P95 Torque (% Stall) |
|---|---|---:|---:|---:|---:|---:|
| `paving` | `tripod` | 43.59 | 93.92 | 23.10 | 47.6% | 100.0% |
| `tile` | `tripod` | 46.18 | 94.00 | 26.16 | 26.7% | 50.1% |
| `tile` | `tripod_short` | **52.70** | 93.49 | 29.29 | 28.3% | 50.5% |
| `grass` | `tripod` | 31.71 | 90.46 | 55.15 | 31.8% | 76.9% |
| `grass` | `tripod_high` | 21.90 | 90.21 | **31.46** (−43%) | 24.5% | **59.7%** |
| `gravel` | `tripod` | 35.71 | 94.09 | 29.10 | 35.3% | 97.9% |
| `gravel` | `ripple` | 19.13 | 94.29 | **12.11** (−58%) | 25.7% | **53.1%** |
| `sand` | `tripod` | 16.06 | 88.50 | 79.26 | 26.3% | 100.0% |
| `sand` | `wave` | 4.39 | 89.29 | **30.85** (−61%) | 18.5% | 97.6% |
| `ice` | `tripod` | 40.83 | 93.99 | 30.17 | 22.9% | 34.3% |
| `ice` | `tripod_short` | **46.20** | 93.48 | 34.40 | 24.8% | 37.8% |
| `paving` | `crawl_4leg` | 7.98 | 93.48 | 13.75 | 27.3% | 91.6% |

`paving`/`tripod` and `sand`/`wave` still exceed the < 70 % dynamic bound in simulation; the sweep found no same-pattern replacement with margin, so both are flagged as open hardware risks in [`docs/limitations_and_status.md`](docs/limitations_and_status.md). On the 22.0 s `multi_terrain_course` run, `oracle` switching made 2 transitions (`tripod → tripod_high → wave`, `20.82 mm/s`, `0.39°` mean |roll|) versus `fixed_tripod` (`30.81 mm/s`, 0 switches); the full-course closed-loop comparison is in Section 6.

### 3. Stereo Vision, Ground Homography & Perception Validation

| Benchmark | Measured Result | Reference File |
|---|---|---|
| OV9281 StereoSGBM vs. MuJoCo GT Depth | **MAE = 0.0445 m**, RMSE = 0.1271 m, AbsRel = 6.42%, **$\delta < 1.25 = 92.29\%$** (`137,397` valid px) | [`stereo_depth_validation.json`](experiments/results/stereo_depth_validation.json) |
| Target Distance Localization (3 targets) | Red box: stereo `0.339 m` / homography `0.417 m` (GT center `0.413 m`); Green cyl: `0.604 m` / `0.676 m` (`0.681 m`); Blue box: `0.843 m` / `0.873 m` (`0.920 m`) | [`stereo_depth_validation.json`](experiments/results/stereo_depth_validation.json) |
| Layout-B 3× VL53L1X ToF Rangefinders | Left `0.386 m`, Right `0.537 m`, Rear `0.447 m` | [`stereo_depth_validation.json`](experiments/results/stereo_depth_validation.json) |
| Ground Sense HSV+LBP (MuJoCo patches) | **100%** accuracy on 30 held-out patches (50 train patches across 5 seen surfaces) | [`perception_validation.json`](experiments/results/perception_validation.json) |
| Riddle Mode 12-Class Lexical Audit | **0 / 12** forbidden-term or synonym leaks; end-to-end 3-object riddles confirmed | [`perception_validation.json`](experiments/results/perception_validation.json) |

<p align="center">
  <img src="experiments/results/stereo_depth_validation.png" alt="OV9281 StereoSGBM vs MuJoCo Ground Truth Depth" width="90%"/>
</p>

> **Sections 4–7 are workstation results:** MuJoCo / MuJoCo Warp / MJX simulation and benchmarks on one Windows 11 PC with an RTX 4050 Laptop GPU (6 GB). They are not physical-robot, Raspberry Pi 5, or listener-study measurements. Every table is regenerated from the JSONs by `experiments/summarize_results.py` → [`experiments/results/RESULTS.md`](experiments/results/RESULTS.md).

### 4. GPU-Parallel Locomotion Sweep & Preset Update (`experiments/results/gpu_gait_sweep/`)

jaxlib has no CUDA build for native Windows, so on this workstation MJX runs on CPU (`jax.devices()` → `TFRT_CPU_0`); the GPU path is **MuJoCo Warp** (`scuttle.simulation.warp_rollout`, CUDA graphs). Throughput on `paving_mjx` (`experiments/results/throughput/sim_throughput.json`):

| Engine | Parallel worlds | Env-steps/s |
|---|---:|---:|
| C MuJoCo `mj_step`, 1 thread | 1 | 43,058 |
| C MuJoCo `mujoco.rollout`, 12 threads | 64 | 319,554 |
| MJX on JAX-CPU | 64 | 3,328 |
| MuJoCo Warp, RTX 4050 Laptop | 1,024 | 759,447 |
| MuJoCo Warp, RTX 4050 Laptop | 4,096 | **999,316** |

A 1,024-config Sobol sweep (pattern, frequency, yaw/lift amplitude, duty factor, stance lift; 4 s each) ran on every `<terrain>_mjx` scene in 4–9 s of GPU time per terrain. Feasible configs (worst servo ≤ 40 %, p95 < 70 %, stable, straight): paving 120, tile 579, grass 90, gravel 252, sand 40, ice 611. Warp agrees with C MuJoCo within ~3 % on paving/grass/sand but is optimistic on low-friction tile/ice, so **every adopted preset was re-validated on C MuJoCo full scenes**, and `tripod_short` additionally over the whole course:

| Preset (terrain) | Before → After (C MuJoCo, 4 s) | Why it changed |
|---|---|---|
| `tripod_short` (tile, ice) | 20.9 → **52.7** mm/s on tile, 20.4 → **46.2** mm/s on ice; p95 42.4 → 50.5 % / 32.2 → 37.8 % | 2.3–2.5× faster within budget; oracle course 113.5 → 92.4 s. The faster first pick (yaw 14.1°) yawed off the course, so yaw is capped at ≤ 10° |
| `tripod_high` (grass) | p95 **90.4 → 59.7 %**, worst servo 28.1 → 24.5 %, slip 41.1 → 31.5 mm/s at equal speed (22.1 → 21.9 mm/s) | Back inside the < 70 % dynamic bound |
| `ripple` (gravel) | 15.1 → **19.1** mm/s, p95 **73.3 → 53.1 %** | Faster and inside the bound |

Selection scripts: `experiments/select_gait_presets.py` and `experiments/course_check_presets.py`. Pareto plot: `gait_sweep_warp_pareto.png`. The grid video below replays 16 of the 1,024 worlds from **one** batched GPU rollout (green = meets the MG90S budget and stability limits, red = violates):

<p align="center">
  <img src="experiments/results/gpu_gait_sweep/parallel_worlds_tile.png" alt="16 gait configurations simulated in one batched MuJoCo Warp rollout on tile" width="90%"/>
</p>

Videos: [`parallel_worlds_tile.mp4`](experiments/results/gpu_gait_sweep/parallel_worlds_tile.mp4), [`parallel_worlds_sand.mp4`](experiments/results/gpu_gait_sweep/parallel_worlds_sand.mp4) (`experiments/render_parallel_worlds.py`).

### 5. Ground Sense — MobileNetV3-Small vs HSV+LBP (RQc, simulation; `experiments/results/ground_sense/`)

4,400 domain-randomised MuJoCo frames (lighting, texture scale/tint, reflectance, camera pose): 5 seen surfaces split 60/20/20 by episode, plus unseen `rubber` and `carpet`.

| Model | Test acc. | Test macro-F1 | Unseen AUROC (entropy) | Unseen rejected @ val-95 % | Open-set macro-F1 | Median latency (this PC) |
|---|---:|---:|---:|---:|---:|---|
| HSV+LBP ridge | 0.895 | 0.893 | 0.317 | 0.2 % | 0.615 | 0.57 ms (CPU) |
| MobileNetV3-Small (ImageNet init) | **0.991** | **0.991** | **0.732** | 14.2 % | **0.732** | 6.82 ms (GPU fp32, batch 1), 8.31 ms (CPU) |

Unseen surfaces cost both models ≈0.26–0.28 macro-F1: MobileNetV3 forces 200 of the 400 unseen frames into `paving` and 158 into `sand`, so open-set rejection remains the weak point before the real RQc capture. The fp16 checkpoint (`mobilenetv3_small_terrain_fp16.pt`, 3.0 MB) and confusion matrices are committed; the rendered dataset (`data/`) is not.

### 6. Closed-Loop Terrain-Adaptive Walking (RQd, simulation; `experiments/results/closed_loop/`)

`multi_terrain_course` (paving → grass → sand → tile, goal x = 1.30 m), all controllers stepped in lock-step; camera at ~15 Hz into Ground Sense (MobileNetV3) + IMU gating:

| Controller | Time to goal (s) | Mean speed (mm/s) | Grass slip (mm/s) | Sand slip (mm/s) | Worst servo (% stall) | Switch latency at grass→sand (s) |
|---|---:|---:|---:|---:|---:|---:|
| `fixed_tripod` | **44.2** | **29.41** | 54.3 | 72.3 | 30.5 | — |
| `vision_imu` | 98.1 | 13.25 | 19.9 | 51.9 | 24.9 | −53.2 |
| `oracle` (look-ahead 0.14 m) | 92.4 | 14.08 | 25.0 | 36.1 | 22.7 | −19.0 |
| `vision_imu_delayed` | 113.6 | 11.45 | 27.3 | **28.5** | **20.7** | −15.4 |
| `vision_imu_hsv` | 106.3 | 12.23 | 19.9 | 53.2 | 25.2 | −70.0 |

Adaptive gaits roughly halve stance slip on grass and sand and lower servo load, at a large speed cost (the slow `wave` on sand). Mean |roll| and |pitch| stay below 1° for every controller; sinkage on sand is not reduced (3.9–4.5 mm for every controller). The camera's ground patch is ~0.37 m ahead, wider than the 0.35 m grass/sand strips, so undelayed `vision_imu` switches tens of seconds early; `vision_imu_delayed` holds each label until the front feet reach the patch (ideal simulator odometry) and lands within ±3 s at paving→grass and sand→tile. Ground Sense frame accuracy vs. patch ground truth: 0.818 (`vision_imu`), 0.880 (`delayed`), 0.236 for HSV+LBP (76 % of its frames were rejected as unsure). Side-by-side video: [`closed_loop_course.mp4`](experiments/results/closed_loop/closed_loop_course.mp4).

### 7. Riddle Mode Detector Pipeline (RQa, workstation; `experiments/results/riddle_yolo11n/`)

`experiments/riddle_yolo11n.py` covers the 12-class scene-level 60/20/20 split, fine-tuning, ONNX / static-INT8 ONNX / NCNN export, latency, and integration with `ScuttlePerceptionPipeline`. Without the low-view dataset it was exercised on the COCO128 images containing Riddle classes (85 images; demo test mAP50 = 0.264, **not** an H1 result). Pretrained YOLO11n at 320 px on `bus.jpg`, end-to-end median on this PC: CUDA fp32 12.9 ms, CPU PyTorch 17.7 ms, ONNX fp32 CPU 11.0 ms, **INT8 ONNX CPU 9.1 ms**, NCNN CPU 16.7 ms (every backend returns 5 detections: 4 × person + bus). INT8 quantisation keeps the Detect-head decode tail in float; quantising it with one shared scale produced zero detections. Raspberry Pi 5 latency is still pending hardware.

---

## Verification Matrix: Verified vs. Pending

| Subsystem / Research Objective | Status | Notes |
|---|---|---|
| SCUTTLE v3 CAD, B-rep checks, STLs/3MFs/STEPs | **Verified** | Ready for Snapmaker U1 printing (`hardware/models/v3/`) |
| MuJoCo physics, terrain scenes & stereo/ToF/IMU | **Verified (Sim)** | 17/17 `pytest` tests (Windows native OpenGL; EGL on Linux) + reproducible experiment scripts |
| GPU-parallel gait sweep (MuJoCo Warp) & preset update | **Verified (Sim, GPU workstation)** | 1,024 configs × 6 terrains; adopted presets re-validated on C MuJoCo ([`RESULTS.md`](experiments/results/RESULTS.md)) |
| MJX (JAX) batched rollouts | **Verified on CPU only** | Matches C MuJoCo; native Windows has no CUDA jaxlib, so `jax.devices()` = CPU there |
| Ground Sense MobileNetV3-Small vs HSV+LBP | **Verified (Sim frames)** | Domain-randomised MuJoCo dataset, unseen rubber + carpet |
| Closed-loop adaptive walking (`multi_terrain_course`) | **Verified (Sim)** | `fixed_tripod` / `vision_imu` / `oracle` + side-by-side MP4 |
| Google Colab T4 GPU notebooks (MuJoCo, CV, MJX) | **Ready / Syntax-Validated** | Designed for Colab T4 GPU (`requirements-colab.txt`); notebook 03 also executed locally on CPU JAX (`experiments/results/nb03_mjx_local/`) |
| Raspberry Pi 5 HAL & safety layer | **Unit-Tested (Mock/Dry-Run)** | Live CSI/I2C/UART bring-up awaits physical hardware assembly |
| **RQa (See):** Low-view YOLO11n INT8 on Pi 5 | *Pending hardware & capture* | Protocol locked (1,500 frames, scene-level 60/20/20 split); train/split/INT8-ONNX/NCNN pipeline exercised on COCO128 + workstation latency only |
| **RQb (Describe):** Blind listener study ($\ge 20$ users) | *Pending hardware & capture* | Protocol locked ($\ge 70\%$ solve rate target, 0% name leakage) |
| **RQc (Sense):** Real 5-surface + unseen carpet trial | *Pending capture* | Protocol locked (`MobileNetV3-Small` vs `HSV+LBP`) |
| **RQd (Adapt):** Physical $10\times 3\text{ m}$ walking trials | *Pending hardware build* | Protocol locked (hardware e-stop + 500 ms watchdog) |

See [`docs/limitations_and_status.md`](docs/limitations_and_status.md) for all modelling assumptions and open mechanical items.

---

## Local Installation & Quickstart

### Prerequisites
- Python 3.10–3.12 (`uv` or `venv`)
- For headless MuJoCo rendering on Linux: EGL-capable GPU/Mesa driver (`MUJOCO_GL=egl`, automatically defaulted in `scuttle.__init__`). On Windows the default native OpenGL (WGL) backend is used; MuJoCo's Windows wheels have no EGL.
- Optional NVIDIA GPU rollouts: `pip install -e .[warp]` (MuJoCo Warp; works on native Windows). MJX on GPU needs Linux/Colab (`jax[cuda12]`).

### Setup

```bash
git clone https://github.com/neo6463/scuttle-crab.git
cd scuttle-crab

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
```

### Generate Assets, Run Tests & Reproduce Experiments

```bash
# 1. Regenerate MJCF robot models & all 19 MuJoCo terrain/perception scenes
python -m scuttle.simulation.build_model
python -m scuttle.simulation.scenes

# 2. Run the full test suite (17 tests; the MJX/Warp parity tests skip if those backends are missing)
pytest -v

# 3. Reproduce all validation experiments (outputs saved to experiments/results/)
python experiments/run_gait_validation.py
python experiments/run_stereo_depth_validation.py
python experiments/run_perception_pipeline.py

# 4. Workstation experiments (GPU optional; see experiments/results/RESULTS.md)
python experiments/run_gpu_gait_sweep.py --backend warp --batch 1024   # GPU gait sweep + C MuJoCo re-validation
python experiments/select_gait_presets.py                              # margin-based preset selection
python experiments/course_check_presets.py                             # course/heading check for tripod_short
python experiments/benchmark_sim_throughput.py                         # CPU vs MJX vs Warp env-steps/s
python experiments/render_parallel_worlds.py --terrain tile            # grid video of parallel GPU worlds
python experiments/train_ground_sense.py                               # RQc sim dataset + MobileNetV3 vs HSV+LBP
python experiments/run_closed_loop_course.py --with-hsv                # RQd sim closed loop + MP4
python experiments/riddle_yolo11n.py all                               # RQa pipeline: split/train/export/bench
python experiments/summarize_results.py                                # rebuild experiments/results/RESULTS.md
```

---

## Google Colab NVIDIA T4 GPU Notebooks

All notebooks automatically mount Google Drive and persist checkpoints, rendered figures, and sweep CSVs to `/content/drive/MyDrive/scuttle_crab_experiments/`. See [`docs/colab_gpu_guide.md`](docs/colab_gpu_guide.md) for details on CPU vs. GPU execution (including **MuJoCo MJX + JAX**).

| Notebook | Purpose | Colab Launch |
|---|---|---|
| `01_scuttle_mujoco_setup_and_simulation.ipynb` | MuJoCo setup, EGL rendering & multi-terrain gait benchmarks | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/neo6463/scuttle-crab/blob/main/notebooks/01_scuttle_mujoco_setup_and_simulation.ipynb) |
| `02_stereo_vision_depth_and_perception.ipynb` | StereoSGBM depth, Eq. (1) homography, Riddle Mode & MobileNetV3 T4 training | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/neo6463/scuttle-crab/blob/main/notebooks/02_stereo_vision_depth_and_perception.ipynb) |
| `03_mjx_gpu_parallel_locomotion_experiments.ipynb` | MuJoCo MJX + JAX `vmap` GPU-parallel gait sweeps & throughput benchmarks | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/neo6463/scuttle-crab/blob/main/notebooks/03_mjx_gpu_parallel_locomotion_experiments.ipynb) |

---

## Raspberry Pi 5 Hardware Integration

Consult [`docs/hardware_integration.md`](docs/hardware_integration.md), [`docs/BOM.md`](docs/BOM.md), and [`docs/versions/v3_spider.md`](docs/versions/v3_spider.md) for 3D printing plates (`hardware/models/v3/3mf/`), fastener assembly order, and wiring notes for the Raspberry Pi 5, dual Arducam OV9281 cameras, 3× VL53L1X ToF sensors, MPU-6050 IMU, 1.3" SH1106 OLED, and 12× TowerPro MG90S servos.

---

## Citation & Acknowledgements

If you reference SCUTTLE in academic work, please cite our midterm paper:

```bibtex
@unpublished{mirjalolov2026scuttle,
  title  = {SCUTTLE: A Low-Cost Hexapod Robot for Low-Viewpoint Object Riddling and Proactive Visual Terrain-Adaptive Locomotion},
  author = {Mirjalolov, Mirkomol and Kendjebekov, Maksat and Ismailov, Rustam},
  note   = {4th-Year Computer Vision Midterm Paper, Central Asian University, Tashkent, Uzbekistan},
  year   = {2026}
}
```

Third-party tools and datasets referenced in this project are credited in [`NOTICE`](NOTICE) and [`research/references/references.bib`](research/references/references.bib), including MuJoCo (Todorov et al., 2012), KingKongRobotics/jumper (Apache-2.0 terrain contact-priority modelling), Ultralytics YOLO11, MobileNetV3, RUGD, and MS COCO.
