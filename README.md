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
- **Initial Project Proposal:** [`research/proposal/SCUTTLE_proposal.pdf`](research/proposal/SCUTTLE_proposal.pdf) (documents the evolution from the 2 Nov litter-pickup scope to the focused Category B Riddle Mode + Ground Sense system)
- **Presentation & Speaker Notes:** [`research/presentation/SCUTTLE_presentation.pdf`](research/presentation/SCUTTLE_presentation.pdf), [`SCUTTLE_speaker_notes.md`](research/presentation/SCUTTLE_speaker_notes.md), and simulation clips in [`research/presentation/clips/`](research/presentation/clips/)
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
├── research/                     # Midterm IEEE paper, proposal, slides, clips & 15 references
├── hardware/
│   ├── cad/                      # Parametric CadQuery B-rep scripts (v1, v2, v3)
│   ├── analysis/                 # Verified JSON/CSV/PNG checks & gait studies (v1, v2, v3)
│   └── models/                   # Watertight STL (v1-v3), Snapmaker U1 3MF (v3), STEP (v3)
├── simulation/
│   └── assets/                   # Self-contained SCUTTLE v3 MJCFs, STL meshes & 17 terrain scenes
├── src/scuttle/
│   ├── config.py                 # Single source of truth for v3 CAD dimensions, limits & sensors
│   ├── simulation/               # MuJoCo env, MJCF builder, terrain scenes, gaits & MJX GPU rollouts
│   ├── vision/                   # StereoSGBM, Eq.(1) homography, Ground Sense & Riddle Mode
│   └── hardware/                 # Hardware Protocols, MuJoCo sim adapters & Pi 5 driver layer
├── notebooks/                    # 3 reproducible Google Colab NVIDIA T4 GPU notebooks
├── experiments/                  # Reproducible validation scripts & verified JSON/PNG results
├── tests/                        # 15 pytest unit & integration tests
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

Measured over 4.0 s continuous walking trials (`dt = 0.002 s`) in MuJoCo:

| Terrain | Gait Preset | Speed (mm/s) | Mean Torso Z (mm) | Mean Stance Slip (mm/s) | Mean Torque (% Stall) |
|---|---|---:|---:|---:|---:|
| `paving` | `tripod` | 43.59 | 93.92 | 23.10 | 82.5% |
| `tile` | `tripod` | 46.18 | 94.00 | 26.16 | 37.8% |
| `tile` | `tripod_short` | 20.91 | 94.09 | **11.97** (−54%) | **35.1%** |
| `grass` | `tripod` | 31.71 | 90.46 | 55.15 | 45.7% |
| `grass` | `tripod_high` | 22.11 | 90.57 | **41.15** (−25%) | **36.9%** |
| `gravel` | `tripod` | 35.71 | 94.09 | 29.10 | 60.6% |
| `gravel` | `ripple` | 15.07 | 93.89 | **10.41** (−64%) | **41.2%** |
| `sand` | `tripod` | 16.06 | 88.50 | 79.26 | 43.2% |
| `sand` | `wave` | 4.39 | **89.29** | **30.85** (−61%) | 47.1% |
| `ice` | `tripod_short` | 20.41 | 94.08 | **13.25** (vs 30.17) | **29.0%** |
| `paving` | `crawl_4leg` | 7.98 | 93.48 | 13.75 | 45.6% |

On the 22.0 s `multi_terrain_course` (`paving → grass → sand → tile`), `oracle` adaptive switching executed 2 gait transitions (`tripod → tripod_high → wave`, `21.39 mm/s` mean speed, `0.44°` mean |roll|) compared to `fixed_tripod` (`37.60 mm/s`, 0 switches).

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

---

## Verification Matrix: Verified vs. Pending

| Subsystem / Research Objective | Status | Notes |
|---|---|---|
| SCUTTLE v3 CAD, B-rep checks, STLs/3MFs/STEPs | **Verified** | Ready for Snapmaker U1 printing (`hardware/models/v3/`) |
| MuJoCo physics, terrain scenes & stereo/ToF/IMU | **Verified (Sim)** | 15/15 `pytest` tests + 3 reproducible experiment scripts pass |
| Google Colab T4 GPU notebooks (MuJoCo, CV, MJX) | **Ready / Syntax-Validated** | Designed for Colab T4 GPU (`requirements-colab.txt`) with Drive persistence |
| Raspberry Pi 5 HAL & safety layer | **Unit-Tested (Mock/Dry-Run)** | Live CSI/I2C/UART bring-up awaits physical hardware assembly |
| **RQa (See):** Low-view YOLO11n INT8 on Pi 5 | *Pending hardware & capture* | Protocol locked (1,500 frames, scene-level 60/20/20 split) |
| **RQb (Describe):** Blind listener study ($\ge 20$ users) | *Pending hardware & capture* | Protocol locked ($\ge 70\%$ solve rate target, 0% name leakage) |
| **RQc (Sense):** Real 5-surface + unseen carpet trial | *Pending capture* | Protocol locked (`MobileNetV3-Small` vs `HSV+LBP`) |
| **RQd (Adapt):** Physical $10\times 3\text{ m}$ walking trials | *Pending hardware build* | Protocol locked (hardware e-stop + 500 ms watchdog) |

See [`docs/limitations_and_status.md`](docs/limitations_and_status.md) for all modelling assumptions and open mechanical items.

---

## Local Installation & Quickstart

### Prerequisites
- Python 3.10–3.12 (`uv` or `venv`)
- For headless MuJoCo rendering on Linux: EGL-capable GPU/Mesa driver (`MUJOCO_GL=egl`, automatically defaulted in `scuttle.__init__`).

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
# 1. Regenerate MJCF robot models & all 17 MuJoCo terrain/perception scenes
python -m scuttle.simulation.build_model
python -m scuttle.simulation.scenes

# 2. Run the full test suite (15 tests)
pytest -v

# 3. Reproduce all validation experiments (outputs saved to experiments/results/)
python experiments/run_gait_validation.py
python experiments/run_stereo_depth_validation.py
python experiments/run_perception_pipeline.py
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
