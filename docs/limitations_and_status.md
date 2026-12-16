# Technical Limitations, Assumptions, and Project Status

In strict adherence to the SCUTTLE midterm paper (`research/paper/SCUTTLE_IEEE_Paper.pdf`, Section V-D), this document transparently separates **verified engineering/simulation results** from **pending physical-world benchmarks**, and records known technical assumptions.

## 1. Verified vs. Pending Status Matrix

| Objective / Milestone | Current Status | Verification Evidence |
|---|---|---|
| **SCUTTLE v3 Parametric CAD & B-rep Fit** | **Verified** | 0 static interferences across 633 close pairs; 0.000 mm³ sweep overlap; 20/20 watertight STLs; 15/15 valid STEP solids (`hardware/analysis/v3/checks_v3.json`) |
| **ToF Sensor Placement (Layout B)** | **Verified (Analytical)** | Ray-casting in `hardware/analysis/v1/tof_layout_comparison.json`: 32% coverage (75° lens), 0.35% leg occlusion, 3224 mm floor-strike distance |
| **Quasi-Static Gait Library (10 configs)** | **Verified (Kinematic)** | `hardware/analysis/v3/gait_results_v3.json`: 37.01 mm tripod, 34.19 mm tetrapod, 39.40 mm wave margins within ≤ 40% MG90S static stall |
| **MuJoCo Physics & Terrain Simulation** | **Verified (Simulation)** | `experiments/run_gait_validation.py` & `tests/test_mujoco_model.py`, `tests/test_gaits_and_terrains.py` |
| **OV9281 StereoSGBM & Eq. (1) Homography** | **Verified (Simulation)** | `experiments/run_stereo_depth_validation.py` & `tests/test_stereo_and_homography.py` |
| **Riddle Mode Lexical Safety & Tracker** | **Verified (Software)** | 12/12 COCO attribute cards pass zero-name-leakage check; 5-frame IoU tracker verified (`tests/test_riddle_and_terrain_cv.py`) |
| **Ground Sense HSV+LBP Baseline** | **Verified (Simulated Frames)** | Trained & evaluated on held-out MuJoCo terrain patches (`experiments/run_perception_pipeline.py`) |
| **RQa (See): Real Low-View YOLO11n INT8** | *Pending hardware build* | Protocol locked (1,500 frames, 10 scenes, CVAT, scene-level 60/20/20 split, Pi 5 NCNN INT8 latency benchmark) |
| **RQb (Describe): Blind Listener Study** | *Pending hardware build* | Protocol locked ($\ge 20$ participants, $\ge 70\%$ 2-clue solve rate, $\le 10\%$ wrong-object rate) |
| **RQc (Sense): Real Ground Dataset & Unseen Carpet** | *Pending capture* | Protocol locked (paving, tile, grass, gravel, sand + unseen carpet, MobileNetV3-Small vs HSV+LBP) |
| **RQd (Adapt): Physical 10×3 m Walking Trials** | *Pending hardware build* | Protocol locked (physical grass, sand, paving, tile walks with hardware e-stop) |

## 2. Simulation & Mechanical Assumptions

1. **Rigid vs. Deformable Ground (Sand/Grass):** MuJoCo terrain compliance (`solref`, `solimp` with `priority="2"` overriding foot `priority="1"`) plus velocity-proportional lateral foot drag (`granular_drag_k`) models elastic sinkage and resistive drag, **not** permanent plastic footprint ruts.
2. **Analytical Colliders vs. Visual CAD Meshes:** MuJoCo visual rendering uses the exact CAD meshes (`simulation/assets/meshes/*.stl`), whereas physics contacts use lightweight capsules/boxes and 5 mm TPU foot spheres (`contype="2" conaffinity="1"`).
3. **Simulation Object Detector:** Offline MuJoCo validation uses `ColorBlobDetector` on calibrated colored targets in `stereo_objects.xml` rather than downloading neural weights. Real-world deployment uses `YOLO11Detector` fine-tuned on SCUTTLE's 1,500-frame low-view dataset.
4. **2-DOF Leg Coupling & Corner-Leg Failure:** Each leg has 2 DOF (yaw + lift), coupling radial reach to foot height. Consequently, single corner-leg failure restricts operation to slow level-ground crawling (56–58% static torque in CAD quasi-static analysis).
5. **Unmodelled Body Electronics Mounts:** As noted in the paper and `docs/versions/v3_spider.md`, mounting brackets for the 12-channel servo controller and 5 V/5 A regulator inside the 14.5 mm upper-tray pocket remain to be finalized during physical assembly.
6. **MJX Local vs. Colab GPU Execution:** Standard MuJoCo + OpenCV runs locally on CPU/headless GL. GPU-accelerated JAX/MJX rollouts (`notebooks/03_mjx_gpu_parallel_locomotion_experiments.ipynb`) are structured and syntax-verified for Google Colab T4 GPU (`jax[cuda12]`).
