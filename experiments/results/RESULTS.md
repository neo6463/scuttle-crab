# Workstation results (simulation + GPU-workstation benchmarks)

> Everything on this page comes from MuJoCo / MJX / MuJoCo Warp **simulation** or from benchmarks on one GPU workstation (Windows 11, RTX 4050 Laptop 6 GB). None of it was measured on the physical robot, on a Raspberry Pi 5, or with human listeners. Regenerate with `python experiments/summarize_results.py`.

## Physics throughput (`paving_mjx`, NVIDIA GeForce RTX 4050 Laptop GPU, 12 logical CPUs)

| Engine | Batch | Threads | Env-steps/s | vs 1-thread `mj_step` |
|---|---|---|---|---|
| `cpu_mj_step_loop` | 1 | 1 | 43,058 | 1.00× |
| `cpu_env_step_python` | 1 | 1 | 12,446 | 0.29× |
| `cpu_rollout_threads` | 64 | 12 | 319,554 | 7.42× |
| `mjx_cpu` | 1 | — | 1,344 | 0.03× |
| `mjx_cpu` | 16 | — | 2,960 | 0.07× |
| `mjx_cpu` | 64 | — | 3,328 | 0.08× |
| `warp_cuda` | 1 | — | 2,100 | 0.05× |
| `warp_cuda` | 64 | — | 105,044 | 2.44× |
| `warp_cuda` | 256 | — | 331,467 | 7.70× |
| `warp_cuda` | 1024 | — | 759,447 | 17.64× |
| `warp_cuda` | 4096 | — | 999,316 | 23.21× |

Source: `throughput/sim_throughput.json` (`experiments/benchmark_sim_throughput.py`). `mjx_cpu` is JAX on CPU: jaxlib has no CUDA build for native Windows, so MJX could not use the GPU here.

## GPU gait sweep (MuJoCo Warp, Sobol design, 4 s per config)

| Terrain | Configs | Env-steps/s | Feasible | Strict | Pareto | Preset at sweep time (C MuJoCo, full scene) | Best GPU candidate re-validated on C MuJoCo |
|---|---|---|---|---|---|---|---|
| paving | 1024 | 546,629 | 120 | 14 | 21 | `tripod` 43.6 mm/s, p95 100.0 % (violates) | cfg 735 ripple: 20.1 mm/s, worst servo 37.7 %, p95 64.8 % |
| tile | 1024 | 343,637 | 579 | 528 | 114 | `tripod_short` 20.9 mm/s, p95 42.4 % (ok) | cfg 94 tripod: 76.0 mm/s, worst servo 26.0 %, p95 51.0 % |
| grass | 1024 | 627,624 | 90 | 88 | 38 | `tripod_high` 22.1 mm/s, p95 90.4 % (violates) | cfg 443 tripod: 28.8 mm/s, worst servo 28.0 %, p95 69.9 % |
| gravel | 1024 | 566,816 | 252 | 194 | 73 | `ripple` 15.1 mm/s, p95 73.3 % (violates) | cfg 39 ripple: 25.8 mm/s, worst servo 28.4 %, p95 69.0 % |
| sand | 1024 | 603,491 | 40 | 40 | 25 | `wave` 4.4 mm/s, p95 97.6 % (violates) | cfg 111 tripod: 18.3 mm/s, worst servo 26.3 %, p95 68.1 % |
| ice | 1024 | 249,589 | 611 | 583 | 174 | `tripod_short` 20.4 mm/s, p95 32.2 % (ok) | cfg 22 tripod: 64.5 mm/s, worst servo 33.2 %, p95 64.5 % |

Feasible = worst-servo time-mean |τ| ≤ 40 % and p95 of per-step max |τ| < 70 % of MG90S stall (0.2157 N·m), min torso z ≥ 70 mm, mean |roll|, |pitch| ≤ 5°, lateral drift ≤ max(30 mm, 25 % of forward), no NaN. Source: `gpu_gait_sweep/gait_sweep_warp_summary.json` + `gait_sweep_warp_all.csv`.

### GPU (Warp) vs CPU (C MuJoCo) on the same `_mjx` scene

Presets as defined when the sweep ran (before the GAIT_PRESETS update below). Warp is within ~3 % on paving, grass and sand but optimistic on low-friction tile/ice (≈10–18 %) and for tripod on capsule gravel, which is why every adopted preset was re-validated on C MuJoCo full scenes.

| Terrain | Preset | Warp mm/s | CPU mm/s | Warp worst servo % | CPU worst servo % |
|---|---|---|---|---|---|
| paving | tripod | 44.93 | 43.59 | 45.61 | 47.6 |
| paving | tripod_short | 17.13 | 16.8 | 38.88 | 38.0 |
| paving | tripod_high | 28.89 | 28.33 | 46.28 | 47.4 |
| paving | ripple | 15.29 | 15.13 | 44.3 | 42.7 |
| paving | wave | 8.57 | 8.49 | 32.52 | 32.7 |
| tile | tripod | 51.26 | 46.18 | 26.14 | 26.7 |
| tile | tripod_short | 23.22 | 20.91 | 22.51 | 23.8 |
| tile | tripod_high | 33.82 | 30.44 | 27.27 | 28.2 |
| tile | ripple | 15.51 | 14.44 | 23.08 | 23.0 |
| tile | wave | 9.65 | 8.86 | 17.72 | 17.1 |
| grass | tripod | 31.02 | 31.71 | 31.37 | 31.8 |
| grass | tripod_short | 14.05 | 14.23 | 24.75 | 25.0 |
| grass | tripod_high | 21.63 | 22.11 | 27.82 | 28.1 |
| grass | ripple | 13.29 | 13.44 | 22.8 | 23.2 |
| grass | wave | 7.69 | 7.79 | 21.04 | 21.0 |
| gravel | tripod | 32.72 | 25.26 | 33.66 | 42.4 |
| gravel | tripod_short | 16.53 | 16.57 | 29.11 | 29.1 |
| gravel | tripod_high | 21.45 | 22.09 | 35.3 | 34.3 |
| gravel | ripple | 15.01 | 15.07 | 30.46 | 30.3 |
| gravel | wave | 8.49 | 8.57 | 25.97 | 26.1 |
| sand | tripod | 15.97 | 16.06 | 26.1 | 26.3 |
| sand | tripod_short | 6.76 | 6.75 | 22.21 | 22.3 |
| sand | tripod_high | 11.94 | 12.05 | 24.85 | 24.9 |
| sand | ripple | 6.9 | 7.03 | 20.15 | 20.3 |
| sand | wave | 4.25 | 4.39 | 18.52 | 18.5 |
| ice | tripod | 48.14 | 40.84 | 22.98 | 22.9 |
| ice | tripod_short | 23.66 | 20.41 | 20.61 | 20.5 |
| ice | tripod_high | 32.9 | 28.05 | 25.15 | 25.0 |
| ice | ripple | 15.06 | 13.78 | 19.76 | 19.7 |
| ice | wave | 9.98 | 9.32 | 19.34 | 19.3 |

## GAIT_PRESETS changes (C MuJoCo, full scenes, 4 s)

| Preset | Terrain | Before | After | Speed mm/s | Worst servo % | p95 % | Stance slip mm/s |
|---|---|---|---|---|---|---|---|
| `tripod` | paving | 1.40 Hz, yaw 11.0°, lift 24.0°, stance -2.0°, duty 0.52 | unchanged | 43.6 → 43.6 | 47.6 → 47.6 | 100.0 → 100.0 | 23.1 → 23.1 |
| `tripod_short` | tile | 1.15 Hz, yaw 6.5°, lift 18.0°, stance -2.0°, duty 0.55 | 1.85 Hz, yaw 9.8°, lift 19.6°, stance -0.7°, duty 0.54 | 20.9 → 52.7 | 23.8 → 28.3 | 42.4 → 50.5 | 12.0 → 29.3 |
| `tripod_short` | ice | 1.15 Hz, yaw 6.5°, lift 18.0°, stance -2.0°, duty 0.55 | 1.85 Hz, yaw 9.8°, lift 19.6°, stance -0.7°, duty 0.54 | 20.4 → 46.2 | 20.5 → 24.8 | 32.2 → 37.8 | 13.2 → 34.4 |
| `tripod_high` | grass | 1.00 Hz, yaw 10.5°, lift 42.0°, stance -3.0°, duty 0.54 | 0.72 Hz, yaw 14.9°, lift 31.9°, stance -1.5°, duty 0.57 | 22.1 → 21.9 | 28.1 → 24.5 | 90.4 → 59.7 | 41.1 → 31.5 |
| `ripple` | gravel | 0.80 Hz, yaw 9.5°, lift 36.0°, stance -2.5°, duty 0.67 | 0.78 Hz, yaw 13.1°, lift 19.4°, stance -3.4°, duty 0.68 | 15.1 → 19.1 | 30.3 → 25.7 | 73.3 → 53.1 | 10.4 → 12.1 |
| `wave` | sand | 0.65 Hz, yaw 9.0°, lift 38.0°, stance -3.0°, duty 0.83 | unchanged | 4.4 → 4.4 | 18.5 → 18.5 | 97.6 → 97.6 | 30.9 → 30.9 |

Stage 1 (`select_gait_presets.py`): GPU candidates with margin (p95 ≤ 65 %, worst servo ≤ 36 %) re-run on C MuJoCo. Stage 2 for `tripod_short` (`course_check_presets.py`): oracle run over `multi_terrain_course` plus 30 s heading drift, because the first stage-1 pick yawed off the course at the sand → tile boundary.

### `tripod_short` course check (oracle controller)

| Candidate | Parameters | Course | Max \|yaw\| ° | Max \|y\| mm | Tile / ice mm/s | Tile / ice p95 % | 30 s drift tile / ice ° | Passes |
|---|---|---|---|---|---|---|---|---|
| previous preset | 1.15 Hz, yaw 6.5°, lift 18.0°, stance -2.0°, duty 0.55 | goal 113.5 s | 6.1 | 42.7 | 20.9 / 20.4 | 42.4 / 32.2 | 0.8 / 2.4 | yes |
| sweep cfg 94 (first GPU pick) | 1.91 Hz, yaw 14.1°, lift 18.2°, stance -3.8°, duty 0.50 | fell 97.2 s | 79.2 | 835.8 | 76.4 / 65.0 | 51.0 / 32.0 | 3.9 / 29.9 | no |
| sweep cfg 358 (yaw <= 10 deg) **(chosen)** | 1.85 Hz, yaw 9.8°, lift 19.6°, stance -0.7°, duty 0.54 | goal 92.4 s | 12.9 | 74.3 | 52.7 / 46.2 | 50.5 / 37.8 | 1.5 / 7.5 | yes |
| sweep cfg 446 (yaw <= 10 deg) | 1.99 Hz, yaw 9.0°, lift 12.8°, stance -2.2°, duty 0.59 | goal 100.6 s | 38.0 | 274.3 | 45.1 / 40.0 | 45.9 / 33.2 | 1.3 / 5.9 | no |
| sweep cfg 330 (yaw <= 10 deg) | 1.79 Hz, yaw 9.1°, lift 28.9°, stance -5.5°, duty 0.56 | goal 95.0 s | 6.4 | 38.4 | 42.0 / 36.2 | 68.8 / 54.9 | 1.4 / 9.7 | no |
| sweep cfg 590 (yaw <= 10 deg) | 1.73 Hz, yaw 8.6°, lift 22.9°, stance -1.8°, duty 0.54 | goal 95.0 s | 10.6 | 65.8 | 42.7 / 37.6 | 53.1 / 38.0 | 1.2 / 8.7 | yes |

Rule: the fastest candidate (worst of tile/ice speed) that reaches the goal with
max |yaw| <= 15 deg and max |y| <= 100 mm, drifts <= 15 deg in 30 s, and keeps p95 <= 65 %
and worst-servo mean <= 36 % of MG90S stall on both terrains.

## Single-terrain gait validation (C MuJoCo, 4 s, `run_gait_validation.py`)

| Terrain | Gait | Speed mm/s | Mean z mm | Stance slip mm/s | Sinkage mm | Worst servo % stall | p95 % stall |
|---|---|---|---|---|---|---|---|
| paving | `tripod` | 43.59 | 93.92 | 23.1 | 0.084 | 47.6 | 100.0 |
| tile | `tripod` | 46.18 | 94.0 | 26.16 | 0.031 | 26.7 | 50.1 |
| tile | `tripod_short` | 52.7 | 93.49 | 29.29 | 0.035 | 28.3 | 50.5 |
| grass | `tripod` | 31.71 | 90.46 | 55.15 | 3.083 | 31.8 | 76.9 |
| grass | `tripod_high` | 21.9 | 90.21 | 31.46 | 3.355 | 24.5 | 59.7 |
| gravel | `tripod` | 35.71 | 94.09 | 29.1 | 0.353 | 35.3 | 97.9 |
| gravel | `ripple` | 19.13 | 94.29 | 12.11 | 0.316 | 25.7 | 53.1 |
| sand | `tripod` | 16.06 | 88.5 | 79.26 | 4.464 | 26.3 | 100.0 |
| sand | `wave` | 4.39 | 89.29 | 30.85 | 4.98 | 18.5 | 97.6 |
| ice | `tripod` | 40.83 | 93.99 | 30.17 | 0.038 | 22.9 | 34.3 |
| ice | `tripod_short` | 46.2 | 93.48 | 34.4 | 0.041 | 24.8 | 37.8 |
| paving | `crawl_4leg` | 7.98 | 93.48 | 13.75 | 0.149 | 27.3 | 91.6 |

| 22 s course run | Speed mm/s | Gait switches | Gaits | Mean \|roll\| ° |
|---|---|---|---|---|
| fixed_tripod | 30.81 | 0 | tripod | 0.4 |
| oracle | 20.82 | 2 | tripod → tripod_high → wave | 0.39 |

## Ground Sense (RQc) — MuJoCo domain-randomised frames

4400 frames (paving, tile, grass, gravel, sand; unseen: rubber, carpet), episode-level 60/20/20 split {'train': 2400, 'val': 800, 'test': 800, 'unseen': 400}. MobileNetV3-Small from ImageNet weights, best epoch 5 (val macro-F1 0.981).

| Model | Test acc | Test macro-F1 | Unseen AUROC (entropy) | Unseen rejected | Seen rejected | Open-set macro-F1 | Unseen drop |
|---|---|---|---|---|---|---|---|
| HSV+LBP ridge | 0.895 | 0.893 | 0.317 | 0.2 % | 6.4 % | 0.615 | 0.279 |
| MobileNetV3-Small | 0.991 | 0.991 | 0.732 | 14.2 % | 4.1 % | 0.732 | 0.259 |

| Latency on this workstation | Median ms |
|---|---|
| HSV+LBP features + ridge (CPU) | 0.567 |
| MobileNetV3-Small GPU fp32, batch 1 | 6.82 |
| MobileNetV3-Small GPU fp16, batch 1 | 8.051 |
| MobileNetV3-Small GPU fp32, batch 32 (per image) | 1.013 |
| MobileNetV3-Small CPU fp32, batch 1 | 8.313 |

Rejection uses a normalised-entropy threshold at the 95th percentile of the validation set. Unseen drop = closed-set test macro-F1 minus open-set macro-F1. Source: `ground_sense/ground_sense_benchmark.json`.

## Closed loop on `multi_terrain_course` (RQd, simulation)

| Controller | Result | Time to x = 1.30 m (s) | Mean speed mm/s | Worst servo % | Gait changes | Switch latency s (paving→grass / grass→sand / sand→tile) | Ground Sense frame acc. |
|---|---|---|---|---|---|---|---|
| `fixed_tripod` | goal | 44.208 | 29.41 | 30.5 | 0 | — / — / — | — |
| `vision_imu` | goal | 98.128 | 13.25 | 24.9 | 11 | — / -53.2 / -14.5 | 0.818 |
| `oracle` | goal | 92.364 | 14.08 | 22.7 | 5 | -4.6 / -19.0 / -7.9 | — |
| `vision_imu_delayed` | goal | 113.574 | 11.45 | 20.7 | 13 | +3.0 / -15.4 / +1.9 | 0.880 |
| `vision_imu_hsv` | goal | 106.26 | 12.23 | 25.2 | 2 | — / -70.0 / -14.8 | 0.236 |

| Controller | Strip | Speed mm/s | Stance slip mm/s | Sinkage mm | \|roll\| ° | \|pitch\| ° | Time in terrain gait |
|---|---|---|---|---|---|---|---|
| `fixed_tripod` | paving | 45.26 | 28.89 | 0.542 | 0.21 | 0.44 | 1.0 |
| `fixed_tripod` | grass | 30.71 | 54.33 | 2.927 | 0.38 | 0.4 | 0.0 |
| `fixed_tripod` | sand | 18.19 | 72.31 | 3.974 | 0.6 | 0.74 | 0.0 |
| `fixed_tripod` | tile | 43.7 | 32.15 | 0.618 | 0.27 | 0.53 | 0.0 |
| `vision_imu` | paving | 17.06 | 12.25 | 0.497 | 0.19 | 0.4 | 0.0 |
| `vision_imu` | grass | 7.44 | 19.85 | 2.631 | 0.37 | 0.62 | 0.0 |
| `vision_imu` | sand | 11.68 | 51.91 | 3.87 | 0.49 | 0.74 | 0.515 |
| `vision_imu` | tile | 42.51 | 28.33 | 0.283 | 0.19 | 0.34 | 0.712 |
| `oracle` | paving | 33.14 | 19.43 | 0.555 | 0.21 | 0.5 | 0.24 |
| `oracle` | grass | 12.01 | 25.0 | 3.046 | 0.44 | 0.55 | 0.347 |
| `oracle` | sand | 7.05 | 36.12 | 4.488 | 0.51 | 0.67 | 0.839 |
| `oracle` | tile | 52.83 | 35.32 | 0.428 | 0.22 | 0.46 | 1.0 |
| `vision_imu_delayed` | paving | 45.26 | 28.89 | 0.542 | 0.21 | 0.44 | 1.0 |
| `vision_imu_delayed` | grass | 13.29 | 27.32 | 3.113 | 0.44 | 0.52 | 0.241 |
| `vision_imu_delayed` | sand | 4.92 | 28.47 | 4.418 | 0.51 | 0.92 | 1.0 |
| `vision_imu_delayed` | tile | 34.27 | 28.05 | 0.699 | 0.27 | 0.5 | 0.66 |
| `vision_imu_hsv` | paving | 9.13 | 6.69 | 0.279 | 0.16 | 0.25 | 0.0 |
| `vision_imu_hsv` | grass | 7.28 | 19.93 | 2.64 | 0.37 | 0.63 | 0.0 |
| `vision_imu_hsv` | sand | 12.1 | 53.22 | 3.849 | 0.48 | 0.73 | 0.49 |
| `vision_imu_hsv` | tile | 54.42 | 35.42 | 0.415 | 0.21 | 0.45 | 1.0 |

Switch latency = start of the first terrain-appropriate gait interval (held ≥ 0.5 s) minus the time the torso crossed the boundary; negative = switched early. Source: `closed_loop/closed_loop_course.json`, video `closed_loop/closed_loop_course.mp4`.

## Riddle Mode detector (RQa) — workstation only

Pipeline check on COCO128 (12 Riddle classes, 85 images, scene-level 60/20/20): 30 epochs fine-tune, val mAP50 0.5495, test mAP50 0.2636 (demo data only — not a low-viewpoint result).

| Pretrained YOLO11n, imgsz 320, bus.jpg | End-to-end median ms | Inference median ms | Detections |
|---|---|---|---|
| torch_cuda_fp32 | 12.92 | 10.22 | 5 |
| torch_cuda_fp16 | 13.42 | 10.6 | 5 |
| torch_cpu_fp32 | 17.7 | 15.78 | 5 |
| onnx_fp32_cpu | 11.02 | 9.1 | 5 |
| onnx_int8_cpu | 9.14 | 7.28 | 5 |
| ncnn_cpu | 16.71 | 13.97 | 5 |

ONNX fp32 10.62 MB, INT8 3.16 MB (onnxruntime quantize_static QDQ, per-channel QInt8 weights / QUInt8 activations, MinMax; Detect-head decode tail (DFL/box maths/concat/sigmoid) kept in float), NCNN export: ok. Source: `riddle_yolo11n/riddle_yolo11n_report.json`. Workstation benchmark (CUDA GPU / x86 CPU), not Raspberry Pi 5. Training/eval on the COCO128-derived demo split only validates the pipeline; it is not a Riddle Mode accuracy result.

## Notebook 03 executed locally (MJX on JAX-CPU)

| Batch | Steps | JIT compile s | Run s | Env-steps/s | JAX devices |
|---|---|---|---|---|---|
| 1 | 200 | 10.687 | 0.139 | 1,439 | TFRT_CPU_0 |
| 8 | 200 | 11.044 | 0.5334 | 2,999 | TFRT_CPU_0 |
| 32 | 200 | 10.912 | 2.2394 | 2,858 | TFRT_CPU_0 |

The notebook's MJX sweep wrote 160 rows (paving_mjx + sand_mjx) to `nb03_mjx_local/mjx_gait_sweep.csv`; executed copy: `nb03_mjx_local/03_mjx_executed_local.ipynb`. GPU MJX numbers still need Linux/Colab (`jax[cuda12]`).

