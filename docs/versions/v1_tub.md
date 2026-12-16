# SCUTTLE — six-legged crab robot, 2 DOF per leg, fault-tolerant

![top](../renders/v1/top.png)

A compact hexapod built around **12 × TowerPro MG90S**, a **Raspberry Pi 5**, **2 × OV9281** stereo cameras, **3 × VL53L1X** ToF sensors and a **1.3" SH1106 OLED** face. It prints on a **Snapmaker U1** in PETG (ABS works too), with TPU feet.

The main design goal is fault tolerance: the robot keeps walking with six legs, with any single leg disabled or removed, and with both middle legs removed. Each leg is a hot-swappable pod held on by four M3 bolts and a blind-mate connector.

| | |
|---|---|
| body | 150 × 125 mm octagonal tub, standing height 106 mm (lid top), 144 mm with the eye bar |
| stance | 295 × 322 mm overall at neutral; feet on a 236 × 284 mm ring |
| mass | ≈ 1.21 kg complete (estimate, `cad/massprops.py`) |
| centre of mass | 66 mm above the ground, within 2 mm of the body centre |
| legs | 6 identical pods (rotated copies, no mirrored parts), yaw ±70°, lift −25…+70° |

## Folder map

| path | contents |
|---|---|
| `cad/` | parametric source (CadQuery / Python). `params.py` holds every dimension, each tagged with its source (DOC / DOC2 / MEAS / EST) |
| `step/` | `scuttle_assembly.step` (6 legs, every part and fastener), `scuttle_assembly_4leg.step` (middle pods removed, socket covers fitted), `leg_module.step`, `parts/*.step` |
| `stl/` | one STL per printed part, already in print orientation, named `<part>_x<qty>.stl`; `stl_index.json` |
| `3mf/` | `plate_A_body`, `plate_B_deck_coxae`, `plate_C_legs` (PETG) and `plate_D_feet_TPU`, arranged for the 270 × 270 mm U1 bed; `plates_preview.png` |
| `renders/` | Cycles renders: hero, front, side, top, rear, walking, four_leg, four_leg_top, exploded, pod_module, face |
| `analysis/` | gait and stability results (`gait_summary.csv`, `gait_results.json`, plots), mechanical checks (`checks_*.csv`, `checks_summary.json`) and the ToF sensor layout comparison (`tof_layout_comparison.png/.csv/.json`) |
| `docs/` | `engineering_report.md`, `BOM.md`, `BOM.csv` |

## Rebuild

```bash
python3.12 -m venv ~/venvs/scuttle-cad
~/venvs/scuttle-cad/bin/pip install cadquery==2.8.* manifold3d trimesh shapely scipy matplotlib pyyaml networkx lxml
cd cad
~/venvs/scuttle-cad/bin/python build_all.py           # everything, including Blender renders (blender on PATH or $BLENDER)
~/venvs/scuttle-cad/bin/python build_all.py --fast    # STEP/STL/3MF + BOM only
```

To change a dimension, edit `cad/params_overrides.yaml` (it already lists the values most worth measuring), then rebuild. Every value marked **EST** in `params.py` is an engineering estimate. Measure your actual servos, horns, OLED and battery before printing the full set.

## Printing

Open the plates in Snapmaker Orca and choose *Snapmaker U1 (0.4 nozzle)*. Use PETG (or ABS, setting `mat` in the overrides) for plates A–C and TPU 95A for plate D. Recommended settings: 0.2 mm layers, 3 walls, 0.8 mm top/bottom skins, 30 % gyroid infill, **no supports**. The parts are oriented so that none are needed; see the report, §10.

Print **one leg pod first** (bracket, coxa, two femur plates, tibia, cap) and test-fit it with your real servos. Then print the rest.
