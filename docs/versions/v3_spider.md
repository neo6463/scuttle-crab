# SCUTTLE v3 — 6-Leg Spider Redesign

![hero](../renders/v3/hero.png)

**SCUTTLE v3** replaces the boxy v1/v2 crab legs with **six sleek, high-arched, 2-DOF spider legs** powered by **12 × TowerPro MG90S micro servos**, while keeping the v2 compact beetle upper body (`shell`, `face`, all red accents, ToF frames, Raspberry Pi 5 + Active Cooler, 18650 cell in holder, 1.3" OLED, 2 × OV9281 stereo cameras, and 3 × VL53L1X ToF sensors) intact. Only the grey lower `tray` floor is updated with new countersunk mounting holes and cable pass-through slots for the static spider hip mounts.

![showcase](../renders/v3/showcase_v3.png)

## Why Spider Legs (v2 Crab vs v3 Spider)

| Metric | v2 (Crab legs) | v3 (Spider legs) | Change |
|---|---|---|---|
| **Total mass (est.)** | 866.6 g | **832.2 g** | **−34.4 g** (−4.0 %) |
| **Pod mass (each / ×6)** | 95.5 g / 573.1 g | **89.8 g / 538.8 g** | **−5.7 g/leg** |
| **Belly ground clearance** | — | **45.4 mm** (lowest point `z = 45.4 mm`) | Clear of obstacles |
| **Max vertical foot lift** | 54.3 mm (`+70°`) | **62.0 mm** (`+68°`, **64.1 mm** theoretical step) | **+7.7 mm** (+14 %) |
| **50 mm stair step reach** | awkward inward fold | **49.9 mm** height at `+58°`, `x = 121.9 mm` | Clean step-up |
| **Standing footprint (LF radius)** | 98.7 mm | **114.4 mm** | Wider, more agile stance |
| **6-leg tripod stability margin** | 32.5 mm | **37.0 mm** | **+4.5 mm** (+14 %) |
| **6-leg wave stability margin** | 31.8 mm | **39.4 mm** | **+7.6 mm** (+24 %) |
| **6-leg wave peak static torque** | 45 % of stall † | **40 % of stall** | Strict ≤ 40 % pass |
| **4-leg crawl speed (middle lost)** | 13 mm/s | **16 mm/s** | **+23 % faster** |
| **Yaw servo cable flex** | Moves with coxa | **Static in `hip_mount`** | Zero yaw wire flex |

---

## Architecture & Connecting Points

Every leg pod is identical (6× rotated copies, no mirrored parts) and connects to the body through a precision-drilled interface on `tray` (`plate_F_tray_grey.3mf`):

1. **Body-to-Hip Connection (`tray` ↔ `hip_mount`):**
   - Each `hip_mount` bolts flush against the flat underside of `tray` (`z = 93.6 mm`) using **3 × M3 × 8 countersunk socket screws** (ISO 10642) driven downward from inside the tray into **3 × M3 × 4 short heat-set inserts** arranged in an anti-twist triangle (`(-26.0, ±6.0)` and `(-13.0, 0.0)` in pod frame `P`).
   - Screw heads sit `0.25 mm` flush below the tray floor (`z = 96.6 mm`), clearing the Raspberry Pi 5 (`5.5 mm` standoffs) and the 18650 holder sitting directly on the floor.
   - A dedicated `4 × 9 mm` cable slot just inboard of each `hip_mount` (`x_P = -34.5 mm`) aligns with the tall central window in `hip_mount` (`10.4 × 24.5 mm`) so both yaw and lift servo leads route straight up into the body with zero pinching or yaw flex.
2. **Yaw Joint (`hip_mount` ↔ `coxa_cap` + `coxa`, double-supported):**
   - The **Yaw MG90S** sits upright (spline `+Z`) inside `hip_mount`, secured by **2 × M2 × 8** screws. A `4.6 mm` vertical screwdriver access hole passes cleanly through the top flange of `hip_mount` right over the inboard servo tab screw.
   - `coxa_cap` clamps onto the **MG90S single-arm horn** (`+X`) with **2 × M2 × 6** counterbored screws (clear of the tray floor above by `0.8 mm` and servo cover below by `3.2 mm`), and bolts into `coxa`'s `-Y` top rail with **2 × M3 × 8 countersunk screws** into **2 × M3 × 4** inserts.
   - Underneath, `coxa`'s lower arm houses a **623ZZ** ball bearing (`3×10×4 mm`), `3×5×0.5 mm` shim, `3×5×1.5 mm` spacer, and an **M3 × 10 button-head screw** threading up into a coaxial **M3 × 4** insert in `hip_mount`. The servo spline never carries bending moments.
3. **Lift Joint (`coxa` ↔ `femur_horn` + `femur_pivot`, double-supported):**
   - The **Lift MG90S** mounts vertically inside `coxa` (shaft horizontal `+Y` at `c = 28.0 mm`, `z_L = 9.0 mm`, case extending upward so the cable exits at the top into a dedicated inboard channel) with **2 × M2 × 8** screws.
   - `femur_horn` traps the **MG90S single-arm horn** (`+X`, `2 × M2 × 8` screws), while `femur_pivot` holds a coaxial **623ZZ** bearing, `0.5 mm` shim, `1.5 mm` spacer, and **M3 × 10 button-head screw** into an **M3 × 4** insert in `coxa`'s back wall.
4. **Spider Limb (`femur_horn`/`femur_pivot` ↔ `spider_tibia` ↔ `foot_cap`):**
   - Two horizontal **M3 × 45 socket cap screws** pass through `2.5 mm` counterbores in `femur_horn`, clamp `spider_tibia` at `(31.5, ±4.8) mm`, and lock into **M3 nyloc hex pockets** (`2.5 mm` deep) in `femur_pivot`.
   - `spider_tibia` (`7.0 mm` thick) arches upward to a high knee crest (`K = (44, +24) mm` in lift frame, rising above the tray parting line at `z_B = 96 mm`) with truss lightening cutouts and dual-side **red `knee_accent`** chevron recesses (`0.8 mm` deep, `0.1 mm` glue gap).
   - A domed **TPU `foot_cap`** (`2.5 mm` sole, `2.4 mm` chamfered toe) slides onto the tapered ankle tenon (`F = (22.0, -66.5) mm`).

![leg detail](../renders/v3/leg_detail.png)

---

## Print Files & Plates (`stl_v3/`, `3mf_v3/`, `step_v3/`)

All v1 (`stl/`, `3mf/`, `step/`) and v2 (`stl_v2/`, `3mf_v2/`, `step_v2/`) files are untouched. If you already printed the v2 upper body (`shell`, `face`, `tof_frame_*`, `strip`, `rear_bar`, `vent_*`, `rvent_*`), you only need to reprint `plate_F_tray_grey.3mf`, add the 12 small `knee_accent` chevrons from `plate_I_accents_red.3mf`, and print plates **J–M** for the spider legs.

| Plate (`3mf_v3/`) | Parts | Material | Supports | Notes |
|---|---|---|---|---|
| `plate_E_shell_white.3mf` | `shell` (×1) | PETG white | tree, build plate only | Unchanged from v2; inner brim only (4 mm) |
| `plate_F_tray_grey.3mf` | `tray` (×1) | PETG light grey | **off** | Updated v3 floor with 18 × M3 CSK holes & 6 × cable slots |
| `plate_G_face_black.3mf` | `face` (×1), `tof_frame_B` (×1) | PETG black | build plate only | Unchanged from v2 |
| `plate_I_accents_red.3mf` | body accents (×8) + `knee_accent` (×12) | PETG red | build plate only (body vents) | `knee_accent` prints flat, zero supports |
| `plate_J_spider_hips_dark.3mf` | `hip_mount` (×6), `coxa` (×6), `coxa_cap` (×6) | PETG dark grey | **off** (optional under `hip_mount`) | `hip_mount` on `-Y` side (10–17 mm bridges); `coxa` upright; `coxa_cap` upside-down |
| `plate_K_spider_tibiae_dark.3mf` | `spider_tibia` (×6) | PETG dark grey | **off** | Prints flat on side face (`7.0 mm` tall) |
| `plate_L_spider_femurs_grey.3mf` | `femur_horn` (×6), `femur_pivot` (×6) | PETG light grey | **off** | Both print flat on outer face (`0.0` cheek overhang) |
| `plate_M_spider_feet_TPU.3mf` | `foot_cap` (×6) | TPU 95A black | **off** | Prints upright on flat sole (`0.0 mm²` overhang) |

### Print Settings (Snapmaker Orca, U1, 0.4 mm nozzle)
- **0.2 mm layers, 3 walls, 0.8 mm top/bottom skins, 30 % gyroid infill, PETG** (100 % walls/infill on `foot_cap` in TPU 95A).
- Every single part fits well inside the **270 × 270 mm** U1 bed and exports as a single-body watertight manifold (`0.015 mm` chord tolerance).

---

## Hardware & Fastener BOM

### Spider Leg Hardware (6 pods total)
| Qty | Part | Where used |
|---|---|---|
| **12** | **TowerPro MG90S** micro servo | 6 × yaw (static in `hip_mount`) + 6 × lift (in `coxa`) |
| **12** | MG90S **single-arm horn** (supplied with servo) | 6 × in `coxa_cap` + 6 × in `femur_horn` (+ 12 × centre spline screws) |
| **12** | **623ZZ** ball bearing (`3 × 10 × 4 mm`) | 6 × yaw lower pivot (`coxa`) + 6 × lift back pivot (`femur_pivot`) |
| **42** | M3 × 4 short heat-set insert (`OD 4.6 mm`, `4.0 mm` hole) | per pod: 3 × `hip_mount` top flange, 1 × `hip_mount` bottom, 2 × `coxa` top rail, 1 × `coxa` back wall |
| **30** | M3 × 8 countersunk socket screw (ISO 10642) | per pod: 3 × `tray` → `hip_mount`, 2 × `coxa_cap` → `coxa` |
| **12** | M3 × 10 button-head socket screw | per pod: 1 × yaw lower pivot, 1 × lift back pivot |
| **12** | M3 × 45 socket cap screw (ISO 4762) | per pod: 2 × clamping `femur_horn` → `spider_tibia` → `femur_pivot` |
| **12** | M3 nyloc nut | per pod: 2 × in `femur_pivot` hex pockets |
| **36** | M2 × 8 pan self-tapping screw | per pod: 2 × yaw servo tabs, 2 × lift servo tabs, 2 × lift horn → `femur_horn` |
| **12** | M2 × 6 pan self-tapping screw | per pod: 2 × `coxa_cap` → `yaw_horn` (counterbored `1.6 mm` to clear tray) |
| **12** | 3 × 5 × 0.5 mm washer/shim | per pod: 1 × yaw pivot, 1 × lift pivot (between screw head & bearing inner race) |
| **12** | 3 × 5 × 1.5 mm spacer | per pod: 1 × yaw pivot, 1 × lift pivot (between bearing inner race & fixed face) |

### Body Hardware (unchanged from v2)
- `4 × M2.5 × 8` self-tapping socket screw (Raspberry Pi 5 on tray standoffs)
- `8 × M2 × 5` self-tapping screw (2 × OV9281 camera boards on `face`)
- `1 × 18650` holder (Keystone 1042 class, `77 × 21 mm`) + VHB tape
- CA glue or 2-part epoxy for red dome accents, ToF frames, and the 12 × `knee_accent` chevrons
- Electronics still required as noted in `README_v2.md`: compact 12-channel servo controller (e.g. Pololu Mini Maestro 12-ch) + 5 V / 5 A+ power regulator.

---

## Assembly Order

1. **Heat-set inserts (7 per leg):** Melt 3 × `M3×4` inserts into the top flange of `hip_mount`, 1 × into the bottom pivot bore of `hip_mount`, 2 × into the `-Y` top rail of `coxa`, and 1 × into the lift pivot boss on the back wall of `coxa`.
2. **Yaw servo & `hip_mount`:** Drop the Yaw MG90S into `hip_mount` (cable exiting inboard through the web window) and fasten with 2 × `M2×8` screws (drop a thin screwdriver straight through the top flange access hole for the inboard screw). Power/center the servo to `0°`.
3. **Lower yaw bearing & `coxa`:** Press a `623ZZ` bearing into the bottom pocket of `coxa`. Stack `M3×10` button screw → `0.5 mm` shim → bearing → `1.5 mm` spacer → `hip_mount` bottom insert.
4. **Yaw horn & `coxa_cap`:** Seat a single-arm horn into `coxa_cap`'s underside recess and secure with 2 × `M2×6` screws from the top counterbores. Press `coxa_cap` onto the yaw spline pointing radially outward (`+X`), install the servo's centre spline screw through the `6 mm` access hole, and bolt `coxa_cap` down to `coxa` with 2 × `M3×8` CSK screws.
5. **Lift servo:** Slide the Lift MG90S into `coxa` (cable exiting at the top into the inboard channel, shaft pointing `+Y`), secure with 2 × `M2×8` screws, and center to `0°`. Route both servo leads cleanly through `hip_mount`'s web window.
6. **Spider limb & clevis:** Glue two red `knee_accent` chevrons into `spider_tibia` and push a TPU `foot_cap` onto the ankle. Clamp `spider_tibia` between `femur_horn` and `femur_pivot` with 2 × `M3×45` socket screws and `M3` nyloc nuts.
7. **Mount limb to `coxa`:** Fit the horn onto `femur_horn` (`2 × M2×8`), press the `623ZZ` bearing into `femur_pivot`, push the horn onto the horizontal lift spline (with `femur_horn`/`femur_pivot` horizontal at `0°`), install the lift centre spline screw, and fasten the rear bearing pivot stack (`M3×10` button → `0.5 mm` shim → bearing → `1.5 mm` spacer → `coxa` back insert).
8. **Attach pods to `tray`:** Bolt all 6 completed pods under `tray` with 3 × `M3×8` CSK screws per leg from inside the tray, pulling each leg's pair of servo cables up through its inboard floor slot. Finish body electronics & dome assembly per `README_v2.md`.

---

## Verification & Gait Results

`build_v3.py check` and `build_v3.py gait` (`analysis_v3/checks_v3.json`, `analysis_v3/gait_results_v3.json`):

| Check | Result |
|---|---|
| **Static interference** (standing pose, all parts, electronics & fasteners) | **0 interferences, 0 undesigned gaps < 1 mm** (633 close pairs checked) |
| **Full joint sweeps** (`yaw_range` × lift `−30°…+68°` vs body, other pods, own `hip_mount`, own `coxa`) | **0.000 mm³ overlap** across all 6 legs |
| **Collision-free yaw range** | `LF/RF/LR/RR`: full **±70°** at every lift; `LM/RM`: **±45°** at every lift (set **±45° software yaw limit** on `LM/RM`) |
| **Adjacent legs** | `LF–LM` & `LM–LR` free within **±20°** (`1.61 mm` gap at `±25°`, 52 % wider than v2); `LF–RF` & `LR–RR` free within **±45°** |
| **Printability & STEP re-import** | All **20 STL/3MF meshes** watertight & fit `270×270 mm` bed; all **15 STEP files** (`step_v3/`) re-import with `valid=True`, `0` open shells |

![climbing](../renders/v3/climbing.png)

### Quasi-static Gait Comparison (6 V MG90S `2.2 kgf·cm` stall)

| Configuration | v2 Margin | v3 Margin | v3 Speed | v3 Static Torque | v3 Leg Clearance |
|---|---|---|---|---|---|
| 6 legs – tripod | 32.5 mm | **37.0 mm** | 73 mm/s | **39 %** | ≥ 6.0 mm |
| 6 legs – tetrapod | 34.9 mm | **34.2 mm** | 40 mm/s | **39 %** | ≥ 6.0 mm |
| 6 legs – wave (5 in stance) | 31.8 mm | **39.4 mm** | 8 mm/s | **40 %** | ≥ 6.0 mm |
| 5 legs – LM lost | 8.9 mm | **8.6 mm** | 11 mm/s | **29 %** | ≥ 6.0 mm |
| 5 legs – RM lost | 20.1 mm | **6.9 mm** | 11 mm/s | **30 %** | ≥ 6.0 mm |
| 5 legs – LF lost | 13.5 mm | **8.9 mm** | 3 mm/s | 57 % † | ≥ 6.0 mm |
| 5 legs – RF lost | 14.6 mm | **9.0 mm** | 3 mm/s | 56 % † | ≥ 6.0 mm |
| 5 legs – LR lost | 9.5 mm | **4.8 mm** | 3 mm/s | 58 % † | ≥ 6.0 mm |
| 5 legs – RR lost | 11.0 mm | **5.0 mm** | 3 mm/s | 56 % † | ≥ 6.0 mm |
| 4 legs – crawl (middle pair lost) | 16.8 mm | **14.5 mm** | **16 mm/s** | **31 %** | ≥ 6.0 mm |

† Fault-tolerant 5-leg corner-lost fallback mode (dynamic torque 66–68 %, still below 70 % limit).

---

## Rebuild Commands

```sh
cd ~/output/scuttle-crab/cad
PY=~/venvs/scuttle-cad/bin/python
nice -n 14 $PY build_v3.py parts            # validate all v3 B-rep parts & watertight meshes
nice -n 14 $PY build_v3.py check            # static, sweeps, yaw limits, adjacent, stair, mass, printability
nice -n 14 $PY build_v3.py gait             # 10-configuration gait search -> analysis_v3/
nice -n 14 $PY build_v3.py export --no-shell-step  # export stl_v3/, 3mf_v3/ (plates E-M), step_v3/
nice -n 14 $PY build_v3.py render [view...] # Blender Cycles previews -> renders_v3/
nice -n 14 $PY build_v3.py showcase         # composite renders_v3/showcase_v3.png
```
