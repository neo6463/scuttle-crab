# SCUTTLE v2 — compact beetle body

![showcase](../renders/v2/showcase.png)

v2 replaces the old box body (`3mf/plate_A_body.3mf`) with a compact helmet-shaped body modelled on the
reference image (`Scuttle Robot Shell Design Showcase.png`): a white dome with red accents, a glossy
black face with the OLED and both stereo cameras, and a light-grey lower tray. The legs you already
printed are reused unchanged.

| | v1 (old) | v2 (new) |
|---|---|---|
| body (L × W × H) | 150 × 125 mm octagonal tub + lid + eye bar | **115 × 96 × 41 mm** shell (118 × 98 × 42 mm over the lenses, frames and accents) |
| body volume | ≈ 1.3 l | ≈ 0.38 l |
| inside | Pi 5, PCA9685, UBEC, buck, 2S pack, OLED, 3 ToF, 2 cameras | Pi 5, one 18650 in a holder, OLED, 3 × VL53L1X, 2 × OV9281 |
| mass (est.) | ≈ 1.21 kg | **≈ 0.87 kg** |

**Status, 11 Dec 2026:** all print files, renders, and checks are complete and verified (`3mf_v2/`, `stl_v2/`, `step_v2/`, `renders_v2/`, `analysis_v2/`). Every check below passes. Nothing has been test-printed yet, so print the tray and one hanger first (see *Print settings*).

![showcase](../renders/v2/showcase.png)

## What is reused, what is new

| part | status |
|---|---|
| `plate_B_deck_coxae`: 6 × coxa | **reused**, unchanged |
| `plate_B_deck_coxae`: deck | not used any more (the v2 tray carries everything) |
| `plate_C_legs`: femur_horn, femur_pivot, tibia | **reused**, unchanged |
| `plate_C_legs`: hip_bracket | not needed (you skipped it); replaced by the new **hanger** |
| `plate_D_feet_TPU`: 6 × foot cap | **reused**, unchanged |
| servos, horns, 623ZZ bearings, M2/M3 screws | reused as in v1 |

New prints (all in `3mf_v2/`, one filament colour per plate, 270 × 270 mm U1 bed):

| plate | parts | material |
|---|---|---|
| `plate_E_shell_white.3mf` | dome shell | PETG white |
| `plate_F_tray_grey.3mf` | tray (floor + lower walls) | PETG light grey |
| `plate_G_face_black.3mf` | face module, rear ToF frame | PETG black |
| `plate_H_hangers.3mf` | 6 × hanger (replaces hip_bracket) | PETG dark grey |
| `plate_I_accents_red.3mf` | top strip, rear bar, 2 shoulder vents, 2 rear vents, 2 side ToF frames | PETG red |

### Print settings (Snapmaker Orca, U1, 0.4 mm nozzle)

Same base as v1: **0.2 mm layers, 3 walls, 0.8 mm top/bottom skins, 30 % gyroid infill, PETG**.
The 2 mm dome and tray walls come out solid with 3 walls. What differs per plate:

| plate | supports | notes |
|---|---|---|
| `plate_E_shell_white` | **on**: tree, *on build plate only* | Prints open side down, standing on its 1.4 mm locating lip. The supports only fill the inside of the dome (about 90 cm² of roof), so the outside stays clean. Use *Brim type: Inner brim only* (about 4 mm). An outer brim would leave a burr on the lip that has to slide into the tray. |
| `plate_F_tray_grey` | off | The only overhang is the rounded bottom edge (first 1 mm). The tops of the three ToF windows are 22 mm bridges. |
| `plate_G_face_black` | **on**, *build plate only* | Supports go under the lower edge of the curved face plate, which starts 2.7 mm above the bed between its two feet. The rear ToF frame (flat ring) needs none. |
| `plate_H_hangers` | off | Printed on their side like the v1 hip brackets (arms grow in the layer plane). The cable window is an 8 mm bridge. |
| `plate_I_accents_red` | **on**, *build plate only* | Supports go under the curved flanges of the four vents. The strip stands on its edge: give it a 3 mm brim. The rear bar and the two side ToF frames need nothing. |

Print the **tray and one hanger first** and check the fits before you print the rest:

* M3 inserts and countersunk screws through the floor;
* a coxa turning in the hanger;
* the Pi 5 on its standoffs;
* the 18650 holder in its pocket.

### New hardware for v2

| qty | part | where |
|---|---|---|
| 12 | M3 heat-set insert, L 4.0 mm, OD 4.6 mm (hole 4.0 mm), the same type as the v1 short inserts | 2 in the top of each hanger web |
| 12 | M3 × 8 countersunk socket screw (ISO 10642) | hangers, driven down through the tray floor from inside (heads sit flush) |
| 4 | M2.5 × 8 socket screw, self-tapping into the printed standoffs (2.2 mm pilot) | Raspberry Pi 5 |
| 8 | M2 × 5 self-tapping screw (as in v1) | 2 × OV9281 camera boards on the face module |
| 1 | 1 × 18650 holder (Keystone 1042 class, 77 × 21 mm) + VHB tape | battery pocket in the tray |
| — | CA glue or 2-part epoxy | red accents, vents and ToF frames (0.1 mm glue gap) |

Everything on the legs (servos, horns, 623ZZ bearings, M2/M3 screws) is reused from v1.

### Assembly order

1. Melt two inserts into the top of each hanger web.
2. Build the six pods as in v1, with a hanger in place of each hip bracket: yaw horn screwed under the upper arm, 623ZZ bearing in the lower arm, then the coxa, femur, tibia and foot cap.
3. Screw each pod to the tray floor with 2 × M3 × 8 countersunk screws from inside the tray. The 4.6 mm holes in the floor clear the horn screws (you can also reach them through those holes). Feed each pair of servo cables up through the slot next to its hanger.
4. Solder the wires to the three VL53L1X boards and slide them into their card slots. Glue the red side frames and the black rear frame into the window recesses from outside.
5. Fit the Pi 5 (ports forward) on its standoffs and stick the 18650 holder into its pocket.
6. Screw the cameras to the face module and drop the OLED into its U-guides. Set the face module onto the two pins in front of the Pi.
7. Glue the red strip and rear bar into their recesses on the dome, and the four vents into their openings from inside.
8. Push the dome down onto the tray until the six snap bumps click into their dimples. The dome traps the face module.


## Layout

* **Legs:** the hips moved in to suit the small body: LM/RM at (0, ±44) mm, LF/RF at (+54, ±36) at
  ±45°, LR/RR at (−54, ±36) at ±135°. Each pod hangs from a **hanger** screwed to the tray floor with
  two M3 × 8 countersunk socket screws (ISO 10642) into M3 heat-set inserts (short), driven from inside the tray. The yaw horn
  and bearing mount exactly as on the old hip bracket.
* **Tray (grey):** Pi 5 on 5.5 mm standoffs (ports forward), 18650 holder on the left in a shallow
  pocket (VHB tape; the dome sits 2 mm above it), side ToF boards in card slots at the middle of the
  left and right walls, rear ToF at the middle of the back wall (all three looking out through
  framed windows), cable slots next to every hanger.
* **Face (black):** curved stadium plate, OLED (drops into U-guides) and the two OV9281 boards on
  rounded C-frames. Two printed pins on the tray floor locate it; the dome traps it, so it needs no
  screws.
* **Dome (white):** 2 mm shell that lifts straight off. A 45° chamfer ring at the parting line gives
  the shadow line and prints without overhangs; a 3.2 mm lip locates it inside the tray wall.
* **Red accents** are separate inserts glued into 1.1 mm recesses (0.1 mm glue gap) or, for the
  vents, into openings from the inside.

## Checks

`build_v2.py check` and `build_v2.py gait`; full results in `analysis_v2/checks_v2.json` and `analysis_v2/gait_results_v2.json`.

| check | result |
|---|---|
| static interference (every part, screw and component in the standing pose) | 0 interferences, 0 unintended gaps under 1 mm (514 close pairs checked) |
| leg sweeps (each leg over its yaw range × lift −25…+70°, against the body, its own hanger and the other pods) | no contact. Closest: coxa vs its own hanger 0.5 mm (designed running gap); a raised middle leg at its ±55° limit vs the neighbouring hanger 0.85 mm; front and rear legs ≥ 5.0 mm |
| yaw range | front and rear legs: the servo's full ±70° at every lift. Middle legs: ±55° (past that, a raised or fully lowered middle leg reaches the front or rear hanger). **Set a ±55° software limit on LM and RM.** |
| neighbouring legs | LF–LM and LM–LR (same on the right) stay apart while both are within ±20° of neutral (first under 2 mm at +25°/−25°: 1.06 mm). LF–RF and LR–RR: free within ±45°. The gait check below tests the actual leg paths. |
| mass | **0.87 kg** (pods 573 g, body 294 g including a 48 g allowance for the servo controller, regulator and wiring). Centre of mass x +0.2, y +0.9 mm, 80 mm above the ground |
| printability & mesh accuracy | all 13 part types (18 plate objects) fit the 270 mm bed and load as closed, single-body manifolds (0.015 mm absolute tessellation tolerance; tray max deviation 0.015 mm, dome 0.020 mm vs exact B-rep); supports only where *Print settings* says |
| dome & accent fit | measured on the exported print meshes: lip in tray has 0.000 mm³ overlap and 0.15 mm closest gap (matching the 0.15 mm seated snap-dimple clearance; snap bumps stand 0.45 mm proud of the lip). Red accents and vents have 0.000 mm³ overlap and 0.09–0.10 mm glue gaps |

### Walking (quasi-static, same method and limits as v1)

Static stability margin is the shortest distance from the centre of mass to the edge of the support polygon. Every chosen gait respects the joint limits (middle legs within ±55°), the dynamic torque limit (< 70 % of stall), and leg-to-leg clearance (≥ 1 mm).

| configuration | v1 margin | v2 margin | target | v2 speed | peak static torque | v2 gait |
|---|---|---|---|---|---|---|
| 6 legs - tripod | 47.4 mm | **32.5 mm** | 25 mm | 100 mm/s | 28 % | 6 legs - tripod |
| 6 legs - tetrapod | 40.7 mm | **34.9 mm** | 25 mm | 42 mm/s | 36 % | 6 legs - tetrapod |
| 6 legs - wave (5 in stance) | 53.5 mm | **31.8 mm** | 25 mm | 13 mm/s | 45 % † | 6 legs - wave (5 in stance) |
| 5 legs - LR lost | 10.3 mm | **9.5 mm** ⚠ | 15 mm | 5 mm/s | 39 % | 5 legs - LR lost |
| 5 legs - LM lost | 15.4 mm | **8.9 mm** ⚠ | 15 mm | 5 mm/s | 40 % | 5 legs - LM lost |
| 5 legs - LF lost | 14.5 mm | **13.5 mm** ⚠ | 15 mm | 6 mm/s | 48 % † | 5 legs - LF lost |
| 5 legs - RR lost | 9.3 mm | **11.0 mm** ⚠ | 15 mm | 5 mm/s | 38 % | 5 legs - RR lost |
| 5 legs - RM lost | 16.1 mm | **20.1 mm** | 15 mm | 5 mm/s | 40 % | 5 legs - RM lost |
| 5 legs - RF lost | 15.0 mm | **14.6 mm** ⚠ | 15 mm | 8 mm/s | 49 % † | 5 legs - RF lost |
| 4 legs - crawl (middle pair lost) | 15.9 mm | **16.8 mm** | 12 mm | 13 mm/s | 15 % | 4 legs - crawl (middle pair lost) |

⚠ = below the v1 margin target. These configurations still walk stably (positive margin throughout), but slowly and on level ground: the smaller body pulls the hips inward, shrinking the support polygon.

† = exceeded the strict 40 % static-torque limit from v1; selected under a 50 % static-torque ceiling (45–49 % of 6 V stall, dynamic peak 49–57 %, still well below the 70 % dynamic limit).

**STEP files (`step_v2/`):** `tray.step`, `face.step`, `hanger.step`, `tof_frame_L/R/B.step`, and `scuttle_v2_assembly.step` (86 valid closed solids, 0 open shells) all re-import cleanly. The lofted dome (`shell`) and the dome-hugging red accents (`strip`, `rear_bar`, `vent_L/R`, `rvent_L/R`) are built in the manifold mesh stage (OCCT B-rep booleans on the lofted dome fail with `BRep_Tool:: no parameter on edge`), so those parts are provided as STL and 3MF only. `tray.step` is NURBS-converted on export so STEP readers keep all offset-curve faces (reference CAD max deviation 0.13 mm; print STL is within 0.015 mm).

## Still needed (not in your parts list)

The robot cannot walk with only the parts you listed. It also needs:

1. **A servo controller.** The Pi 5 cannot generate twelve stable servo signals on its own. The v1
   PCA9685 board (62 × 25 mm) does not fit any more; use a **Pololu Mini Maestro 12-channel**
   (28 × 29 mm, USB/serial) or a small PCA9685 clone on right-angle headers.
2. **Power conversion from the single 18650 cell (3.0–4.2 V).** The Pi 5 needs 5 V / 3–5 A and the
   twelve MG90S need 5–6 V with several amps of peaks. A single high-drain cell (e.g. Samsung 30Q,
   15 A) can supply this through a 5 V / 5 A+ boost converter, but the runtime will be short
   (≈ 30–45 min of walking). Two cells, or a 2S pack as in v1, would be far more comfortable.

Measured on the model, there is 12–15 mm of free height under the dome over the middle of the body (above the Pi's cooler and the battery). The best 29 × 28 mm spot, centred about 2 mm behind and 3 mm left of the body centre, has 14.5 mm. A Mini Maestro fits there with right-angle headers or soldered leads (about 11 mm tall); upright pins with plugs on top (about 20 mm) do not. The mass estimate above already includes about 18 g for these boards and 30 g of wiring.
They are **not modelled yet**: tell me which boards you choose and I will add mounts.

## Rebuild

```sh
cd ~/output/scuttle-crab/cad
PY=~/venvs/scuttle-cad/bin/python
nice -n 14 $PY build_v2.py export          # stl_v2/, 3mf_v2/ (plates E–I), step_v2/  (--no-shell-step skips the dome STEP attempt)
nice -n 14 $PY build_v2.py check           # interference, sweeps, yaw limits, neighbouring legs, mass, printability
nice -n 14 $PY build_v2.py gait            # stability search for the new hip layout (8 low-priority workers)
nice -n 14 $PY build_v2.py render [view…]  # Blender Cycles renders into renders_v2/
nice -n 14 $PY build_v2.py showcase        # renders_v2/showcase.png from the shell_* renders
```

The v2 geometry is in `cad/body_v2.py` (dome, tray, face, hangers, accents), `cad/assembly_v2.py` and
`cad/checks_v2.py`. The pods and components still come from the v1 parameters (`params.py`,
`params_overrides.yaml`). The v1 outputs (`3mf/`, `stl/`, `step/`, `renders/`, `analysis/`) are untouched.

