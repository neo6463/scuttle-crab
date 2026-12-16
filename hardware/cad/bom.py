"""Bill of materials, counted from the assembly instances (6-leg build).

docs/BOM.csv, docs/BOM.md, analysis/mass_breakdown.csv
"""
from __future__ import annotations

import csv
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import assembly as A
import massprops as MP
import params
from printing import PRINT

ROOT = os.path.dirname(HERE)

FASTENERS = {
    # key: (description, used for)
    "M3x50_socket": ("ISO 4762 M3x50 socket head cap screw, A2 or 8.8", "knee clamp: femur plates + tibia (2 per leg)"),
    "M3_nyloc": ("ISO 10511 M3 nyloc nut", "knee clamp (2 per leg), eye bar (2)"),
    "M3x10_socket": ("ISO 4762 M3x10 socket head cap screw", "pod -> body ear bolts (4 per pod)"),
    "M3x10_button": ("ISO 7380 M3x10 button head screw", "yaw + lift pivot axles through the 623ZZ (2 per pod)"),
    "M3x8_button": ("ISO 7380 M3x8 button head screw", "lid (4), deck (4), battery door (2)"),
    "M3x12_socket": ("ISO 4762 M3x12 socket head cap screw", "eye bar through the lid (2)"),
    "M3_insert": ("M3 heat-set insert, L 5.7 mm, OD 4.6 mm (hole 4.0 mm)", "body sockets (24), lid (4), deck (4), door (2)"),
    "M3_insert_short": ("M3 heat-set insert, L 4.0 mm (hole 4.0 mm)", "pivot axle anchors in the coxa (2 per pod)"),
    "M2.5x5_button": ("ISO 7380 M2.5x5 button head screw", "Raspberry Pi 5 (4)"),
    "M2.5_insert": ("M2.5 heat-set insert, L 4.0 mm (hole 3.2 mm)", "Pi standoffs in the deck (4)"),
    "M2x8_self_tap": ("M2x8 pan head self-tapping screw for plastics (PT / ST2.2)",
                      "servo tabs (2 per servo) + horn-to-printed-part (2 per horn)"),
    "M2x5_self_tap": ("M2x5 pan head self-tapping screw", "ToF carriers (2 each), cameras (4 each)"),
    "M2x6_self_tap": ("M2x6 pan head self-tapping screw", "OLED clamp (2)"),
    "shim_3x5x0.5": ("DIN 988 shim washer 3 x 5 x 0.5 mm", "under each pivot axle head (2 per pod)"),
    "spacer_3x5x1.5": ("inner-race spacer 3.2 x 5 x 1.5 mm (or 3 x DIN 988 3x5x0.5 shims)",
                       "keeps the 623ZZ shield off the coxa (2 per pod)"),
}

PART_FUNCTION = {
    "chassis": "body tub: 6 pod sockets (inserts + blind-mate sleeve), battery bay, ToF + OLED mounts, vents",
    "lid": "top cover: eye-bar seat, camera FFC slots, vents",
    "deck": "electronics deck: Pi 5 standoffs, PCA9685 seat, cable + tie-wrap slots",
    "eye_bar": "stereo camera bar (70 mm baseline, 10 deg down-tilt)",
    "oled_clamp": "clamps the OLED behind the front window",
    "battery_door": "rear battery hatch (2 screws)",
    "socket_cover": "blanking plate for an empty pod socket",
    "hip_bracket": "static C-bracket: bolts to the body, holds yaw horn (top) + yaw bearing (bottom)",
    "coxa": "rotating hip block carrying both servos",
    "femur_horn": "femur plate, lift-horn side",
    "femur_pivot": "femur plate, bearing side (nyloc pockets)",
    "tibia": "near-vertical shank, clamped between the femur plates",
    "foot_cap": "TPU boot = ground contact",
}

PURCHASED = {
    "MG90S": ("TowerPro MG90S metal-gear micro servo", "2 per leg: yaw (hip) + lift",
              "each comes with horns, a horn centre screw and 2 tab screws - the BOM counts tab screws separately"),
    "horn": ("MG90S single-arm horn (supplied with the servo)", "1 per servo",
             "yaw horn is screwed to the bracket, lift horn to the femur plate"),
    "623ZZ": ("623ZZ / 623-2Z ball bearing 3 x 10 x 4 mm", "2 per leg: opposite-side support of both joints", ""),
    "dupont_2x3": ("2x3 Dupont (0.1 in) housing + 6 male crimp pins", "pod side of the blind-mate connector",
                   "glued into the bracket web window, pins protrude 6 mm"),
    "dupont_2x3_female": ("2x3 Dupont (0.1 in) housing + 6 female crimp pins", "body side, in the socket sleeve", ""),
    "pi5": ("Raspberry Pi 5 (4 or 8 GB) + official Active Cooler", "main computer", ""),
    "pca9685": ("PCA9685 16-channel PWM servo driver (Adafruit 815 or clone)", "servo PWM over I2C",
                "V+ terminal fed by the 6 V UBEC, NOT by the Pi"),
    "battery": ("2S 7.4 V 2200 mAh LiPo, approx. 105 x 35 x 20 mm, XT30", "main battery",
                "envelope parameter body/batt - measure your pack"),
    "ubec": ("6.0 V UBEC, >= 8 A continuous (e.g. 8-10 A switching BEC)", "servo power rail",
             "12 x MG90S stall = 8.4 A worst case"),
    "pi_buck": ("5.1 V / 5 A step-down regulator (e.g. Pololu D36V50F5)", "Pi 5 supply (separate from servos)", ""),
    "switch": ("panel toggle switch, 6 mm bushing, >= 10 A", "main power", "rear wall, hole 6.2 mm"),
    "oled": ("1.3 in 128x64 OLED, SH1106, I2C (4-pin)", "expressive face", "envelope from vendor drawings - measure"),
    "tof": ("VL53L1X ToF carrier (Pololu 3415 size, 12.7 x 17.8 mm)", "front + left + right obstacle sensing",
            "same I2C address: wire each XSHUT to a Pi GPIO and re-address at boot"),
    "cam": ("OV9281 1 MP global-shutter mono camera, 25 x 24 mm board, M12 lens", "front stereo pair (70 mm baseline)",
            "needs a 22-pin (Pi 5) to 15-pin FFC, 150-200 mm"),
}

OTHER = [
    ("FFC 22-pin 0.5 mm to 15-pin 1.0 mm camera cable, 200 mm", 2, "camera -> Pi 5 CAM/DISP ports"),
    ("XT30 connector pair", 2, "battery lead + power distribution"),
    ("inline blade-fuse holder + 10 A fuse", 1, "battery positive, before the switch"),
    ("silicone wire 18 AWG (red/black), 0.5 m each", 1, "battery -> switch -> UBEC / buck"),
    ("silicone wire 22-24 AWG, 3 colours, approx. 3 m", 1, "pod harness: 6 wires per pod, 120-150 mm service loop"),
    ("female-female jumper wires / JST-SH (Qwiic) leads", 10, "I2C bus to OLED, PCA9685, 3 x ToF; XSHUT lines"),
    ("hook-and-loop strap 20 mm x 200 mm", 1, "battery retention (battery slides for COM trim)"),
    ("zip ties 2.5 mm", 20, "harness to deck tie slots"),
    ("heat-shrink tubing assortment", 1, "servo extension joints"),
]


def fmt_q(n):
    return str(int(n)) if float(n).is_integer() else f"{n:.1f}"


def main():
    P = params.load()
    model = A.Model(P)
    MC = A.MeshCache(model.S)
    MM = MP.MassModel(P, MC)
    insts = model.instances(A.stand_pose(P))
    m_tot, com, rows = MM.totals(insts)

    cnt = Counter((it.cat, it.key) for it in insts)
    mass_of = {}
    for (name, key, cat, m, cB) in rows:
        mass_of[key] = m
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    out = []
    # printed parts (counts from the build; socket covers are extra for the 4-leg build)
    for n, spec in PRINT.items():
        q_build = cnt.get(("printed", n), 0) + cnt.get(("tpu", n), 0)
        q = max(q_build, spec["qty"])
        m = MM.part(n, "tpu" if n == "foot_cap" else "printed")[0]
        out.append(dict(section="1 Printed parts", item=n, spec=f"{spec['mat']}, stl/{n}_x{spec['qty']}.stl",
                        qty=q, used_for=PART_FUNCTION[n], unit_mass_g=round(m, 1),
                        notes=("print: " + spec["why"] +
                               ("; not used in the 6-leg build" if n == "socket_cover" else ""))))
    for (cat, key), q in sorted(cnt.items()):
        if cat == "purchased" and key in PURCHASED:
            d, use, note = PURCHASED[key]
            out.append(dict(section="2 Purchased mechanical + electronics", item=key, spec=d, qty=q, used_for=use,
                            unit_mass_g=round(MP.purchased_mass(P, key), 1), notes=note))
    for (cat, key), q in sorted(cnt.items()):
        if cat == "fastener":
            d, use = FASTENERS[key]
            out.append(dict(section="3 Fasteners", item=key, spec=d, qty=q, used_for=use,
                            unit_mass_g=round(MP.purchased_mass(P, key), 2), notes=f"buy {q + max(2, round(q * 0.1))} (spares)"))
    out.append(dict(section="3 Fasteners", item="horn_centre_screw", spec="servo horn centre screw (supplied with MG90S)",
                    qty=12, used_for="horn to output spline", unit_mass_g=0.1, notes="from the servo bags"))
    for (d, q, use) in OTHER:
        out.append(dict(section="4 Wiring + consumables", item=d.split(",")[0], spec=d, qty=q, used_for=use,
                        unit_mass_g="", notes="lumped in the 55 g harness allowance"))
    with open(os.path.join(ROOT, "docs", "BOM.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    # mass breakdown by category / group
    by_cat, by_key = defaultdict(float), defaultdict(float)
    for (name, key, cat, m, cB) in rows:
        by_cat[cat] += m
        by_key[(cat, key)] += m
    with open(os.path.join(ROOT, "analysis", "mass_breakdown.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["category", "item", "qty", "mass_g"])
        for (cat, key), m in sorted(by_key.items(), key=lambda kv: -kv[1]):
            w.writerow([cat, key, cnt.get((cat, key), 1), round(m, 1)])
        w.writerow(["TOTAL", "", "", round(m_tot, 1)])

    # markdown
    L = ["# SCUTTLE - Bill of Materials", "",
         f"Generated by `cad/bom.py` from the assembly model (6-leg build, {len(insts)} placed instances). "
         "Quantities of printed parts, purchased parts and fasteners are counted from the CAD instances, "
         "not typed by hand.", "",
         f"**Estimated mass, complete robot: {m_tot:.0f} g** "
         f"(printed PETG {by_cat['printed']:.0f} g, TPU {by_cat['tpu']:.0f} g, purchased {by_cat['purchased']:.0f} g, "
         f"fasteners {by_cat['fastener']:.0f} g, harness allowance {MP.HARNESS[0]:.0f} g). "
         f"COM (body frame, origin on the ground under the body centre): "
         f"({com[0]:.1f}, {com[1]:.1f}, {com[2]:.1f}) mm.", ""]
    sec = None
    for r in out:
        if r["section"] != sec:
            sec = r["section"]
            L += ["", f"## {sec[2:]}", "", "| item | specification | qty | used for | unit mass (g) | notes |",
                  "|---|---|---:|---|---:|---|"]
        L.append(f"| {r['item']} | {r['spec']} | {fmt_q(r['qty'])} | {r['used_for']} | {r['unit_mass_g']} | {r['notes']} |")
    L += ["", "## Print summary", "",
          "| plate | material | parts | file |", "|---|---|---|---|"]
    import json
    pj = os.path.join(ROOT, "3mf", "plates.json")
    if os.path.exists(pj):
        lay = json.load(open(pj))
        for pid, Lp in lay.items():
            names = Counter(p["part"] for p in Lp["parts"])
            L.append(f"| {pid} | {Lp['material']} | " + ", ".join(f"{v} x {k}" for k, v in names.items()) +
                     f" | 3mf/{Lp['file']} |")
    L += ["", "Notes", "",
          "- Self-tapping M2 screws go into 1.7 mm pilot holes (parameter `fit.m2_pilot`); do not over-tighten in PETG.",
          "- Heat-set inserts: hole diameters are parameters (`ins.*`); change them to match the inserts you buy.",
          "- The two socket covers are only needed when a pod is removed (5- or 4-leg operation).",
          "- Buy at least 2 spare MG90S: a stripped or burnt servo is the most likely field failure, and the "
          "hot-swap pod is designed so a spare pod can be swapped in in under 2 minutes."]
    with open(os.path.join(ROOT, "docs", "BOM.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"BOM rows {len(out)}, total mass {m_tot:.1f} g, COM {com.round(1)}")
    for k, v in sorted(by_cat.items()):
        print(k, round(v, 1))


if __name__ == "__main__":
    main()
