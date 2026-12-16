#!/usr/bin/env python3
"""Build SCUTTLE_proposal.docx in the course proposal-template layout (sections 01-09).

Run:  uv run --with python-docx python build_proposal_template.py
The full 29-page v1.2 text is kept in SCUTTLE_proposal_v1.2_full.docx.
"""
from __future__ import annotations

import os
import re
import subprocess

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Emu, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
OUT = os.path.join(HERE, "SCUTTLE_proposal.docx")

NAVY = RGBColor(0x17, 0x32, 0x4D)
TEAL = RGBColor(0x14, 0x6A, 0x73)
GREY = RGBColor(0x58, 0x67, 0x77)
INK = RGBColor(0x20, 0x2D, 0x39)
FONT = "Arial"
BORDER = "CDD8E0"
PAGE_W = 11905
MARGIN = 1037
TEXT_W = PAGE_W - 2 * MARGIN  # 9831 twips

# Budget lines: (item, qty label, qty, unit USD, note). Totals are computed, never typed.
BUDGET = [
    ("4008 gimbal BLDC, ≈ 100 KV, hollow shaft", "12", 12, 16, "one per joint; bought 4 + 8 around the gate"),
    ("AS5600 magnetic encoder board", "12", 12, 3, "rotor angle for FOC"),
    ("SimpleFOC Mini (DRV8313) driver", "12", 12, 9, "one per joint"),
    ("ESP32 DevKit leg controller", "6", 6, 5, "two joints each"),
    ("CAN transceiver SN65HVD230", "7", 7, 2, "6 legs + gait master"),
    ("Printed 20:1 cycloidal drive files", "1", 1, 15, "covers all joints"),
    ("Drive hardware kit (bearings, pins)", "12", 12, 4, "per joint"),
    ("ESP32-S3 DevKitC", "1", 1, 9, "gait master"),
    ("ESP32-CAM", "1", 1, 9, "vision sensor"),
    ("1.3″ I²C OLED, 128 × 64", "1", 1, 4, "face"),
    ("MPU-6050 IMU", "1", 1, 3, "tilt correction"),
    ("MG996R servo", "2", 2, 8, "scoop + bin lid"),
    ("TMC2209 stepper driver (fallback)", "12", 12, 2, "only if the fallback is taken"),
    ("4S 5 Ah Li-ion pack + BMS", "1", 1, 45, "74 Wh"),
    ("5 V / 5 A buck, fuse, soft-start FET", "1", 1, 18, "power"),
    ("PETG + TPU filament", "2 kg", 2, 20, "shell, legs, feet, bin"),
    ("Fasteners, inserts, wiring, connectors", "—", 1, 45, "M3 kit, JST, silicone wire"),
    ("Cloud GPU, Isaac Lab training", "60 h", 60, 1, "only if no lab GPU (Q6)"),
]
SUBTOTAL = sum(q * u for _, _, q, u, _ in BUDGET)
CONTINGENCY = round(SUBTOTAL * 0.10)
TOTAL = SUBTOTAL + CONTINGENCY

REFERENCES = [
    "P. F. Proença and P. Simões, “TACO: Trash Annotations in Context for Litter Detection,” arXiv:2003.06975, 2020 (preprint).",
    "M. Kraft, M. Piechocki, B. Ptak and K. Walas, “Autonomous, Onboard Vision-Based Trash and Litter Detection in Low Altitude Aerial Images Collected by an Unmanned Aerial Vehicle,” Remote Sensing, vol. 13, no. 5, art. 965, 2021 (journal).",
    "P. Mittal et al., “SpotGarbage: smartphone app to detect garbage using deep learning,” UbiComp 2016 (conference).",
    "Searial Cleaners, “BeBot — beach cleaning robot,” product documentation, accessed October 2026.",
    "Disney Research Zurich, “Beachbot: a robot that draws on the beach,” 2015.",
    "CoretechR, “ZeroBug — DIY hexapod robot,” GitHub, 2021.",
    "ggldnl, “Hexapod — open-source six-legged robot,” GitHub, 2024.",
    "T. Michiels, “ARACHNE-18 — six legs, eighteen actuators,” GitHub, 2026.",
    "Sweep Dynamics, product listings for the 4:1 micro planetary, 8:1 micro lotus, 20:1 micro cycloidal, 26:1 high-torque cycloidal and 26:1 micro harmonic drives and the 25:1 Cricket Drive MK II, sweepdynamics.com, accessed October 2026.",
    "“A Benchmark Reference for ESP32-CAM Module,” arXiv:2505.24081, 2025 (preprint).",
    "EdgeAIStack, “YOLOv8n on Raspberry Pi 5 (CPU) benchmark record,” 2026.",
    "Hailo, “YOLO on Raspberry Pi 5 with Hailo-8L,” community benchmark thread, 2025.",
    "G. Jocher et al., “Ultralytics YOLO11,” 2024.",
    "Z. Zhang, “A Flexible New Technique for Camera Calibration,” IEEE TPAMI, vol. 22, no. 11, pp. 1330–1334, 2000 (journal).",
    "R. Hartley and A. Zisserman, Multiple View Geometry in Computer Vision, 2nd ed., Cambridge University Press, 2004 (book).",
    "A. Skuric et al., “SimpleFOC: A Field Oriented Control Library for Arduino,” 2023.",
    "B. Katz, J. Di Carlo and S. Kim, “The MIT Mini Cheetah: Design and Control of a Robust Quadruped Robot,” ICRA 2019 (conference).",
    "OpenCV, “Camera calibration and 3D reconstruction,” documentation, accessed October 2026.",
    "KingKong Robotics, “Jumper: a 22-DoF crab robot,” GitHub repository KingKongRobotics/jumper and hardware specification (docs/HARDWARE.md), Apache-2.0, accessed October 2026.",
    "M. Mittal et al., “Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning,” arXiv:2511.04831, 2025 (preprint).",
]

# --------------------------------------------------------------------------
# low-level helpers
# --------------------------------------------------------------------------

def _el(tag, **attrs):
    e = OxmlElement(tag)
    for k, v in attrs.items():
        e.set(qn(k.replace("_", ":", 1)), str(v))
    return e


def set_font(run_or_style, size=None, bold=None, italic=None, color=None):
    f = run_or_style.font
    f.name = FONT
    rpr = run_or_style.element.get_or_add_rPr() if hasattr(run_or_style.element, "get_or_add_rPr") else run_or_style.element.rPr
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = _el("w:rFonts")
        rpr.insert(0, fonts)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(a), FONT)
    if size is not None:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    if color is not None:
        f.color.rgb = color


def para_border(p, side="bottom", color=BORDER, sz=6, space=4):
    ppr = p._p.get_or_add_pPr()
    bdr = ppr.find(qn("w:pBdr"))
    if bdr is None:
        bdr = _el("w:pBdr")
        ppr.append(bdr)
    bdr.append(_el(f"w:{side}", w_val="single", w_sz=sz, w_space=space, w_color=color))


def para_shade(p, fill="EAF0F4", indent=110):
    ppr = p._p.get_or_add_pPr()
    shd = _el("w:shd", w_val="clear", w_color="auto", w_fill=fill)
    anchor = None
    for tag in ("w:tabs", "w:suppressAutoHyphens", "w:spacing", "w:ind", "w:contextualSpacing", "w:jc", "w:rPr"):
        anchor = ppr.find(qn(tag))
        if anchor is not None:
            break
    if anchor is not None:
        anchor.addprevious(shd)
    else:
        ppr.append(shd)
    p.paragraph_format.left_indent = Emu(indent * 635)
    p.paragraph_format.right_indent = Emu(indent * 635)


def rich(p, text, size=None, color=None, italic=None, bold=None):
    """Add runs to p. **x** = bold, {{x}} = highlighted placeholder."""
    for tok in re.split(r"(\*\*.+?\*\*|\{\{.+?\}\})", text):
        if not tok:
            continue
        if tok.startswith("**"):
            r = p.add_run(tok[2:-2])
            set_font(r, size=size, bold=True, italic=italic, color=color)
        elif tok.startswith("{{"):
            r = p.add_run(tok[2:-2])
            set_font(r, size=size, bold=bold, italic=italic, color=color)
            rpr = r._r.get_or_add_rPr()
            rpr.append(_el("w:highlight", w_val="yellow"))
        else:
            r = p.add_run(tok)
            set_font(r, size=size, bold=bold, italic=italic, color=color)
    return p


# --------------------------------------------------------------------------
# document + styles
# --------------------------------------------------------------------------

doc = Document()

sec = doc.sections[0]
sec.page_width, sec.page_height = Emu(11905 * 635), Emu(16838 * 635)
sec.top_margin, sec.bottom_margin = Emu(1008 * 635), Emu(936 * 635)
sec.left_margin = sec.right_margin = Emu(MARGIN * 635)
sec.header_distance, sec.footer_distance = Emu(418 * 635), Emu(432 * 635)

st = doc.styles
normal = st["Normal"]
set_font(normal, size=10.5, color=INK)
normal.paragraph_format.space_after = Pt(5)
normal.paragraph_format.space_before = Pt(0)
normal.paragraph_format.line_spacing = 1.06
normal.element.rPr.append(_el("w:lang", w_val="en-GB"))

t = st["Title"]
set_font(t, size=25, bold=True, color=NAVY)
t.paragraph_format.space_after = Pt(7)
t.paragraph_format.space_before = Pt(0)
t.paragraph_format.line_spacing = 1.0
t.paragraph_format.keep_with_next = True
ppr = t.element.get_or_add_pPr()
for old in ppr.findall(qn("w:pBdr")):
    ppr.remove(old)
bd = _el("w:pBdr")
bd.append(_el("w:bottom", w_val="single", w_sz=8, w_space=4, w_color="4F81BD"))
_anchor = None
for _tag in ("w:shd", "w:tabs", "w:spacing", "w:ind", "w:contextualSpacing", "w:jc", "w:rPr"):
    _anchor = ppr.find(qn(_tag))
    if _anchor is not None:
        break
if _anchor is not None:
    _anchor.addprevious(bd)
else:
    ppr.append(bd)

h2 = st["Heading 2"]
set_font(h2, size=11.5, bold=True, color=TEAL)
h2.paragraph_format.space_before = Pt(10)
h2.paragraph_format.space_after = Pt(4)
h2.paragraph_format.keep_with_next = True

for name, size, col, bold, ital in [
    ("Kicker", 8.5, TEAL, True, False),
    ("Small", 9, GREY, False, False),
    ("Caption", 8.5, GREY, False, False),
    ("TableText", 9.5, INK, False, False),
    ("RefText", 8.5, INK, False, False),
]:
    try:
        s = st[name]
    except KeyError:
        s = st.add_style(name, 1)
    s.base_style = normal
    set_font(s, size=size, bold=bold, italic=ital, color=col)
    s.paragraph_format.space_after = Pt(3 if name in ("TableText", "RefText") else 4)
    s.paragraph_format.line_spacing = 1.0 if name in ("TableText", "RefText") else 1.05
st["Caption"].paragraph_format.space_before = Pt(2)
st["Caption"].paragraph_format.space_after = Pt(6)

lb = st["List Bullet"]
set_font(lb, size=11, color=INK)
lb.paragraph_format.space_after = Pt(2)
lb.paragraph_format.line_spacing = 1.05

# header / footer ------------------------------------------------------------
hp = sec.header.paragraphs[0]
hp.text = ""
para_border(hp, "bottom", BORDER, 6, 5)
r = hp.add_run("COMPUTER VISION  /  FOURTH YEAR")
set_font(r, size=8, bold=True, color=NAVY)
r = hp.add_run("       2026–2027  ·  PROJECT PROPOSAL  ·  SCUTTLE")
set_font(r, size=8, color=INK)

fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
r = fp.add_run("SCUTTLE proposal  |  ")
set_font(r, size=8, color=GREY)
r = fp.add_run()
set_font(r, size=9, bold=True, color=NAVY)
for kind, txt in (("begin", None), (None, "PAGE"), ("end", None)):
    if kind:
        r._r.append(_el("w:fldChar", w_fldCharType=kind))
    else:
        it = OxmlElement("w:instrText")
        it.set(qn("xml:space"), "preserve")
        it.text = txt
        r._r.append(it)

# --------------------------------------------------------------------------
# building blocks
# --------------------------------------------------------------------------

def P(text="", style=None, **kw):
    p = doc.add_paragraph(style=style)
    if text:
        rich(p, text, **kw)
    return p


def H(text):
    return doc.add_paragraph(text, style="Heading 2")


def banner(kicker, title, page_break=True):
    k = doc.add_paragraph(style="Kicker")
    if page_break:
        k.paragraph_format.page_break_before = True
    k.add_run(kicker)
    doc.add_paragraph(title, style="Title")


def bullets(items, size=None):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        rich(p, it, size=size)


def callout(text, size=9.5):
    p = doc.add_paragraph(style="Small")
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    para_shade(p)
    rich(p, text, size=size, color=GREY)
    return p


def figure(name, width_cm, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(os.path.join(FIG, name), width=Cm(width_cm))
    c = doc.add_paragraph(style="Caption")
    rich(c, caption, size=8.5, color=GREY)


def _cell_borders(tbl):
    tblPr = tbl._tbl.tblPr
    b = _el("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b.append(_el(f"w:{side}", w_val="single", w_sz=4, w_color=BORDER, w_space=0))
    anchor = None
    for tag in ("w:shd", "w:tblLayout", "w:tblCellMar", "w:tblLook"):
        anchor = tblPr.find(qn(tag))
        if anchor is not None:
            break
    if anchor is not None:
        anchor.addprevious(b)
    else:
        tblPr.append(b)
    if tblPr.find(qn("w:tblLayout")) is None:
        tblPr.append(_el("w:tblLayout", w_type="fixed"))


def table(headers, rows, widths, size=9.5, first_col_teal=False, align_right=(), space_after=True, bold_last=False, blank_cols=(), keep=False):
    assert sum(widths) <= TEXT_W + 5, (sum(widths), TEXT_W)
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _cell_borders(tbl)
    grid = tbl._tbl.tblGrid
    for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(w))

    def fill(cell, text, w, bold=False, color=INK, shade=None, right=False):
        cell.width = Emu(w * 635)
        tcPr = cell._tc.get_or_add_tcPr()
        if shade:
            tcPr.append(_el("w:shd", w_val="clear", w_color="auto", w_fill=shade))
        mar = _el("w:tcMar")
        for side, v in (("top", 70), ("left", 95), ("bottom", 70), ("right", 95)):
            mar.append(_el(f"w:{side}", w_w=v, w_type="dxa"))
        tcPr.append(mar)
        lines = text.split("\n")
        for i, line in enumerate(lines):
            p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
            p.style = st["TableText"]
            p.paragraph_format.space_after = Pt(0)
            if right:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            rich(p, line, size=size, color=color, bold=bold or None)
            if keep:
                p.paragraph_format.keep_with_next = True

    hdr = tbl.rows[0]
    trPr = hdr._tr.get_or_add_trPr()
    trPr.append(_el("w:tblHeader"))
    for c, h, w in zip(hdr.cells, headers, widths):
        fill(c, h, w, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF), shade="17324D")
    for ri, row in enumerate(rows):
        r_ = tbl.add_row()
        r_._tr.get_or_add_trPr().append(_el("w:cantSplit"))
        last = bold_last and ri == len(rows) - 1
        for ci, (c, txt, w) in enumerate(zip(r_.cells, row, widths)):
            fill(c, txt, w, bold=last, color=(TEAL if (first_col_teal and ci == 0) else INK),
                 right=(ci in align_right))
        if blank_cols:
            r_._tr.get_or_add_trPr().append(_el("w:trHeight", w_val=330, w_hRule="atLeast"))
    if space_after:
        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(2)
        sp.paragraph_format.line_spacing = 0.5
        for r in sp.runs:
            r.font.size = Pt(2)
    return tbl


# ==========================================================================
# PAGE 1 — title, 01, 02
# ==========================================================================
k = doc.add_paragraph(style="Kicker")
k.add_run("STUDENT PROPOSAL  /  ONE PROPOSAL PER TEAM")
doc.add_paragraph("SCUTTLE: vision-guided litter pick-up on a low-cost legged robot", style="Title")
p = P("Can a 9 USD camera on a walking robot find litter, place it on the ground within centimetres, and close the loop to a successful pick-up?", "Small", size=10.5)
p.paragraph_format.space_after = Pt(5)

P("**Working title:** Vision-guided litter detection and monocular ground localisation on a low-cost hexapod (SCUTTLE)")
P("**Team / group:** 230696, 230571, 230219")
P("**Date:** 2 November 2026  ·  Lecturer: Ibragim Atadjanov")
P("Every number in this proposal is a vendor specification, a literature value or a design target we commit to testing — none is a result of our own yet.", "Small")

H("01  Category, goal and scope")
P("**Primary category:** B — Robotics & Embodied Computer Vision. **Secondary:** G — Efficient, Robust & Generalisable Vision (inference on a Raspberry Pi 5).")
P("**Category goal and subgoal:** perception that lets a robot act physically. Our subgoal: small-object detection and monocular ground-plane localisation from a low-cost robot-mounted camera, "
  "judged by whether the robot can then pick the object up.")
P("**Task (input → output):** 640×480 frames at 10–15 fps from a fixed-focus ESP32-CAM 22 cm above the ground, tilted 26° down, plus IMU roll and pitch → per detection a class "
  "(nine classes, one a hard-negative “not-litter” class), a box and a ground position (X, Y) in the robot frame, passed to a walk-and-scoop behaviour. "
  "**Why images are essential:** the camera is the only sensor that can tell litter from non-litter and say where it lies.")
P("**Initial scope:** one 3.2 kg six-legged robot, including walking with one or two legs disabled; level paving, tile and short grass, plus wet concrete for adaptation; supervised sessions; a timeboxed classical-vision “pet” mode off the critical path. "
  "**Out of scope:** stairs and rough terrain; mapping or long-range navigation; liquids, glass and sharp metal; rain; manipulation beyond scooping; a new detector or gearbox design.")

H("02  Problem and research question")
P("**Problem and motivation:** small litter is too small for a street sweeper and too scattered for a person with a grabber. For a robot it is a hard vision case: small, weakly textured objects, "
  "strong lighting variation, occlusion, and a moving camera. Public data do not match our sensor — TACO [1] uses arbitrary cameras and distances, UAVVaste [2] is aerial — and published work reports "
  "dataset domain shift as the dominant failure mode [2, 3]; that it also holds for a fixed-focus 2 MP camera 22 cm above the ground is an assumption we test. A good box is also not a pick-up: "
  "it must become a ground position accurate to within the 90 mm scoop.")
P("**Research question:** does a compact detector trained on the robot’s own camera detect litter reliably enough on a Raspberry Pi 5, and does a single-view ground homography with IMU correction "
  "place it accurately enough, for a hexapod to pick it up unaided, including on an unseen surface and after losing one or two legs? Measured as four sub-questions:")
bullets([
    "**RQa — Detect:** mAP@0.5 on held-out images from our camera (target ≥ 0.60) at ≥ 8 Hz on the Pi 5.",
    "**RQb — Localise:** ground-position error in cm against tape-measured truth (target ≤ 5 cm at 0.5 m).",
    "**RQc — Close the loop:** ≥ 7 of 10 arena runs with no human intervention.",
    "**RQd — Adapt and degrade:** unseen-surface recall within 10 points of training; with 1–2 legs disabled, 1 m walk + 90° pivot, no fall, drift ≤ 10 cm.",
])

# ==========================================================================
# PAGE 2 — 03, 04, 05
# ==========================================================================
banner("RESEARCH BASIS", "Literature and contribution")
H("03  Closest recent work and venue relevance")
table(
    ["Paper / venue / year", "What it establishes", "Relevant limitation and our difference"],
    [
        ["**[1]** TACO: Trash Annotations in Context for Litter Detection\narXiv preprint, 2020",
         "1,500 images, 4,784 instances, 60 classes photographed in the wild; the standard near-ground litter benchmark.",
         "Arbitrary cameras and distances; no localisation. Used for pre-training and as the TACO-only baseline; we measure the drop on our camera."],
        ["**[2]** UAVVaste: onboard litter detection in aerial images\nRemote Sensing (journal), 2021",
         "772 aerial images, 3,716 annotations; on-board detection benchmarked on embedded hardware.",
         "Aerial viewpoint, detection only; collection left to a second agent. Same embedded constraint, no ground localisation."],
        ["**[3]** SpotGarbage: smartphone app to detect garbage\nUbiComp 2016 (conference)",
         "Deep-learning garbage detection on a phone; cited with [2] for dataset domain shift.",
         "Phone camera, earlier models, not a robot. Evidence for the domain-shift assumption only."],
    ],
    [3000, 3000, 3831],
    size=9,
)
P("**Nearest method and remaining gap:** a TACO-trained (or TACO + UAVVaste) YOLO-class detector run on footage from our camera; [2] is closest on embedded compute. Open for our setting: "
  "(i) the size of the domain gap for a cheap fixed-focus camera at 22 cm, (ii) how much a hard-negative class and a tracker recover, (iii) whether localisation error allows a pick-up. "
  "Existing robots [4–8, 19] are beach cleaners or open legged platforms; we know of no cheap, open, legged litter collector.")
P("**Possible venue and fit (provisional):** IROS (embodied perception) or ICIP (embedded detection). None of [1]–[3] is from the priority venues (Q1), and we claim a measured end-to-end system, not a conference-level method.")

H("04  Hypothesis and candidate contribution")
P("**Hypothesis:** a YOLO11n detector fine-tuned on the robot’s own camera, with a hard-negative class, will beat the same model trained on TACO alone on scene-held-out test images, and an INT8 export "
  "at 320×320 will stay close to full-resolution accuracy at ≥ 8 Hz on the Pi 5, because the domain gap (sensor, height, viewpoint, surfaces), not model capacity, is the dominant error source [2, 3]. "
  "A second hypothesis: a gait policy trained in simulation with random leg loss will hold the commanded pivot with one or two legs disabled, because the support polygon changes but the command does not.")
P("**Candidate contribution:** not a new detector, but a measured, scene-split evaluation of the whole chain — detection → IMU-corrected homography → pick-up — on a low-cost robot: the TACO → own-camera "
  "gap, a hard-negative and tracker ablation, localisation error against distance, a zero-shot vs adapted surface comparison, and a leg-loss test. Integration is not the claim; locating where the chain loses accuracy is.")

H("05  Proposed approach")
P("**Pipeline:** ESP32-CAM streams MJPEG over Wi-Fi → Pi 5 → YOLO11n at 320×320, INT8 (NCNN) → IoU tracker with a five-frame class vote → bottom-centre of the box as ground-contact point → homography "
  "to (X, Y), corrected by IMU roll/pitch → target selection (distance, confidence, collectability) → behaviour state machine → UART to an ESP32-S3 running the 100 Hz servo loop, with the 50 Hz gait policy on the Pi "
  "(Isaac Lab-trained, leg-mask aware). The Pi decides; the microcontrollers move (Appendix C).")
P("**Reused:** YOLO11n COCO weights [13]; TACO and UAVVaste for pre-training; Zhang calibration with OpenCV [14, 18]; Sweep Dynamics printable drives [9]; Jumper [19] as a proportions reference. "
  "**Developed by us:** the 1,500-image nine-class dataset; training, INT8 export, adaptation and evaluation scripts; homography with IMU correction; tracker and target selector; the Isaac Lab scene and fault-tolerant gait policy; behaviour machine, firmware and mechanics. "
  "TACO and UAVVaste are training data only; at test time the robot uses camera frames and IMU only.")

# ==========================================================================
# PAGE 2b — HOW
# ==========================================================================
banner("METHOD — THE HOW", "How each stage is actually done")
P("The sections above say what we will measure and why. This section says **how**, stage by stage: the procedure, the tool, the starting parameters, and the artefact that shows the step was done. "
  "Every parameter is a starting point, written into the run config and changed only with a recorded reason.", size=9)

H("05.1  Capture, label and split the data")
P("1. Mount the ESP32-CAM at 220 mm and 26°, focus at 0.5 m, lock the lens, log the lens position. 2. Capture 10 scenes (8 paving/tile, 2 grass), 150 frames each, 3–8 items per frame from the nine classes plus empty "
  "frames and hard negatives; vary 0°/15°/30° yaw and overcast/direct sun. 3. Write scene ID, surface, lux, yaw and camera pose to capture_log.csv. 4. Label in CVAT: boxes plus a 1–5 difficulty flag; 20 % "
  "double-labelled, disagreements adjudicated, and the agreement score kept as the ceiling. 5. Freeze the scene→split file before any training: 60/20/20 = 900/300/300 — six paving/tile scenes for training, two for "
  "validation, two grass scenes for test. 6. Capture 200 unlabelled wet-concrete frames at the site for the adaptation experiment. Training surfaces and test surface are disjoint; that is what makes “adapts to several environments” testable.", size=9)
table(
    ["Class (nine)", "Examples", "Instances"],
    [
        ["1–2 · bottle, can", "PET bottle, drink can", "≥ 200 each"],
        ["3–4 · cup, carton", "paper cup, juice carton", "≥ 150 each"],
        ["5–6 · paper, film", "napkin, crisp packet, wrapper", "≥ 200 each"],
        ["7–8 · butt, other rigid", "cigarette butt, small hard plastic", "≥ 150 each"],
        ["9 · hard negative", "leaf, stone, twig, cable, shoe, drain, painted line", "≥ 300"],
    ],
    [2300, 5031, 2500],
    size=9,
    space_after=False,
    keep=True,
)
P("**Table 05.1** Class list and instance targets; the hard-negative class is scored as “not-litter”, never collected.", "Caption")

H("05.2  Train, export and adapt the detector")
P("Start from YOLO11n COCO [13]. Train at 320×320, the deployment size, so there is no train/test resolution mismatch; repeat at 640 only for the compute row. Recipe: SGD, lr0 0.01 with cosine decay, "
  "100 epochs, early stop 20, batch 16, weight decay 5e-4, mosaic 1.0, HSV jitter, horizontal flip only, scale 0.5, copy-paste 0.3, three seeds (0/1/2). Augmentation also models what the environment does "
  "to the image: brightness/contrast ±30 %, shadow and blur, JPEG quality 60–95, and objects pasted onto surface patches from the held-out surfaces — training only, never test frames.", size=9)
P("Export PyTorch → ONNX (opset 17) → NCNN INT8 with 500 calibration images from training scenes only; accept the export if mAP drops ≤ 3 points and latency is ≤ 140 ms p95 on the Pi 5. One infer.py is used "
  "by both the robot and the evaluation, so the measured model is the deployed model.", size=9)
P("**Adaptation:** zero-shot on the unseen surface, then adapt once per site on 200 unlabelled frames: re-estimate BatchNorm statistics and fine-tune the detection head for 10 min on the Pi, with confidence "
  "≥ 0.7 pseudo-labels, class-balanced, and a 10 % replay of labelled training frames to prevent drift. Report zero-shot vs adapted recall per surface; keep the unadapted model as the fallback if adaptation loses accuracy.", size=9)
P("**Hard negatives:** 300 background crops (leaf, stone, twig, cable, drain, painted line, shoe) are labelled as class 9 and mined once from training scenes; the tracker’s five-frame vote is what stops a single "
  "hard-negative frame from becoming a target.", size=9)

H("05.3  From a box to a ground point (the maths)")
P("**Calibration:** 9×6 checkerboard, 25 mm squares, 20 views at 0.2–1.5 m; cv2.calibrateCamera; accept RMS ≤ 0.5 px. Store K, distortion and the mount (h = 0.22 m, pitch 26°) in calib.yaml.", size=9)
P("**Ground homography:** with the ground at Z = 0 and camera pose (R, t), x ∼ K [r₁ r₂ t] X. Fit H two ways and cross-check: (a) from h, pitch and K; (b) cv2.findHomography on ≥ 8 tape-measured ground "
  "points, RANSAC at 3 px. Accept when the two agree within 3 px at 1 m.", size=9)
P("**IMU correction, per frame:** a complementary filter (α = 0.98) on the MPU-6050 gives roll φ and pitch θ at 100 Hz, interpolated to the frame timestamp. The ground normal in the body frame is n = R(φ, θ)·[0, 0, 1]ᵀ. "
  "For the bottom-centre pixel p = (u, v): d = K⁻¹p; d_b = R_bc d; s = −h / (n·d_b); P_b = s d_b; return (P_bx + x_c, P_by + y_c), with (x_c, y_c) the camera’s fixed offset from the body origin. This is a ray–plane intersection with the measured normal, not a re-fitted homography, "
  "so tilt costs one 3×3 rotation per frame.", size=9)
P("**Contact point and error budget (estimate):** use the bottom-centre of the box, and only if its bottom edge is visible; otherwise drop the detection and wait for the vote. At 0.5 m one pixel in v is ≈ 2–3 mm "
  "on the ground, so the 90 mm scoop leaves ≈ ±30 px of slack; at 1.0 m it is ≈ 5–6 mm, hence the looser 12 cm target. The binding terms are pitch bias (0.5° ≈ 4 mm at 0.5 m) and bottom-edge jitter, not H — "
  "which is exactly what the localisation experiment measures.", size=9)
P("**Implementation:** localise.py, ≈ 30 lines of NumPy, checked by a synthetic test: project known 3-D ground points through a known pose, localise, assert < 1 mm round trip. It runs on the Pi in < 1 ms.", size=9)

H("05.4  Track, choose, walk and scoop")
P("**Tracker:** greedy IoU association (IoU ≥ 0.3), max age 5 frames, 5-frame class histogram, confirmed after 3 hits at conf ≥ 0.45, box = median of the last 5 frames.", size=9)
P("**Target score:** s = 0.5·conf + 0.3·(1 − d/1.2) + 0.2·class_prior, over confirmed tracks with 0.25 ≤ d ≤ 1.2 m and |bearing| ≤ 35°; switch target only if the new score beats the current by 0.15.", size=9)
P("**Behaviour:** IDLE → SEARCH (rotate 30° in place, settle 300 ms) → APPROACH (walk to 0.35 m, re-detect every 3 frames) → ALIGN (yaw until |bearing| ≤ 3°) → COLLECT (lower, creep 120 mm at 0.06 m/s, lift 40 mm, "
  "tilt 30°) → DEPOSIT (bin IR beam +1) → SEARCH. Lost target or timeout returns to SEARCH; FAULT (stall, watchdog, tilt) cuts motor power from any state and needs a manual reset. PET mode is off the critical path.", size=9)

H("05.5  Walk on six, five or four legs (Isaac Lab)")
P("**Why simulation:** a leg failure cannot be staged safely or repeatably on the robot, and the controller needs thousands of failures to learn from. We build the robot in NVIDIA Isaac Lab [20]: CAD → URDF → USD, "
  "mass and inertia from CAD, joint limits, backlash and foot friction; 4,096 parallel environments on a flat plane with the three surface textures.", size=9)
P("**What the policy sees and does:** at 50 Hz on the Pi, observation = 12 joint positions + 12 velocities + IMU (6) + foot contacts (6) + command (vₓ, ω) + a 6-bit leg-availability mask; action = 12 joint-position "
  "offsets passed over UART to the ESP32-S3, which runs the 100 Hz servo loop. An MLP (2 × 128) is small enough for the Pi and keeps the real-time loop on the microcontroller. Training includes a 0–20 ms random "
  "delay, so the Pi→S3 link is inside the policy’s distribution.", size=9)
P("**Failure curriculum:** start with six legs, then with probability rising to 0.5 per episode disable one or two in three ways — joint locked at its current angle, joint free (zero torque), leg removed (contact and mass "
  "removed). The mask tells the policy which legs are gone; the reward (velocity and yaw tracking, upright, foot clearance, torque, slip, fall penalty) is unchanged, so success means the same command with fewer legs.", size=9)
P("**Pivot point:** the command is a body-frame velocity and yaw rate about the body centre. The acceptance test is that the body centre stays on the commanded turn centre through 90°; drift is measured from an overhead "
  "camera and floor markers. A four-leg static crawl (one leg lifted at a time, support polygon checked) is kept as the non-learned fallback and as the baseline the policy must beat.", size=9)
P("**Training and transfer:** PPO (RSL-RL) for ≈ 10⁸ steps, 3 seeds, ≈ 8 h per run on one RTX 4090-class GPU (estimate; lab access to confirm, Q6; 60 cloud GPU-hours budgeted). Domain randomisation: mass ±10 %, "
  "friction 0.4–1.2, motor strength ±15 %, latency 0–20 ms, IMU bias and noise. Transfer is zero-shot, then a 10-minute supervised trim of three parameters only (body height, gait phase, yaw gain); no reinforcement "
  "learning on the physical robot. The policy is exported to ONNX and the same script evaluates it in simulation and on the robot.", size=9)

H("05.6  Evaluate and report")
P("**Scripts, one per experiment:** eval_detect.py (pycocotools mAP, per class, confusion matrix), eval_loc.py (Euclidean error, p50/p95, per distance), eval_adapt.py (zero-shot vs adapted per surface), eval_sim.py "
  "(success, falls, pivot drift per leg mask), eval_compute.py (1,000 frames, p50/p95 latency, thermal), eval_e2e.py (arena log parser), make_tables.py (JSONL → report tables; no hand-typed numbers).", size=9)
P("**Statistics:** scene-level cluster bootstrap (1,000 resamples) for confidence intervals; 3 training seeds; Wilson intervals for pick-up rates; a difference counts only when intervals do not overlap. The primary "
  "metric is fixed before the pilot: mAP@0.5 on the 300-image, scene-held-out test set, with grass as the unseen surface.", size=9)
P("**Artefacts and logging:** dataset v1 + split.json, calib.yaml, runs/ + model_int8, policy.onnx, e2e.jsonl. Every run writes runs/<date>_<exp>/{config.yaml, metrics.json, keyframes/, stdout.log}; report tables are "
  "generated from those files, so a number that is not in a log cannot appear in the report.", size=9)
table(
    ["Stage", "Artefact (repository)", "Done when"],
    [
        ["Data", "data/v1/, split.json", "1,500 images; 300 test scenes; agreement reported"],
        ["Calibration", "calib.yaml, localise.py", "RMS ≤ 0.5 px; two H routes agree ≤ 3 px; unit test passes"],
        ["Detector", "runs/, model_int8", "mAP ≥ 0.60 on grass; ≥ 8 Hz and p95 ≤ 140 ms"],
        ["Gait policy", "policy.onnx, sim_eval.json", "1 m + 90° with two legs off; zero-shot transfer"],
        ["Integration", "behaviour.py, e2e.jsonl", "10 arena runs, ≥ 7 without intervention"],
    ],
    [1500, 4400, 3931],
    size=8.5,
    space_after=False,
    keep=True,
)
P("**Table 05.2** Each stage leaves an artefact and a pass condition; a stage with neither is not finished.", "Caption")


# ==========================================================================
# PAGE 3 — 06, 07
# ==========================================================================
banner("EXPERIMENTAL DESIGN", "Starting point and evidence")
H("06  Data, baseline and resources")
table(
    ["Resource", "Selected starting point and access status"],
    [
        ["Data",
         "**Own set (pending — capture not started):** 1,500 images, 10 scenes × 150 frames, from the ESP32-CAM at its mounted height; 3 labelled surfaces (paving, tile, grass) plus 200 unlabelled wet-concrete frames for adaptation; "
         "train 6 paving/tile scenes, validate 2, test 2 grass scenes; 2 lighting conditions (overcast, direct sun), 0°/15°/30° yaw; 9 classes; CVAT boxes with a 1–5 difficulty flag, 20 % double-labelled. "
         "**TACO [1]** and **UAVVaste [2]:** pre-training only, per-image Flickr licences for TACO; download planned week 2 (pending)."],
        ["Baselines",
         "(1) Colour-and-shape rule (Lab thresholds, contours of 100–5,000 px², aspect-ratio classes); (2) HOG + linear SVM on sliding windows; (3) YOLO11n trained on TACO alone [13]. "
         "Ultralytics code licence to be checked against our MIT release. All **untested**."],
        ["Compute and pilot",
         "Raspberry Pi 5 owned (**verified**). Public numbers put YOLOv8n on the Pi 5 CPU at ≈ 5–12 fps at 640×640 and ≈ 50 fps on a Hailo-8L [11, 12] (**unverified**); we budget 45 ms/frame at 320×320 INT8 NCNN. "
         "Training hardware: to be confirmed. **Pilot:** day-one check of camera focus at 0.3 m and part number (OV2640/OV5640), then an export-and-latency test on the Pi 5."],
        ["Simulation",
         "**NVIDIA Isaac Lab [20]** (pending — GPU access to confirm, Q6): CAD → USD, 4,096 parallel environments, three surface textures, PPO gait policy with random leg loss. "
         "One RTX 4090-class GPU for ≈ 8 h per seed; 60 cloud GPU-hours budgeted as the fallback. Asset, training and evaluation scripts in the repository. **Untested.**"],
    ],
    [2000, 7831],
    size=8.5,
)

H("07  Validation plan")
table(
    ["Experiment", "Planned comparison", "Metric / evidence"],
    [
        ["Main comparison", "Colour rule vs HOG + SVM vs TACO-only YOLO11n vs own-camera YOLO11n, same held-out scenes.",
         "mAP@0.5 (target ≥ 0.60), mAP@0.5–0.95, recall ≥ 0.65 at 0.5 confidence; per-class and confusion matrix."],
        ["Ablation", "Detector alone vs + tracker vs + hard-negative class.", "mAP and false-positive rate per variant."],
        ["Environment / stress", "Unseen grass (surface); 200 / 1,000 / 10,000 lux; dry vs wet paving; zero-shot vs adapted on 200 unlabelled frames.",
         "Recall and false positives per condition; drop ≤ 10 points on grass; adapted vs zero-shot."],
        ["Degraded locomotion", "0 / 1 / 2 legs disabled (locked, free, removed), in Isaac Lab and on the robot.",
         "1 m walk + 90° pivot, no fall, body-centre drift ≤ 10 cm; 10 trials per condition."],
        ["Localisation", "Homography with vs without IMU correction; 20 tape-measured points at 0.3 / 0.5 / 1.0 / 1.5 m.",
         "Mean and 95th-percentile error in cm (targets ≤ 5 cm at 0.5 m, ≤ 12 cm at 1.0 m)."],
        ["Compute", "320 / 416 / 640 input; ONNX vs NCNN; FP32 vs INT8.", "Latency p50 / p95, fps (≥ 8 Hz, ≤ 140 ms), accuracy delta."],
        ["End to end", "20 pick-up trials per class on three surfaces; 10 runs in a 3×3 m arena with 8 items.",
         "Success ≥ 75 % rigid, ≥ 50 % film and paper; ≥ 7 of 10 runs without intervention; interventions counted as failures."],
    ],
    [1700, 4100, 4031],
    size=8.5,
)
P("**Split and leakage prevention:** the independent unit is the **scene**; each scene appears in exactly one of train / validation / test, never split by image, because near-duplicates from one patch of "
  "ground would inflate every number. TACO and UAVVaste never enter the test set. The v1.2 70 / 15 / 15 plan would give 225 test images, not 300; §05.1 fixes this at **60 / 20 / 20 = 900 / 300 / 300** and "
  "holds out whole surfaces on top of whole scenes (Q3).", size=9.5)
P("**Repeatability and uncertainty:** all runs are logged (JSONL plus keyframes) and every reported number comes from a script in the repository. Per-class recall is reported with confidence intervals because a "
  "300-image test set is small; localisation as a distribution, not a mean; pick-up per class. Three seeds are fixed for the detector and the gait policy (0/1/2).", size=9.5)
P("**Support / refutation:** supported if the own-camera model beats TACO-only on held-out scenes and the targets above are met, reported against the annotator-agreement ceiling, and if the degraded gait holds the pivot with two legs disabled. "
  "Contradicted if the gap is small (domain shift then is not the dominant error), if localisation misses the 90 mm scoop tolerance, or if the policy needs five or more legs. Either outcome is reported.", size=9.5)

# ==========================================================================
# PAGE 4 — 08, 09
# ==========================================================================
banner("EXECUTION PLAN", "Feasibility and ownership")
H("08  Milestones and individual contributions")
table(
    ["Milestone", "Target date / lead", "Evidence to produce"],
    [
        ["Scope and access", "Wk 2 · Integration", "Datasets, class list, parts ordered; Q1–Q6 answered."],
        ["Reproduce", "Wk 4–6 · Mechanical, Embedded", "Bench leg (wk 4); **gate wk 6:** 2 N·m, else steppers. Baselines date TBD."],
        ["Simulate and learn", "Wk 3–7 · Embedded, Integration", "URDF→USD (wk 3); walks in Isaac Lab (wk 6); 1–2 leg failures (wk 7)."],
        ["Develop and test", "Wk 9–11 · Vision/ML, Embedded", "First unaided walk (wk 9); detect→walk→scoop (wk 11); fault test (wk 11)."],
        ["Evaluate and analyse", "Wk 13 · Vision/ML", "Code freeze; ten arena runs; E1–E9 data and failure cases."],
        ["Report and release", "Wk 14 · Integration", "Report, code, dataset and datasheet, video, defence."],
    ],
    [2000, 2900, 4931],
    size=8,
)
table(
    ["Student name / ID", "Technical ownership", "Evidence of contribution"],
    [
        ["230696 · Vision/ML", "Datasets, training, export, adaptation", "Model, dataset card, metrics scripts"],
        ["230571 · Mechanical", "CAD, drives, collector, assembly, URDF", "STEP files, print settings, torque data"],
        ["230219 · Embedded", "Firmware, FOC, power, UART/CAN, gait policy", "Firmware, protocol, current log, policy.onnx"],
        ["230696, 230571 · Integration", "Behaviour machine, logs, report", "Run logs, demo video, report"],
    ],
    [3000, 3600, 3231],
    size=8,
)

H("09  Risks, fallback and responsible use")
table(
    ["Main risk", "Early check / trigger", "Fallback that preserves the question"],
    [
        ["Brushless joints cannot be tuned in time", "Two joints week 3; gate week 6", "Stepper joints specified; motors bought in two batches."],
        ["Dataset too small or biased", "Class counts and scene variety after first session", "TACO pre-training, hard negatives; report the gap."],
        ["Camera focus or frame rate too low", "Focus at 0.3 m and sensor part, day one", "Lens shim/+2 dioptre; LED ring; infer at 320."],
        ["Policy works in sim, falls on the robot", "Zero-shot wk 8; falls per 10 m", "Four-leg scripted crawl; policy trims phase and height."],
        ["Two legs off is not statically stable", "Support-polygon check in sim", "Report the measured limit; keep 1 m / 90°."],
    ],
    [2700, 3000, 4131],
    size=8,
)
P("**Permissions and safeguards:** frames may show feet or faces; sessions are supervised and such frames are blurred or discarded before release. Glass and sharp metal are excluded; an e-stop and 500 ms watchdog cut the motors. "
  "Leg-loss tests are staged in software, then on blocks, then tethered; a physical leg is removed only after the tethered run passes.", size=9.5)
P("**Support or decision needed — questions for the lecturer:**", size=10)
table(
    ["#", "Question", "Lecturer’s response"],
    [
        ["Q1", "Refs [1]–[3] are outside the priority venues. Acceptable, or add such papers?", ""],
        ["Q2", "Treat the hardware (Appendix B) and leg-loss work as supporting, judged on vision?", ""],
        ["Q3", "Primary metric mAP@0.5 ≥ 0.60 on the 60/20/20 scene split: acceptable?", ""],
        ["Q4", "Keep the 1.5-week pet mode, or drop it?", ""],
        ["Q5", "Is approval needed to capture images on campus?", ""],
        ["Q6", "Is a GPU available for Isaac Lab, or should we use the 60 cloud hours?", ""],
    ],
    [600, 6731, 2500],
    size=8,
    blank_cols=(2,),
    space_after=False,
)

# ==========================================================================
# PAGE 5 — references
# ==========================================================================
banner("NOT INCLUDED IN THE MAIN-PAGE TARGET", "References and resources")
H("References")
for i, ref in enumerate(REFERENCES, 1):
    p = doc.add_paragraph(style="RefText")
    p.paragraph_format.left_indent = Cm(0.9)
    p.paragraph_format.first_line_indent = Cm(-0.9)
    rich(p, f"**[{i}]**\t{ref}")
    p.paragraph_format.tab_stops.add_tab_stop(Cm(0.9))

H("Data, code and model resources")
table(
    ["Resource", "Used for", "Licence / access terms", "Status"],
    [
        ["TACO [1]", "Pre-training; TACO-only baseline", "Per-image Flickr licences; training only", "Pending (week 2)"],
        ["UAVVaste [2]", "Pre-training", "Not yet checked", "Pending (week 2)"],
        ["Own dataset, 1,500 images", "Train / validation / test", "Released CC BY 4.0 with datasheet; identifiable people removed", "Pending — capture not started"],
        ["YOLO11n [13]", "Detector, fine-tuned from COCO weights", "To be checked against our MIT release", "Untested"],
        ["Sweep Dynamics 20:1 cycloidal files [9]", "Printed joint drives", "Personal use; not redistributed; ≈ 15 USD", "Pending purchase"],
        ["Jumper [19]", "Proportions and behaviour reference", "Apache-2.0; meshes not reused", "Held (verified)"],
        ["Isaac Lab [20]", "Gait simulation and failure injection", "BSD-3-Clause; check version licence", "GPU access to confirm (Q6)"],
    ],
    [2700, 2700, 2831, 1600],
    size=9,
)
H("Assistance disclosure")
P("Claude Code (an AI assistant) was used to restructure and format this document into the course template from the team’s v1.2 proposal, including drafting the hypothesis, candidate-contribution, "
  "method and lecturer-question wording. Sources, numbers and claims remain the team’s responsibility to verify. The full 29-page v1.2 text is retained as SCUTTLE_proposal_v1.2_full.docx.")

# ==========================================================================
# APPENDICES
# ==========================================================================
banner("SUPPORTING DETAIL — OUTSIDE THE MAIN-PAGE TARGET", "Appendices")
H("A  Design targets and acceptance criteria")
table(
    ["Measure", "Target", "How it is measured"],
    [
        ["Detection quality", "mAP@0.5 ≥ 0.60, recall ≥ 0.65 at 0.5 confidence", "Held-out images from our own camera"],
        ["End-to-end rate", "≥ 8 Hz, ≤ 140 ms glass-to-decision", "Timestamped frame log on the Pi 5"],
        ["Ground localisation", "≤ 5 cm at 0.5 m, ≤ 12 cm at 1.0 m", "20 tape-measured points per distance"],
        ["Pick-up success", "≥ 75 % rigid litter, ≥ 50 % film and paper", "20 trials per class, three surfaces"],
        ["Environment shift", "Recall drop ≤ 10 points on grass (unseen surface)", "300-image grass test set; zero-shot vs adapted"],
        ["Degraded walking", "1 m + 90° pivot with 1 or 2 legs disabled, no fall, drift ≤ 10 cm", "Overhead camera + floor markers; 10 trials per condition"],
        ["Autonomy", "≥ 7 of 10 arena runs without intervention", "3 × 3 m marked arena"],
        ["Runtime", "≥ 60 min of mixed walking, one charge", "Current log + stopwatch"],
        ["Safety", "0 uncontrolled contacts, 0 battery incidents", "Run log and checklist"],
    ],
    [2300, 4100, 3431],
    size=9,
    space_after=False,
    keep=True,
)
P("**Table A1** Acceptance criteria — targets we commit to testing, not results.", "Caption")
table(
    ["Parameter", "Value", "Note"],
    [
        ["Body / mass", "300 × 220 × 90 mm; 3.2 kg with battery", "Printed PETG shell over an aluminium spine; weighed in week 9"],
        ["Legs", "6 × 2 DOF = 12 joints; reach 130 mm", "Hip yaw + leg lift; tripod gait, 50 mm stride"],
        ["Speed", "0.12 m/s nominal, 0.2 m/s maximum", "Design target"],
        ["Actuators", "12 home-made servos: 4008 BLDC + printed 20:1 cycloidal + AS5600", "2.0 N·m continuous per joint"],
        ["Camera / compute", "ESP32-CAM OV2640, 640×480; Pi 5 + ESP32-S3 + 6 leg controllers", "Vision on the Pi, timing on the microcontrollers"],
        ["Gait policy", "MLP 2 × 128 at 50 Hz on the Pi; 100 Hz servo loop on the S3", "Isaac Lab PPO, leg mask input, ONNX runtime"],
        ["Power", "4S Li-ion 5 Ah (74 Wh)", "≈ 36 W average, ≈ 1.2 h realistic"],
    ],
    [2000, 4300, 3531],
    size=9,
    space_after=False,
    keep=True,
)
P("**Table A2** Design targets — budgets to be confirmed by measurement.", "Caption")

H("B  Actuator trade study")
P("The torque at the hip decides the mechanics: with three legs in stance each carries a third of the weight, so τ ≈ (m·g/3)·L·k with k ≈ 1.8 for walking dynamics. At m = 3.2 kg and L = 0.13 m this gives "
  "≈ 1.36 N·m static and ≈ 2.45 N·m peak, hence a requirement of about 2 N·m continuous and 3.5 N·m peak. The printed 20:1 cycloidal drive fits; twelve NEMA 17 steppers would weigh 3.3 kg before the robot exists, "
  "so a brushless gimbal motor with field-oriented control is chosen, with a stepper fallback.", size=10)
table(
    ["Drive (Sweep Dynamics [9])", "Ratio", "Mass", "Backlash", "Efficiency", "Rated torque"],
    [
        ["4:1 micro planetary", "4:1", "45 g", "±35 arcmin", "93.0 %", "1–2 N·m"],
        ["26:1 micro harmonic", "26:1", "45 g", "±10.5 arcmin", "73.5 %", "3–4 N·m"],
        ["**20:1 micro cycloidal (chosen)**", "20:1", "55 g", "±28 arcmin", "91.0 %", "4–5 N·m"],
        ["26:1 high-torque cycloidal", "26:1", "150 g", "±15.5 arcmin", "91.5 %", "6–7 N·m"],
        ["27:1 printed helical (our estimate)", "27:1", "70 g", "≈ ±70 arcmin", "≈ 88 %", "≈ 2 N·m"],
    ],
    [3300, 900, 1000, 1700, 1400, 1531],
    size=9,
    space_after=False,
    keep=True,
)
P("**Table B1** Vendor specifications; the helical row is our own estimate, not a Sweep product. The 8:1 lotus is omitted because its figures are not published.", "Caption")
table(
    ["Option (20:1 cycloidal, 55 g)", "Motor mass", "Joint torque", "Per joint", "12 joints"],
    [
        ["NEMA 17 42-40 stepper", "280 g", "7.3 N·m theoretical, 4.5 N·m drive limit", "335 g", "4.0 kg"],
        ["NEMA 17 42-34 stepper", "220 g", "4.0 N·m", "275 g", "3.3 kg"],
        ["**4008 BLDC + SimpleFOC (chosen)**", "80 g", "2.0 N·m cont. / 3.6 N·m peak", "145 g", "1.7 kg"],
    ],
    [3200, 1200, 3231, 1100, 1100],
    size=9,
    space_after=False,
    keep=True,
)
P("**Table B2** Actuator options at a fixed reduction.", "Caption")
figure("fig04_torque.png", 16, "**Figure B1** Required joint torque against leg extension for two body masses, with the actuator ceilings; and the same choice expressed as mass.")

H("C  System architecture and frame path")
figure("fig05_pipeline.png", 15.5, "**Figure 1** The frame path and its latency budget (a design budget, not a measurement; each stage is replaced by a measured number in the final report).")
figure("fig02_architecture.png", 14.5, "**Figure C1** Processing and power architecture. The camera is a sensor on the network; the Pi decides, the microcontrollers move.")
table(
    ["Signal", "From → to", "Notes"],
    [
        ["MJPEG stream", "ESP32-CAM → Pi (Wi-Fi)", "HTTP, 640×480, ≈ 10–15 fps"],
        ["Command / telemetry frame", "Pi ↔ ESP32-S3 (UART)", "921,600 baud, CRC-16, 20 Hz; 500 ms watchdog"],
        ["Joint bus", "ESP32-S3 ↔ 6 leg controllers", "CAN 1 Mbit/s; command 100 Hz, status 50 Hz"],
        ["Motor phases, encoders", "Leg ESP32 → 2 × SimpleFOC Mini; 2 × AS5600", "25 kHz PWM; one I²C bus per encoder"],
        ["IMU, display", "Pi I²C1", "MPU-6050 at 0x68; OLED at 0x3C"],
    ],
    [2600, 3700, 3531],
    size=9,
    space_after=False,
    keep=True,
)
P("**Table C1** Interface summary; the full pin map and frame format are in the v1.2 document.", "Caption")

H("D  Budget")
rows = [[n, ql, f"{u}", f"{q * u}", note] for n, ql, q, u, note in BUDGET]
rows.append(["Subtotal", "", "", f"{SUBTOTAL}", ""])
rows.append(["Contingency (10 %: camera upgrade, spares)", "", "", f"{CONTINGENCY}", ""])
rows.append(["Total, excluding the Raspberry Pi 5", "", "", f"{TOTAL}", ""])
table(
    ["Item", "Qty", "Unit USD", "Total USD", "Note"],
    rows,
    [3700, 700, 1000, 1100, 3331],
    size=8.5,
    align_right=(2, 3),
    bold_last=True,
    space_after=False,
    keep=True,
)
P("**Table D1** Budget, October 2026 order-of-magnitude prices before shipping. Joints and their electronics are ≈ 49 % of the total.", "Caption")

_zoom = doc.settings.element.find(qn("w:zoom"))
if _zoom is not None:
    _zoom.set(qn("w:percent"), "100")
doc.core_properties.title = "SCUTTLE: vision-guided litter pick-up on a low-cost legged robot"
doc.core_properties.subject = "Computer Vision project proposal"
doc.core_properties.author = ""
doc.save(OUT)
print("saved", OUT, "budget", SUBTOTAL, CONTINGENCY, TOTAL)

if os.environ.get("NO_PDF") != "1":
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", HERE, OUT],
                   check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
