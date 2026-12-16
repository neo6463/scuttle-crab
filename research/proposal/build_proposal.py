#!/usr/bin/env python3
"""Build the SCUTTLE proposal as a .docx (and convert to PDF with LibreOffice)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")

NAVY = RGBColor(0x14, 0x26, 0x3B)
TEAL = RGBColor(0x12, 0x86, 0x7E)
GREY = RGBColor(0x6B, 0x75, 0x7F)
INK = RGBColor(0x1F, 0x2A, 0x36)
FONT = "Arial"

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
]
SUBTOTAL = sum(q * u for _, _, q, u, _ in BUDGET)
CONTINGENCY = round(SUBTOTAL * 0.10)
TOTAL = SUBTOTAL + CONTINGENCY
JOINT_ELEC = sum(q * u for name, _, q, u, _ in BUDGET[:5])

# --------------------------------------------------------------------------
# low-level helpers
# --------------------------------------------------------------------------

def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def cell_margins(cell, top=60, bottom=60, left=90, right=90):
    tcPr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for tag, val in (("top", top), ("bottom", bottom), ("start", left), ("end", right)):
        el = OxmlElement(f"w:{tag}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tcPr.append(mar)


def set_repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    trPr.append(el)


def cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:cantSplit")
    el.set(qn("w:val"), "true")
    trPr.append(el)


def no_borders(table):
    tbl = table._tbl
    tblPr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "nil")
        borders.append(el)
    tblPr.append(borders)


def thin_borders(table, color="D5DCE3"):
    tbl = table._tbl
    tblPr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        borders.append(el)
    tblPr.append(borders)


def add_page_number(paragraph):
    run = paragraph.add_run()
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    run._r.addnext(fld)
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "1"
    r.append(t)
    fld.append(r)


def set_cell_text(cell, text, bold=False, size=8.6, color=INK, align=None):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    if align:
        p.alignment = align
    parts = text.split("\n")
    for i, part in enumerate(parts):
        if i:
            p.add_run().add_break()
        r = p.add_run(part)
        r.bold = bold
        r.font.size = Pt(size)
        r.font.name = FONT
        r.font.color.rgb = color


# --------------------------------------------------------------------------
# block renderer
# --------------------------------------------------------------------------

class Builder:
    def __init__(self):
        self.doc = Document()
        self._setup()

    def _setup(self):
        d = self.doc
        s = d.sections[0]
        s.page_width = Cm(21.0)
        s.page_height = Cm(29.7)
        s.left_margin = Cm(2.2)
        s.right_margin = Cm(2.2)
        s.top_margin = Cm(2.0)
        s.bottom_margin = Cm(1.9)

        st = d.styles["Normal"]
        st.font.name = FONT
        st.font.size = Pt(10.5)
        st.font.color.rgb = INK
        st.paragraph_format.space_after = Pt(6)
        st.paragraph_format.line_spacing = 1.18
        rpr = st.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
            rpr.append(rf)
        for a in ("w:ascii", "w:hAnsi", "w:cs"):
            rf.set(qn(a), FONT)

        # footer with page number
        footer = s.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        run = footer.add_run("SCUTTLE · project proposal · ")
        run.font.size = Pt(8)
        run.font.color.rgb = GREY
        run.font.name = FONT
        add_page_number(footer)
        for r in footer.runs:
            r.font.size = Pt(8)
            r.font.color.rgb = GREY
            r.font.name = FONT

    # -- text blocks -------------------------------------------------------
    def h1(self, text, number=None):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(16)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        if number:
            r = p.add_run(f"{number}  ")
            r.font.size = Pt(15)
            r.font.bold = True
            r.font.color.rgb = TEAL
            r.font.name = FONT
        r = p.add_run(text)
        r.font.size = Pt(15)
        r.font.bold = True
        r.font.color.rgb = NAVY
        r.font.name = FONT
        # rule under heading
        pPr = p._p.get_or_add_pPr()
        pbdr = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "6")
        bottom.set(qn("w:space"), "3")
        bottom.set(qn("w:color"), "D5DCE3")
        pbdr.append(bottom)
        pPr.append(pbdr)

    def h2(self, text):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(11)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.font.size = Pt(11.5)
        r.font.bold = True
        r.font.color.rgb = TEAL
        r.font.name = FONT

    def h3(self, text):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.font.size = Pt(10.5)
        r.font.bold = True
        r.font.color.rgb = NAVY
        r.font.name = FONT

    def p(self, text, size=10.5, italic=False, color=None, space_after=6,
          align=WD_ALIGN_PARAGRAPH.JUSTIFY):
        par = self.doc.add_paragraph()
        par.alignment = align
        par.paragraph_format.space_after = Pt(space_after)
        # bold between ** **
        chunks = text.split("**")
        for i, chunk in enumerate(chunks):
            if not chunk:
                continue
            r = par.add_run(chunk)
            r.font.size = Pt(size)
            r.font.name = FONT
            r.italic = italic
            r.bold = (i % 2 == 1)
            r.font.color.rgb = color or INK
        return par

    def bullets(self, items, size=10.5):
        for it in items:
            par = self.doc.add_paragraph(style="List Bullet")
            par.paragraph_format.space_after = Pt(2)
            par.paragraph_format.left_indent = Cm(0.6)
            par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            chunks = it.split("**")
            for i, chunk in enumerate(chunks):
                if not chunk:
                    continue
                r = par.add_run(chunk)
                r.font.size = Pt(size)
                r.font.name = FONT
                r.bold = (i % 2 == 1)

    def numbered(self, items, size=10.5):
        for i, it in enumerate(items, 1):
            par = self.doc.add_paragraph()
            par.paragraph_format.space_after = Pt(2)
            par.paragraph_format.left_indent = Cm(0.85)
            par.paragraph_format.first_line_indent = Cm(-0.55)
            par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            r = par.add_run(f"{i}.  ")
            r.font.size = Pt(size)
            r.bold = True
            r.font.color.rgb = TEAL
            chunks = it.split("**")
            for j, chunk in enumerate(chunks):
                if not chunk:
                    continue
                rr = par.add_run(chunk)
                rr.font.size = Pt(size)
                rr.font.name = FONT
                rr.bold = (j % 2 == 1)

    def fig(self, name, caption, width_cm=16.0):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(os.path.join(FIG, name), width=Cm(width_cm))
        self.caption(caption)

    def caption(self, text):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(10)
        r = p.add_run(text)
        r.font.size = Pt(8.4)
        r.italic = True
        r.font.color.rgb = GREY
        r.font.name = FONT

    def table(self, headers, rows, caption=None, widths=None, size=8.6,
              header_fill="14263B", zebra=True, align_right=(), bold_last=False):
        if caption:
            p = self.doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(caption)
            r.font.size = Pt(8.4)
            r.italic = True
            r.font.color.rgb = GREY
            r.font.name = FONT

        ncols = len(headers) if headers else len(rows[0])
        t = self.doc.add_table(rows=1 if headers else 0, cols=ncols)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        thin_borders(t)
        if headers:
            hdr = t.rows[0]
            set_repeat_header(hdr)
            cant_split(hdr)
            for i, h in enumerate(headers):
                c = hdr.cells[i]
                set_cell_text(c, h, bold=True, size=size, color=RGBColor(0xFF, 0xFF, 0xFF))
                shade(c, header_fill)
                cell_margins(c)
        for ri, row in enumerate(rows):
            new = t.add_row()
            cant_split(new)
            cells = new.cells
            for ci, val in enumerate(row):
                set_cell_text(cells[ci], str(val), size=size,
                              align=WD_ALIGN_PARAGRAPH.RIGHT if ci in align_right else None)
                cell_margins(cells[ci])
                if zebra and ri % 2 == 1:
                    shade(cells[ci], "F4F7F9")
                if bold_last and ri == len(rows) - 1:
                    for r in cells[ci].paragraphs[0].runs:
                        r.bold = True
        if len(rows) <= 9:  # short tables move as one block instead of stranding a row
            for row in t.rows[:-1]:
                for c in row.cells:
                    for par in c.paragraphs:
                        par.paragraph_format.keep_with_next = True
        if widths:
            for row in t.rows:
                for ci, w in enumerate(widths):
                    row.cells[ci].width = Cm(w)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)
        return t

    def callout(self, title, text, fill="F2F7F6", bar="12867E"):
        t = self.doc.add_table(rows=1, cols=1)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        no_borders(t)
        c = t.rows[0].cells[0]
        c.width = Cm(16.6)
        shade(c, fill)
        cell_margins(c, 110, 110, 150, 150)
        c.text = ""
        p = c.paragraphs[0]
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(title)
        r.bold = True
        r.font.size = Pt(9.4)
        r.font.color.rgb = RGBColor.from_string(bar)
        r.font.name = FONT
        p2 = c.add_paragraph()
        p2.paragraph_format.space_after = Pt(0)
        p2.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for i, chunk in enumerate(text.split("**")):
            if not chunk:
                continue
            rr = p2.add_run(chunk)
            rr.font.size = Pt(9.2)
            rr.font.name = FONT
            rr.bold = (i % 2 == 1)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    def pagebreak(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def toc(self, entries, pages):
        for number, title in entries:
            label = f"{number}  {title}" if number else title
            p = self.doc.add_paragraph()
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(16.6), WD_TAB_ALIGNMENT.RIGHT,
                                                      WD_TAB_LEADER.DOTS)
            r = p.add_run(label)
            r.font.size = Pt(10)
            r.font.name = FONT
            r.font.color.rgb = NAVY if number is None else INK
            r.bold = number is None
            r = p.add_run(f"\t{pages.get(heading_key(number, title), '')}")
            r.font.size = Pt(10)
            r.font.name = FONT
            r.font.color.rgb = GREY

    def refs(self, items):
        for text in items:
            p = self.doc.add_paragraph()
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.left_indent = Cm(0.7)
            p.paragraph_format.first_line_indent = Cm(-0.7)
            rr = p.add_run(text)
            rr.font.size = Pt(8.8)
            rr.font.name = FONT

    def spacer(self, pt=4):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_after = Pt(pt)
        p.paragraph_format.space_before = Pt(0)

    def render(self, blocks):
        for b in blocks:
            kind = b[0]
            if kind == "h1":
                self.h1(b[1], b[2] if len(b) > 2 else None)
            elif kind == "h2":
                self.h2(b[1])
            elif kind == "h3":
                self.h3(b[1])
            elif kind == "p":
                self.p(b[1])
            elif kind == "bullets":
                self.bullets(b[1])
            elif kind == "numbered":
                self.numbered(b[1])
            elif kind == "fig":
                self.fig(b[1], b[2], b[3] if len(b) > 3 else 16.0)
            elif kind == "table":
                self.table(b[1], b[2], b[3] if len(b) > 3 else None,
                           b[4] if len(b) > 4 else None,
                           b[5] if len(b) > 5 else 8.6,
                           **(b[6] if len(b) > 6 else {}))
            elif kind == "toc":
                self.toc(b[1], b[2])
            elif kind == "refs":
                self.refs(b[1])
            elif kind == "callout":
                self.callout(b[1], b[2])
            elif kind == "pagebreak":
                self.pagebreak()
            elif kind == "spacer":
                self.spacer(b[1] if len(b) > 1 else 4)
            else:
                raise ValueError(kind)


# --------------------------------------------------------------------------
# cover
# --------------------------------------------------------------------------
def cover(b: Builder):
    d = b.doc
    p = d.add_paragraph()
    p.paragraph_format.space_before = Pt(30)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run("COMPUTER VISION  ·  PROJECT PROPOSAL")
    r.font.size = Pt(8.6)
    r.font.bold = True
    r.font.color.rgb = TEAL
    r.font.name = FONT

    p = d.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run("SCUTTLE")
    r.font.size = Pt(44)
    r.font.bold = True
    r.font.color.rgb = NAVY
    r.font.name = FONT

    p = d.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(14)
    r = p.add_run("A vision-guided crab robot that finds litter and picks it up")
    r.font.size = Pt(14)
    r.font.color.rgb = INK
    r.font.name = FONT

    p = d.add_paragraph()
    p.paragraph_format.space_after = Pt(10)
    p.add_run().add_picture(os.path.join(FIG, "fig01_robot.png"), width=Cm(16.4))

    b.table(
        None,
        [["Course", "Computer Vision"],
         ["Deliverable", "Project proposal (v1.2)"],
         ["Team", "‹names and student IDs — fill in before submission›"],
         ["Date", "28 October 2026"],
         ["Budget", f"≈ {TOTAL} USD including 10 % contingency, excluding the Raspberry Pi 5 "
                    "already owned"],
         ["Duration", "14 weeks"]],
        widths=[3.4, 12.8], zebra=True, size=9.0)
    b.pagebreak()


# --------------------------------------------------------------------------
# content
# --------------------------------------------------------------------------
def heading_key(number, title):
    return " ".join(f"{number or ''} {title}".split())


def content(b: Builder, pages):
    B = []
    A = B.append

    # ---------------- contents ----------------
    A(("h1", "Contents", None))
    A(("toc",))  # filled in from the h1 blocks once the whole document is assembled
    A(("p", "Figures are numbered in reading order; every quantitative claim is tagged as a "
            "vendor specification, a design target, or a calculation. Nothing in this document "
            "is presented as a measured result of our own — that is what the final report adds."))
    A(("pagebreak",))

    # ---------------- 0 summary ----------------
    A(("h1", "Executive summary", "0"))
    A(("p", "Litter is small, scattered and boring to collect, which is exactly the kind of task a "
            "small autonomous robot should take over. SCUTTLE is a 3.2 kg, six-legged robot with a "
            "crab-like stance that carries a camera, recognises litter on the ground, walks to it "
            "and scoops it into an on-board bin. The robot is built from parts we can print, "
            "buy cheaply, or already own: a Raspberry Pi 5 runs the detector, an ESP32-CAM supplies "
            "the image stream, a 1.3-inch OLED draws the face, and twelve home-made servos move the "
            "legs — each one an inexpensive Chinese gimbal motor, a 3D-printed Sweep Dynamics "
            "cycloidal drive and a magnetic encoder under closed-loop control. The frame is printed "
            "too."))
    A(("p", "The project is deliberately split along one line: **the Pi decides, the microcontroller "
            "moves**. The Pi 5 owns perception, target selection and the behaviour state machine; an "
            "ESP32-S3 owns the 100 Hz gait loop and hands joint targets to six small leg controllers "
            "that close the motor loops, so a late video frame can delay a decision but can never "
            "stall a leg. The Pi and the ESP32-S3 talk over a CRC-framed UART link with a 500 ms "
            "watchdog; the ESP32-S3 and the leg controllers share a CAN bus."))
    A(("p", "Three questions drive the work, and each has a measurable answer:"))
    A(("numbered", [
        "**Can a 9 USD, 2 MP Wi-Fi camera on a moving robot find litter reliably?** Measured by mAP@0.5 "
        "on a 300-image test set captured with the same camera, on the same surfaces, in the same "
        "two lighting conditions the robot will meet.",
        "**Can a monocular image place a piece of litter on the ground accurately enough to walk to "
        "it?** Measured in centimetres against tape-measured ground truth at 0.3–1.5 m.",
        "**Does the whole loop close?** Measured as the fraction of litter items successfully "
        "deposited in the bin, over repeated trials, without a human touching the robot.",
    ]))
    A(("p", "The mechanical answer is a trade study, not a preference. Sweep Dynamics publishes "
            "backlash, efficiency and rated torque for four of its printable reductions (planetary, "
            "cycloidal, high-torque cycloidal, harmonic). Combined with the torque a 3.2 kg hexapod "
            "actually needs at 130 mm of leg reach, the data selects the 20:1 micro cycloidal drive "
            "and rules out the NEMA 17 stepper that would otherwise be the obvious choice: twelve of "
            "them weigh 3.3 kg before the robot exists. Helical trains, which the team discussed "
            "alongside Sweep’s catalogue, are treated as a printed control experiment: Sweep does "
            "not sell a helical file."))
    A(("fig", "fig12_storyboard.png",
       "Figure 0.1  The behaviour the project has to make work: detect, approach, scoop, deposit. "
       "Each panel is a state in the behaviour machine of Section 7.", 16.2))

    A(("h2", "What success looks like"))
    A(("table",
       ["Measure", "Target", "How it is measured"],
       [["Detection quality", "mAP@0.5 ≥ 0.60, recall ≥ 0.65 at 0.5 confidence",
         "300 held-out images from our own camera"],
        ["End-to-end rate", "≥ 8 Hz, ≤ 140 ms glass-to-decision",
         "Timestamped frame log on the Pi 5"],
        ["Ground localisation", "≤ 5 cm at 0.5 m, ≤ 12 cm at 1.0 m",
         "20 tape-measured points per distance"],
        ["Pick-up success", "≥ 75 % rigid litter, ≥ 50 % film and paper",
         "20 trials per class, three surfaces"],
        ["Autonomy", "≥ 7 of 10 arena runs without intervention", "3 × 3 m marked arena"],
        ["Runtime", "≥ 60 min of mixed walking, one charge", "Current log + stopwatch"],
        ["Safety", "0 uncontrolled contacts, 0 battery incidents", "Run log and checklist"]],
       "Table 0.1  Acceptance criteria. These are targets we commit to testing, not results.",
       [4.0, 6.2, 6.4]))

    # ---------------- 1 introduction ----------------
    A(("h1", "Introduction", "1"))
    A(("h2", "1.1  The problem"))
    A(("p", "Campus grounds, parks and pavements accumulate small litter — bottles, cans, wrappers, "
            "cups, cigarette packs — that is too small for a street sweeper and too scattered for a "
            "person with a grabber to clear efficiently. The items are visually varied, partly "
            "occluded, often wet, and lie on surfaces that range from uniform paving to grass. That "
            "combination is a genuine computer-vision problem, not a toy one: small objects, weak "
            "texture, strong lighting variation, and a camera that is moving while it looks."))
    A(("p", "A robot that collects this litter has to answer three questions in sequence. Where is "
            "the litter in the image? Where is that image location on the ground, relative to me? "
            "And what sequence of body motions puts my collector on top of it? The first is "
            "detection, the second is geometry, the third is control. This proposal is mostly about "
            "the first two, because they are the parts a computer-vision course is for, and the "
            "third is deliberately kept as simple as the mechanics allow."))

    A(("h2", "1.2  Why a crab"))
    A(("p", "A crab is a good shape for this job for unglamorous reasons. The body is wide and low, "
            "so the camera sits close to the ground where small objects are largest in the image and "
            "the ground-plane assumption holds. Six legs give a statically stable tripod gait, so the "
            "robot never has to balance dynamically while it is concentrating on a detection. And the "
            "legs splay sideways, which means the collector can reach the ground in front of the body "
            "without the body having to climb over the litter."))
    A(("p", "The shape is also a constraint we accept: a crab is slow, and ours will be. The design "
            "target is 0.12 m/s, roughly 7 m per minute. For a robot that stops every two metres to "
            "pick something up, that is not the bottleneck."))

    A(("h2", "1.3  Objectives"))
    A(("numbered", [
        "**O1 — Detect.** Build a litter detector that runs on the Raspberry Pi 5 at 8 Hz or better "
        "on images from the robot's own camera, and quantify how much accuracy is lost relative to "
        "a full-resolution offline model.",
        "**O2 — Localise.** Turn a detected box into a ground-plane position in the robot frame, "
        "using a calibrated camera and a homography, and measure the error in centimetres rather "
        "than describing it as “good enough”.",
        "**O3 — Act.** Close the loop: walk to the target, align the collector, scoop, confirm the "
        "item is in the bin.",
        "**O4 — Behave.** Ship two modes behind one interface: a litter mode that runs the loop "
        "above, and a pet mode that reacts to people with classical vision and no neural network.",
        "**O5 — Measure.** Produce a report whose every claim is backed by a number produced by a "
        "script in the repository, including the negative results.",
    ]))

    A(("h2", "1.4  Scope"))
    A(("p", "**In scope:** one robot, indoor and level outdoor surfaces (paving, tile, short grass), "
            "litter classes listed in Section 6.1, supervised operation, two behaviour modes, a "
            "documented dataset and a reproducible evaluation."))
    A(("p", "**Out of scope, deliberately:** stairs and rough terrain; autonomous navigation over "
            "long distances or mapping; picking up liquids, broken glass or sharp metal; operation "
            "in rain; manipulation more general than scooping. Each of these would double the project "
            "and none of them is needed to demonstrate the vision system working."))

    # ---------------- 2 related work ----------------
    A(("h1", "Background and related work", "2"))
    A(("h2", "2.1  Litter detection"))
    A(("p", "Litter detection has a small but useful literature and two datasets that matter to us. "
            "**TACO** [1] contains 1,500 images and 4,784 annotated instances across 60 categories, "
            "photographed in the wild — woods, roads, beaches — and is the standard near-ground "
            "litter benchmark. **UAVVaste** [2] contains 772 aerial images with 3,716 annotations and "
            "was built because TACO's objects are large and near; its authors also benchmarked "
            "on-board detection on embedded hardware, which is the same constraint we face."))
    A(("p", "Both are useful for pre-training and neither is sufficient. TACO's images come from "
            "arbitrary cameras at arbitrary distances; ours will come from one fixed-focus 2 MP "
            "sensor 22 cm above the ground. Published work on litter detection reports that domain "
            "shift between datasets is the dominant failure mode [2, 3], which is why Section 6.2 "
            "commits to a custom capture set rather than promising that a public dataset will "
            "transfer."))

    A(("h2", "2.2  Robots that collect litter"))
    A(("p", "Beach-cleaning machines such as BeBot [4] and the earlier BeachBot drawing robot [5] "
            "demonstrate the application but are large, expensive and not vision-limited in the way "
            "ours is — they sieve sand rather than identify objects. On the research side, UAV-based "
            "litter mapping [2] closes the detection half of the problem and explicitly leaves "
            "collection to a second agent. We are not aware of a cheap, open, legged litter "
            "collector, which is part of the appeal: the contribution is an end-to-end system small "
            "enough to build in a semester."))

    A(("h2", "2.3  Small legged platforms we can learn from"))
    A(("p", "Four open projects inform the mechanics and the software split. **ZeroBug** [6] is an "
            "18-servo hexapod with a Raspberry Pi Zero for the front end and an STM32 for "
            "kinematics — the same division of labour we adopt, with hobby servos instead of printed "
            "drives. **ggldnl/Hexapod** [7] documents the Pi-to-Servo2040 protocol in detail and is "
            "the closest reference for our UART framing and watchdog behaviour. **Arachne-18** [8] "
            "is a 2.35 kg, 18-DOF hexapod on 12 V bus servos, which gives a useful sanity check on "
            "mass and torque: its joints are rated around 3 N·m and it walks at a comparable scale to "
            "what we are proposing. Closest of all is **Jumper** [19], the open crab whose files we "
            "already have: a 22-DoF crab (four 3-DoF walking legs and two 5-DoF claw arms), "
            "400 × 400 × 200 mm, 1.8–2.8 kg, with a 5 MP camera and two "
            "round expression displays. It is the silhouette we start from, not the electronics we "
            "copy — Jumper’s joints are proprietary tactile servos and its computer is an RK3576, "
            "neither of which is in our kit."))
    A(("p", "None of them uses printed Sweep Dynamics reductions, which is where our mechanical "
            "contribution sits."))

    A(("h2", "2.4  Printed reduction drives"))
    A(("p", "Sweep Dynamics [9] sells printable drive designs with published specifications — "
            "reduction ratio, mass, backlash, efficiency and rated torque — which is unusual and "
            "makes a real trade study possible instead of a guess. The catalogue that matches what "
            "the team discussed (planetary, cycloidal, helical) is: a 4:1 micro planetary, an 8:1 "
            "micro lotus, a 20:1 micro cycloidal, a 26:1 high-torque cycloidal, and a 26:1 micro "
            "harmonic. Sweep does **not** currently sell a helical gearbox; helical is the "
            "three-stage printed train we can generate ourselves in CAD and print as a control. "
            "Section 4.2 uses the vendor numbers directly; for the 8:1 lotus we could not find "
            "published backlash or torque figures, so it is judged on ratio alone. Sweep also sells "
            "a metal drive, the 25:1 Cricket Drive MK II (listed at 80 g and 11–12 N·m, from "
            "49.95 USD), which is the upgrade path if printed discs wear, but it is not a printed "
            "part and twelve of them would cost 600 USD. Their designs are aimed at desktop arms: "
            "NEMA 17 input, 42 mm or 62 mm frame, 1–7 N·m output. The files are digital (STEP/STL), "
            "about 15 USD each, licensed for personal use; we print the gears and buy bearings plus "
            "motors. The question we answer in Section 4.3 is whether that torque class fits a "
            "walking robot, and the answer turns out to depend more on mass than on torque."))

    A(("h2", "2.5  What is missing"))
    A(("p", "The gap this project fills is small but real: a legged platform whose perception stack "
            "is evaluated on its own camera, whose actuator choice is justified against measured "
            "torque requirements, and whose behaviour — including the “pet” mode — is documented "
            "well enough that another team can rebuild it. We are not claiming a new detector or a "
            "new gearbox; we are claiming a complete, measured system."))

    # ---------------- 3 system overview ----------------
    A(("h1", "System overview", "3"))
    A(("p", "SCUTTLE is a wide, low hexapod. Six legs, two degrees of freedom each: a hip that swings "
            "the leg fore-and-aft and a second joint that lifts it. That is enough for a crab-style "
            "gait and it avoids the third joint, the inverse kinematics and the cost that a proper "
            "insect leg would need. The front of the body carries the camera, the collector and the "
            "bin; the top carries a 1.3-inch OLED that gives the robot a face."))
    A(("fig", "fig01_robot.png",
       "Figure 3.1  Layout. The camera sits 22 cm above the ground and looks 26° down, which puts the "
       "usable pick-up band between about 0.25 m and 1.0 m in front of the robot. The bin sits over "
       "the rear legs to keep the centre of mass between the tripods.", 16.4))

    A(("table",
       ["Parameter", "Value", "Note"],
       [["Body", "300 × 220 × 90 mm", "printed PETG shell over an aluminium spine"],
        ["Mass", "3.2 kg with battery", "itemised in Table 4.3; weighed in week 9"],
        ["Legs", "6 × 2 DOF = 12 joints", "hip yaw + leg lift"],
        ["Reach", "130 mm nominal, 60–170 mm range", "hip to foot"],
        ["Standing clearance", "130 mm", "body underside to ground"],
        ["Speed", "0.12 m/s nominal, 0.2 m/s maximum", "tripod gait, 50 mm stride"],
        ["Actuators", "12 home-made servos: 4008 BLDC + printed 20:1 cycloidal + AS5600",
         "2.0 N·m continuous per joint"],
        ["Collector", "scoop + 1.0 L bin", "one servo each"],
        ["Camera", "ESP32-CAM, OV2640, 640×480 JPEG", "10–15 fps over Wi-Fi; UXGA stills for the dataset"],
        ["Face", "1.3″ OLED, 128 × 64 (SH1106/SSD1306)", "I²C, pixel emotions, team choice"],
        ["Compute", "Raspberry Pi 5 + ESP32-S3 + 6 leg controllers",
         "vision on the Pi, timing on the microcontrollers"],
        ["Power", "4S Li-ion 5 Ah (74 Wh)", "≈ 36 W average, ≈ 1.2 h realistic"],
        ["Cost", f"≈ {TOTAL} USD", "incl. 10 % contingency, excluding the Pi 5 we already have"]],
       "Table 3.1  Design targets. Mass, speed and runtime are budgets to be confirmed by "
       "measurement, not measured values.", [4.0, 6.2, 6.4]))

    A(("fig", "fig02_architecture.png",
       "Figure 3.2  Processing and power architecture. The camera is a sensor on the network, not a "
       "peripheral of the Pi: the ESP32-CAM serves MJPEG over Wi-Fi and the Pi consumes it. This "
       "keeps the camera where it can see the ground and the compute where it has a heatsink.", 16.4))

    A(("h2", "3.1  Why the compute is split into three tiers"))
    A(("p", "The ESP32-CAM cannot drive the legs and stream video at the same time. Its camera "
            "occupies most of the usable GPIO — the SD card and the camera share pins, and the "
            "remaining pins are few, shared with the flash, or reserved for the UART — and its cores "
            "are already busy encoding JPEG and running Wi-Fi. A single ESP32-S3 cannot do it either: "
            "twelve brushless joints need 36 PWM outputs and twelve encoder reads, and the S3 has "
            "about twenty PWM channels and two I²C buses. So the motion side is split once more."))
    A(("p", "An **ESP32-S3** (9 USD) runs the gait, the leg geometry and the safety logic at 100 Hz. "
            "Six **leg controllers** — one classic ESP32 per leg, each with two SimpleFOC Mini drivers "
            "and two AS5600 encoders on its two I²C buses — close the motor loops at 1 kHz or more "
            "and listen on a CAN bus. A leg controller with its two motors, drives and encoders is "
            "exactly the team's “home-made servo”, packaged two joints at a time; it is also the "
            "unit we swap when a leg fails. The split also means the robot can be driven from a bench script while the vision stack is "
            "still being written, which is the difference between two parallel workstreams and one "
            "serial one."))

    A(("callout", "What we changed from the original plan",
            "The first sketch put the camera, the display and the servos on one ESP32-CAM and the "
            "model on the Pi. Four facts moved us: the ESP32-CAM has almost no free GPIO once the "
            "camera and SD card are in use; its measured frame rate at 640×480 is about 14 fps over "
            "HTTP, not 30; the OV2640 has no native 1080p mode (Section 5.1); and twelve brushless "
            "joints need more PWM channels than any single ESP32 has. The camera stays, the motion "
            "side gets its own microcontrollers, and the resolution claim is dropped."))

    # ---------------- 4 mechanical ----------------
    A(("h1", "Mechanical design and actuation", "4"))
    A(("h2", "4.1  Requirements"))
    A(("p", "The mechanics have to carry 3.2 kg on three legs at a time, put a foot within a few "
            "millimetres of a commanded point, survive being picked up and put down, and be "
            "repairable with a hex key. The number that decides everything else is the torque at the "
            "hip when the leg is extended: with three legs in stance, each carries a third of the "
            "weight, and the moment arm is the horizontal reach."))
    A(("p", "That gives a simple, checkable rule: **τ ≈ (m·g/3)·L·k**, with k ≈ 1.8 for the dynamic "
            "factor of a walking robot accelerating and decelerating its body. At m = 3.2 kg and "
            "L = 0.13 m, τ ≈ 1.36 N·m static and ≈ 2.45 N·m at peak. The actuator therefore needs "
            "about 2 N·m continuous and 3.5 N·m peak, with margin for a heavier-than-expected build. "
            "Where the 3.2 kg comes from is itemised in Table 4.3 (Section 4.8); if the build comes "
            "out at 3.5 kg, the static requirement rises only to 1.49 N·m, still inside the "
            "continuous rating."))

    A(("h2", "4.2  Choosing the reduction: planetary, cycloidal or helical"))
    A(("p", "All three do the same job — trade speed for torque — and they fail differently. A "
            "**planetary** stage puts several planet gears between a sun and a ring; load is shared, "
            "efficiency is high, and it back-drives, but each stage only gives 3–5:1, so a useful "
            "ratio needs two or three stages and every stage adds its own backlash. A **cycloidal** "
            "drive uses an eccentric disc rolling inside a ring of pins; one stage gives 20:1 or more, "
            "many teeth are in contact at once, it tolerates shock loads, and it has few parts — at "
            "the cost of an eccentric bearing and a theoretically lower efficiency. A **helical** "
            "gear train is a spur train with angled teeth: smoother and quieter than spur, but the "
            "angle produces axial thrust, and in FDM the tooth clearance you can actually print sets "
            "the backlash."))
    A(("p", "Sweep Dynamics publishes the numbers for the printed versions, which lets us compare "
            "instead of argue (Table 4.1). The helical row is our own estimate for a three-stage "
            "printed train, not a vendor datasheet, and is marked as such everywhere it appears."))

    A(("table",
       ["Drive", "Ratio", "Mass", "Backlash", "Efficiency", "Rated torque"],
       [["4:1 micro planetary [9]", "4:1", "45 g", "±35 arcmin", "93.0 %", "1–2 N·m"],
        ["8:1 micro lotus [9]", "8:1", "n/p", "n/p", "n/p", "n/p"],
        ["26:1 micro harmonic [9]", "26:1", "45 g", "±10.5 arcmin", "73.5 %", "3–4 N·m"],
        ["20:1 micro cycloidal [9]", "20:1", "55 g", "±28 arcmin", "91.0 %", "4–5 N·m"],
        ["26:1 high-torque cycloidal [9]", "26:1", "150 g", "±15.5 arcmin", "91.5 %", "6–7 N·m"],
        ["27:1 printed helical (our est.)", "27:1", "70 g", "≈ ±70 arcmin", "≈ 88 %", "≈ 2 N·m"]],
       "Table 4.1  Vendor specifications from Sweep Dynamics [9]; n/p = not published. The helical "
       "row is our estimate for a three-stage FDM train, not a Sweep product. A later Sweep post "
       "quotes ±8.2′, 92.5 % and 7–8 N·m for an updated 26:1 drive; its 150 g mass, which is what "
       "rules it out, is unchanged. Backlash of 28 arcmin is 0.47°, or 1.1 mm at a 130 mm leg — "
       "smaller than the litter we are aiming at.",
       [5.2, 1.6, 1.5, 2.7, 2.2, 2.8]))

    A(("fig", "fig03_gearbox.png",
       "Figure 4.1  The same table as a picture (the lotus is left out because its figures are not "
       "published): backlash, rated torque and torque per kilogram. The "
       "harmonic drive wins on backlash per gram and loses badly on efficiency; the 26:1 "
       "high-torque cycloidal wins on torque and loses on mass. The 20:1 sits at the knee of both "
       "curves.", 16.4))
    A(("fig", "fig13_sweep.png",
       "Figure 4.2  How the four families actually mesh. Planetary shares load across planets; "
       "cycloidal rolls an eccentric disc on pins; helical is ordinary printed teeth with an angle; "
       "harmonic flexes a TPU cup. Only the first, second and fourth are Sweep files.", 16.4))

    A(("p", "**Why the harmonic drive is rejected.** Its ±10.5 arcmin backlash is the best in the "
            "table and its mass is the same as the 20:1 cycloidal. But 73.5 % efficiency means "
            "roughly a quarter of the electrical power becomes heat inside a printed flex spline, and "
            "the flex spline is a TPU wear item. On a robot that holds position for seconds at a time "
            "while it looks at something, that is the wrong place to lose 20 W."))
    A(("p", "**Why the 26:1 high-torque drive is rejected.** 6–7 N·m would be comfortable, but 150 g "
            "per drive is 1.8 kg for twelve before motors. It is an arm joint, not a leg joint."))
    A(("p", "**Why the 4:1 planetary is rejected for legs.** It is the most efficient drive in the "
            "table and the most back-drivable, which matters for a pet robot that should yield when "
            "pushed. But 4:1 at 1–2 N·m cannot reach our ratio without a second stage, and the "
            "second stage doubles the backlash and the part count. We keep the file as the upgrade for "
            "the scoop pivot if the hobby servo there turns out too weak."))
    A(("p", "**Why the 8:1 lotus is rejected for legs.** It sits in the medium-ratio gap the team "
            "hoped helical would fill, but Sweep does not publish its backlash or torque, and the "
            "ratio alone rules it out: at 8:1 a 4008 motor delivers only about 0.8 N·m continuous at "
            "the joint, well below the 2 N·m we need. It would work with a much larger motor, which "
            "is the mass trap again."))
    A(("p", "**Why not a printed helical train.** It is the cheapest option and the easiest to "
            "iterate on — we can print a new stage in an hour. But ±70 arcmin at the output, three "
            "stages of accumulated print tolerance, and about 2 N·m of tooth-limited torque put it "
            "below the requirement. We still print one as a control: a single helical leg is the "
            "cheapest way to prove the torque model on the bench, and it is the fallback if the "
            "cycloidal drives are late."))

    A(("h2", "4.3  Choosing the motor: the mass argument"))
    A(("p", "With the reduction fixed at 20:1, the motor is chosen by what it weighs. Table 4.2 "
            "compares the three realistic options for one joint; Figure 4.3 puts them against the "
            "torque the leg actually needs. The only bought part of each joint is the motor; gears, "
            "housings and output horns print."))
    A(("table",
       ["Option", "Motor mass", "Drive", "Joint torque", "Per joint", "12 joints"],
       [["NEMA 17 42-40 stepper", "280 g", "20:1 cycloidal, 55 g", "7.3 N·m theoretical, "
         "4.5 N·m drive limit", "335 g", "4.0 kg"],
        ["NEMA 17 42-34 stepper", "220 g", "20:1 cycloidal, 55 g", "4.0 N·m", "275 g", "3.3 kg"],
        ["4008 BLDC + SimpleFOC", "80 g", "20:1 cycloidal, 55 g", "2.0 N·m cont. / 3.6 N·m peak",
         "145 g", "1.7 kg"]],
       "Table 4.2  Actuator options at a fixed reduction. Torque is the motor's torque times the "
       "ratio times the drive efficiency; the drive's rated torque caps the result.",
       [4.6, 2.2, 3.5, 4.2, 1.9, 1.9]))
    A(("p", "The stepper route looks attractive until it is multiplied by twelve: 3.3–4.0 kg of "
            "motors alone forces a 5.5 kg robot, which raises the torque requirement, which pushes "
            "towards the 4.5 N·m drive limit, at which point the bigger 42-40 motor buys nothing "
            "because the gearbox is now the constraint. The robot becomes a machine for carrying its "
            "own actuators."))
    A(("p", "The BLDC route is a third of the mass and a third of the standing power, because a "
            "brushless gimbal motor with field-oriented control [16] holds position with far less "
            "copper loss than a stepper. Brushless motors behind one compact reduction are how "
            "modern legged robots get torque without mass [17]; our motors are much smaller, so "
            "our ratio is higher. The price is firmware: twelve SimpleFOC joints need sensor "
            "calibration and current tuning, which is the single largest schedule risk in this "
            "proposal and is handled in Section 12 with a week-6 gate and a stepper fallback."))
    A(("p", "**Checking the motor, not just the gearbox.** A brushless motor's torque constant "
            "follows from its speed constant: Kt ≈ 60 / (2π·KV) ≈ 0.095 N·m/A at 100 KV. Two "
            "newton-metres at the joint, after 20:1 and 91 % efficiency, is 0.11 N·m at the motor, "
            "or about 1.2 A; the 3.6 N·m peak needs about 2.1 A for a fraction of a second. Gimbal "
            "motors are wound for low current, so what decides whether this is sustainable is the "
            "winding resistance: at roughly 5 Ω, holding 1.2 A turns about 7 W into heat inside an "
            "80 g motor. That is why stance legs are never asked to hold peak torque for long, why "
            "we order the low-resistance variant, and why the week-6 gate logs motor temperature "
            "as well as torque."))
    A(("fig", "fig04_torque.png",
       "Figure 4.3  Left: required joint torque against leg extension for two body masses, with the "
       "three actuator ceilings. Right: the same choice expressed as mass. The BLDC point clears the "
       "3.2 kg peak with margin; the stepper clears it too, and then adds 1.6–2.3 kg of motor.",
       16.4))
    A(("h3", "What “decent Chinese motors” actually means"))
    A(("p", "Johann’s note was to print the gears and buy stable, inexpensive motors. Figure 4.4 "
            "compares the six motors we can actually order. N20 micros are toys. GB37 geared DC "
            "motors already contain a noisy spur box, so stacking a Sweep drive on them is wasted "
            "mass. A 775 is a drill motor: 310 g, 9,000 rpm, and it needs a 162:1 train before it is "
            "a servo. 2804 gimbals are lighter than 4008s but sit under the torque line. NEMA 17 "
            "wins on torque and loses the robot. The 4008, 100 KV, ~80 g gimbal motor is the only "
            "point that clears 2 N·m after 20:1 without dragging 200 g into every hip. Appendix D "
            "lists all seven with prices and what to check when ordering."))
    A(("fig", "fig16_motors.png",
       "Figure 4.4  Motors we would buy. The 4008 is the only option that is both light enough to "
       "put twelve of on a crab and strong enough, after a 20:1 print, to hold a 3.2 kg body.",
       16.4))
    A(("p", "Making them into servos still requires four extras the gearbox file does not include. "
            "An **AS5600 magnetic encoder** on the motor shaft, because field-oriented control needs "
            "the rotor angle; the firmware counts motor turns to know the joint angle and finds the "
            "joint zero at boot by lowering the body onto its belly, a known pose. A **SimpleFOC "
            "Mini** driver per motor and a share of a **leg controller**. And a **printed adapter "
            "plate**: Sweep's drives expect a NEMA 17 face (31 mm bolt square, 5 mm shaft), so the "
            "4008's bolt circle and rotor need a plate and an input hub — an afternoon of CAD, "
            "scheduled in week 3. Without the encoder we have a gearbox, not a servo."))

    A(("h2", "4.4  Leg kinematics and gait"))
    A(("p", "A two-DOF leg is a polar arm: the hip yaw sets the foot's direction in the horizontal "
            "plane, the lift joint sets its height and radius. There is no inverse kinematics "
            "problem worth the name — the foot position follows from two angles directly, and the "
            "body height is set by commanding all twelve joints to the same lift angle. This is a "
            "deliberate simplification: a three-DOF leg would let us keep the foot flat on uneven "
            "ground, which we do not need on paving."))
    A(("p", "The gait is a tripod: legs FL, MR and RL swing together while FR, ML and RR carry the "
            "body, then they swap. With a duty factor of 0.6 and the two tripods half a cycle apart, "
            "there are two windows, each 10 % of the cycle, in which all six feet are down, which "
            "gives a static stability margin even while the body accelerates. "
            "Stride is 50 mm and the cycle is about 0.4 s, giving the 0.12 m/s target."))
    A(("fig", "fig07_gait.png",
       "Figure 4.5  Tripod timing and the foot path it implies. The foot spends 60 % of the cycle on "
       "the ground pushing backwards and 40 % in an 18 mm arc, which is enough clearance for paving "
       "joints and short grass.", 16.4))

    A(("h2", "4.5  Frame and CAD"))
    A(("p", "We already hold the Jumper repository [19], and what it actually contains matters: a "
            "URDF/MuJoCo model with 35 simplified collision meshes (STL) for simulation, not "
            "editable or print-ready CAD. The honest reuse decision is in Figure 4.6: keep "
            "the crab stance, the pet-behaviour vocabulary and the overall silhouette; throw away "
            "the 22 proprietary servos, the RK3576 computer, the 5 MP camera and the indoor-only "
            "envelope. Jumper is 400 × 400 × 200 mm and 22 degrees of freedom. SCUTTLE is 300 × 220 mm "
            "and 12 degrees of freedom plus a scoop. Cloning Jumper’s CAD onto Sweep drives would "
            "mean reprinting every horn, every tibia and the whole electronics tray, which is more "
            "work than drawing a clean chassis around a 42 × 42 × 26 mm cycloidal can."))
    A(("fig", "fig14_cad.png",
       "Figure 4.6  What we keep from Jumper and what we print ourselves. The open crab is a "
       "reference, not a kit.", 16.4))
    A(("p", "Week 3 therefore has a short CAD gate: open Jumper’s hull, overlay a 42 mm drive, and "
            "decide in writing whether any rib or coxa can be reused. The default, and the schedule "
            "assumption, is a custom PETG shell over a short aluminium spine, because the collector "
            "and the camera height have no equivalent in that model."))
    A(("p", "Everything structural prints in PETG at 0.2 mm layers, four walls, 25–40 % gyroid "
            "infill, with M3 heat-set inserts at every joint that will be opened more than once. "
            "PETG rather than PLA because the robot lives outdoors in sun; the drives themselves are "
            "printed to Sweep's recommended settings, which specify PLA as the default and PETG for "
            "heat resistance [9]. Each leg is a separate sub-assembly that can be swapped in under a "
            "minute, because the first thing that breaks on a walking robot is a leg."))

    A(("h2", "4.6  The collector"))
    A(("p", "A two-finger gripper is the obvious choice and the wrong one. A crab claw cannot pick up "
            "a crisp packet, a wet receipt or a flattened cup; those are the most common litter items "
            "and they are essentially two-dimensional. A scoop can. The collector is a 90 mm wide "
            "blade that swings down to the ground, the robot walks forward 60 mm so the item slides "
            "onto it, and the blade lifts and tips backwards into the bin. One servo drives the "
            "blade, a second opens the bin lid; a spring returns both, so a power loss leaves the "
            "scoop up rather than digging into the ground."))
    A(("p", "The bin holds 1.0 L, roughly eight to ten items, with an IR break-beam across the mouth "
            "that counts what goes in and reports when it is full. Counting is not decoration: it is "
            "how the robot knows a pick-up actually succeeded, which is otherwise very hard to tell "
            "from a camera that has just watched the item disappear under the body."))

    A(("h2", "4.7  Assembly and serviceability"))
    A(("p", "The robot breaks into five modules — six legs, the chassis tray, the electronics deck and "
            "the collector — connected by two connectors, one for power and one for CAN. "
            "That is what makes the week-6 actuator gate meaningful: a failed actuator is replaced, "
            "not debugged in place, and the rest of the robot keeps working while it is fixed."))

    A(("h2", "4.8  Mass budget"))
    A(("p", "Every number in the torque analysis rests on the 3.2 kg figure, so it is itemised "
            "rather than assumed. The joints are over half the robot, which is why Section 4.3 "
            "treats the motor choice as a mass argument first and a torque argument second."))
    A(("table",
       ["Item", "Qty", "Mass (g)"],
       [["Joint: 4008 motor 80 g + printed drive and bearings 55 g + encoder, driver, wiring 10 g",
         "12 × 145 g", "1,740"],
        ["Battery: 4S2P Li-ion 18650, 5 Ah, with BMS and holder", "1", "400"],
        ["Shell, aluminium spine and electronics tray", "1", "380"],
        ["Electronics: Pi 5 + cooler, ESP32-S3, 6 leg controllers, ESP32-CAM, OLED, IMU, buck",
         "1 set", "200"],
        ["Collector: scoop, 1 L bin, 2 × MG996R, IR beam", "1", "200"],
        ["Leg links and TPU feet", "6 × 30 g", "180"],
        ["Wiring, connectors, fasteners", "—", "100"],
        ["Total", "", "3,200"]],
       "Table 4.3  Mass budget. Estimates, to be replaced by a kitchen-scale weighing of every "
       "module in week 9.", [11.2, 2.6, 2.8], 8.6, {"align_right": (2,), "bold_last": True}))

    # ---------------- 5 electronics ----------------
    A(("h1", "Electronics, sensing and power", "5"))
    A(("h2", "5.1  The camera, honestly"))
    A(("p", "The ESP32-CAM is a remarkable board for 9 USD and it is not a 1080p camera. The OV2640 "
            "sensor's native maximum is 1600 × 1200 (UXGA, 2 MP); 1080p is a 16:9 crop or an "
            "upscaled mode offered by some module vendors, not a sensor mode with more detail. (Some "
            "ESP32-CAM listings ship an OV5640 instead, which does have a native 1080p mode — the "
            "part number is printed on the camera's flex cable, and we check it on day one. It "
            "changes little, because the bottleneck is the ESP32's JPEG-over-Wi-Fi link, not the "
            "sensor.) The frame rate is worse than the resolution suggests: measured over HTTP on a local "
            "network, the module delivers about 14 fps at 640 × 480 and about 1.3 fps at "
            "1600 × 1200 (Table 5.1) [10]."))
    A(("table",
       ["Resolution", "Pixels", "Measured fps (HTTP stream)", "What we use it for"],
       [["320 × 240", "QVGA", "≈ 44", "tracking experiments, low-latency mode"],
        ["640 × 480", "VGA", "≈ 14", "the live stream — the default"],
        ["800 × 600", "SVGA", "≈ 8", "not used: too slow, too little gain"],
        ["1280 × 720", "720p", "≈ 2.0", "scaled from UXGA; not used"],
        ["1600 × 1200", "UXGA", "≈ 1.3", "still capture for the dataset only"]],
       "Table 5.1  ESP32-CAM throughput by resolution, from the benchmark in [10]. These are "
       "stream numbers, not sensor limits; the sensor can produce more if the link is not the "
       "bottleneck.", [4.0, 2.6, 5.2, 4.8]))

    A(("p", "The decision that follows is simple and it is the reason the pipeline works: **stream at "
            "640 × 480 and infer at 320 × 320.** Downscaling by two halves the compute and costs "
            "little accuracy for objects that are 40–150 px across in the stream. Full-resolution "
            "stills are captured only when building the dataset, where 1 fps is plenty."))
    A(("callout", "Two camera risks we are not hiding",
            "**Focus.** The stock OV2640 lens is fixed-focus with a near limit around 0.5 m; the "
            "pick-up band starts at 0.25 m. We will either shim the lens or add a +2 diopter "
            "close-up lens, and we will check focus at 0.3 m on day one. **Light.** The sensor is "
            "poor in shade and worse at dusk. The first field tests are in daylight; if recall drops "
            "below 0.5 at 1,000 lux we add a diffused LED ring, which is 3 USD and 0.5 W."))

    A(("h2", "5.2  Compute"))
    A(("p", "The Pi 5 (already owned; the stack needs under 2 GB, so the 4 GB and 8 GB models both "
            "work) runs the detector, the tracker, the behaviour machine, the face and the web "
            "dashboard. It does not run a GPU-accelerated network: the Pi 5 has no CUDA and no "
            "practical OpenCL path for current YOLO exports. The realistic options are ONNX Runtime "
            "on the CPU, NCNN on the CPU (typically 1.5–2× faster for YOLOv8n-class models), or a "
            "Hailo-8L accelerator on the PCIe port. Measured public numbers put YOLOv8n on the Pi 5 "
            "CPU at roughly 5–12 fps at 640 × 640 depending on runtime and precision, and around "
            "50 fps on a Hailo-8L [11, 12]."))
    A(("p", "We budget for the CPU path and treat the accelerator as an upgrade if the CPU path "
            "misses 8 Hz. At 320 × 320 with INT8 NCNN, 45 ms per frame is a realistic target; the "
            "acceptance test measures it rather than assuming it."))

    A(("h2", "5.3  Display — the OLED the team asked for"))
    A(("p", "The face is a 1.3-inch SSD1306 OLED, 128 × 64, I²C, about 4 USD. That is the part the "
            "team chose: pixel eyes, six emotions, cheap, two wires, and readable as a status "
            "display from a couple of metres. It sits on the Pi's I²C bus at 0x3C, next to the IMU at "
            "0x68, so it costs no extra pins. Colour round TFTs (GC9A01) look smoother and are what "
            "Jumper uses; they also eat SPI pins and a driver process we do not need. If the OLED "
            "washes out in direct sun we drop in a 1.5-inch SSD1351 colour OLED on the same bracket, "
            "which is a 9 USD swap, not a redesign."))
    A(("fig", "fig10_face.png",
       "Figure 5.1  Six OLED faces, drawn as 128 × 64 bitmaps at runtime. Idle and curious are pet "
       "mode; working and happy are litter mode; sleepy is the timeout; oops is a fault.", 15.6))

    A(("h2", "5.4  Power"))
    A(("p", "The power budget is dominated by two things: the Pi and the joints. At 36 W average, a "
            "4S 5 Ah Li-ion pack (74 Wh) gives 2.1 hours in theory and about 1.2 hours in practice, "
            "once 85 % converter efficiency, 80 % usable capacity and a 1.2× allowance for walking "
            "peaks are included. The 3.5 Ah "
            "pack is too small; the 10 Ah pack doubles the runtime and adds 450 g to a robot whose "
            "mass we are fighting for."))
    A(("fig", "fig09_power.png",
       "Figure 5.2  Power budget and the runtime it implies. The joint figure is an estimate from "
       "commanded torque at 0.12 m/s with 30 % hold current at rest; the report replaces it with a "
       "current log.", 16.2))
    A(("p", "Electrically, the motors and the Pi share a pack but not a rail. A 5 V / 5 A buck feeds "
            "the Pi through a short, thick pair; the motor bus runs at pack voltage (13–16.8 V) "
            "through a fuse and a soft-start FET, so twelve motors accelerating at once cannot brown "
            "out the Pi. A 470 µF bulk capacitor at the motor rail and a star ground at the battery "
            "terminal are the two cheap fixes that prevent the classic “the Pi reboots when the legs "
            "start” failure."))

    A(("h2", "5.5  Pin map and wiring"))
    A(("table",
       ["Signal", "From → to", "Notes"],
       [["MJPEG stream", "ESP32-CAM → Pi (Wi-Fi)", "HTTP, 640×480, ~10–15 fps"],
        ["Command frame", "Pi UART TX → ESP32-S3 RX", "921600 baud, CRC-16, 20 Hz"],
        ["Telemetry frame", "ESP32-S3 TX → Pi RX", "joint angles, flags, battery, 20 Hz"],
        ["Joint bus", "ESP32-S3 ↔ 6 leg controllers", "CAN 1 Mbit/s, SN65HVD230, 120 Ω at both ends"],
        ["Motor phases, 2 per leg", "leg ESP32 → 2 × SimpleFOC Mini", "3 PWM + enable each, 25 kHz"],
        ["Encoders, 2 per leg", "AS5600 → leg ESP32", "one per I²C bus (both are 0x36)"],
        ["Scoop servo", "ESP32-S3 PWM", "50 Hz, 1–2 ms"],
        ["Bin lid servo", "ESP32-S3 PWM", "50 Hz"],
        ["Bin IR beam", "ESP32-S3 GPIO", "digital, active low"],
        ["E-stop / mode button", "ESP32-S3 GPIO", "normally closed, pull-up"],
        ["Face display", "Pi I²C1", "1.3″ OLED, address 0x3C"],
        ["IMU", "Pi I²C1", "MPU-6050, address 0x68"]],
       "Table 5.2  Interface map. Full pin assignments are in Appendix C.", [3.8, 6.0, 6.8]))

    # ---------------- 6 vision ----------------
    A(("h1", "The vision system", "6"))
    A(("p", "This is the part the course is about, and it is deliberately built in three layers: a "
            "detector that answers “what and where in the image”, a geometry stage that answers "
            "“where on the ground”, and a tracker that answers “is it still the same thing”. Each "
            "layer has its own failure mode and its own measurement."))

    A(("h2", "6.1  Classes"))
    A(("p", "Nine classes, chosen for what the robot can actually collect and what the literature "
            "shows is learnable at this scale: bottle, can, cup, wrapper/film, paper and cardboard, "
            "plastic bag, cigarette pack, other rigid litter, and a hard-negative class of "
            "litter-like non-litter (leaves, stains, drain covers). The last two matter more than "
            "they look: without hard negatives the model learns “small dark object on paving = "
            "litter” and the robot chases shadows."))

    A(("table",
       ["Class", "Target images", "Why it is in the set", "Collectable by scoop"],
       [["bottle", "220", "most common, large, high contrast", "yes"],
        ["can", "180", "specular, rolls when nudged", "yes"],
        ["cup", "170", "paper and plastic, crushes", "yes"],
        ["wrapper / film", "200", "flat, low contrast, the hard case", "partly"],
        ["paper / cardboard", "160", "flat, white, blows away", "yes"],
        ["plastic bag", "120", "deforms, moves, occludes", "partly"],
        ["cigarette pack", "90", "small, saturated colour", "yes"],
        ["other rigid litter", "120", "long tail", "varies"],
        ["not-litter (hard negatives)", "240", "leaves, stains, grates, shadows", "—"]],
       "Table 6.1  Dataset plan: 1,500 images in total, captured with the robot's own camera. "
       "Counts are targets for the capture sessions, not final numbers.", [4.4, 2.4, 7.4, 3.2]))

    A(("h2", "6.2  Data"))
    A(("p", "We capture 1,500 images with the actual ESP32-CAM mounted at the actual height, on three "
            "surfaces (paving, tile, short grass), in two lighting conditions (overcast, direct sun), "
            "with the camera at 0, 15 and 30 degrees of yaw so the model does not learn that litter "
            "is always centred. Images are labelled in CVAT with boxes and a 1–5 difficulty flag; "
            "20 % are double-labelled to measure annotator agreement, which sets the ceiling on what "
            "“good” can mean."))
    A(("p", "Splits are by **scene**, not by image: 70/15/15 train/val/test, with each scene "
            "appearing in exactly one split. Splitting by image leaks near-duplicates from the same "
            "patch of ground into the test set and inflates every number in the report. This is the "
            "single most common methodological mistake in student detection projects and we are "
            "writing it down now so that we cannot make it quietly later."))
    A(("p", "TACO [1] and UAVVaste [2] are used for pre-training and for a domain-shift experiment: "
            "we train on TACO alone, test on our set, and report the drop. We expect it to be large, "
            "and showing it is more useful than pretending otherwise."))

    A(("h2", "6.3  Baselines, including a classical one"))
    A(("p", "Two baselines run before the detector is allowed to claim anything. The **trivial "
            "baseline** is a colour-and-shape rule: convert to Lab, threshold saturation and "
            "darkness, find contours of 100–5,000 px², classify by aspect ratio. It will find dark "
            "bottles on light paving and will fail on grass, on shadows and on anything white. The "
            "**classical baseline** is HOG features plus a linear SVM on sliding windows. Both are "
            "cheap to write, both give a number to beat, and both make the deep model's contribution "
            "legible instead of assumed — which is the point of a course on classical methods."))

    A(("h2", "6.4  Detector and training"))
    A(("p", "YOLO11n [13] — 2.6 M parameters, 6.5 GFLOPs at 640 — is the right size for this robot: "
            "large enough to learn small objects, small enough to run at 8 Hz on a Pi. Training is "
            "fine-tuning from COCO weights for 100 epochs at 640 × 640, batch 16, AdamW, cosine "
            "schedule, with mosaic and HSV augmentation on and mosaic off for the last 10 epochs. "
            "The validation metric is mAP@0.5–0.95, not mAP@0.5, because a box that is roughly right "
            "is not good enough to walk to."))
    A(("p", "Class imbalance is handled by copying the rare classes rather than by weighting, because "
            "with this little data duplication is more predictable. The hard-negative class is "
            "oversampled by 2× in the last 20 epochs, which is a cheap way to teach “not that”."))

    A(("h2", "6.5  Deployment"))
    A(("p", "The model exports to ONNX (opset 17), is simplified, and is converted to NCNN with INT8 "
            "quantisation calibrated on 300 training images. INT8 is chosen over FP16 because the Pi "
            "5's CPU has no FP16 advantage; the risk is accuracy loss on small objects, which the "
            "ablation in Section 8 measures at 320 and 416 input sizes. The face, the tracker and the "
            "geometry stage stay in Python; only the detector is optimised."))
    A(("fig", "fig05_pipeline.png",
       "Figure 6.1  The frame path with its latency budget. Wi-Fi dominates and inference is second; "
       "everything after inference is noise. The budget is what the design has to hit, not a "
       "measurement.", 16.4))

    A(("h2", "6.6  From pixels to a point on the ground"))
    A(("p", "A single camera cannot measure depth, but it can measure a point on a known plane. The "
            "ground is a plane, the camera is rigidly mounted at a known height and pitch, so one "
            "homography maps image coordinates to ground coordinates [15]. We calibrate intrinsics "
            "with a printed checkerboard using the standard Zhang method [14, 18], then estimate the "
            "ground-plane homography from four or more points whose positions we measured with a "
            "tape. The bottom centre of a detection box is the contact point; the homography turns "
            "it into (X, Y) in the robot frame."))
    A(("p", "The error is not uniform. At 0.3 m one image row is about 1 mm of ground; at 0.5 m it "
            "is 2.4 mm; at 1.0 m it is 8 mm; past 1.5 m it is 17 mm or more, and the mapping is too "
            "sensitive to a one-pixel error to be worth using (Figure 6.2). This is why the behaviour machine refuses targets "
            "beyond 1.5 m and re-detects as it approaches: the geometry gets better exactly when the "
            "decision gets more consequential."))
    A(("fig", "fig08_geometry.png",
       "Figure 6.2  Range from image row, with the camera at 22 cm and 26° of pitch. The usable band "
       "is 0.25–1.0 m; the curve is the justification for the approach behaviour, not decoration.",
       16.0))
    A(("p", "Two details make this work in practice. The robot pitches as it walks, so the homography "
            "is corrected by the IMU's roll and pitch at the moment of capture: at 0.7 m a 1° pitch "
            "error moves the estimate by about 4 cm and a 2° error by about 9 cm, which is the "
            "difference between a clean scoop and a miss on a 90 mm blade. And the ground plane is assumed flat; on grass it is not, which is why the "
            "acceptance criteria are looser for grass than for paving."))

    A(("h2", "6.7  Tracking and target selection"))
    A(("p", "A detector run on every frame produces flicker: an item detected at 0.61 confidence in "
            "one frame and 0.44 in the next would make the robot twitch. A small IoU tracker with a "
            "five-frame class vote fixes this for a few lines of code: a track is confirmed after "
            "three hits, dropped after five misses, and its class is the majority vote. Target "
            "selection is then a cost over confirmed tracks — distance, confidence, class "
            "collectability — rather than “the biggest box”, because the biggest box is often a "
            "shadow."))

    A(("h2", "6.8  Pet mode: classical vision on purpose"))
    A(("p", "The second mode is not a neural network and that is deliberate. Pet mode follows a "
            "coloured ball: HSV threshold, morphological open, largest contour, centroid, and a "
            "proportional controller that keeps the ball centred at a fixed distance. It is a "
            "textbook pipeline, it runs at 20 fps on one core, and it demonstrates the classical "
            "half of the course next to the learned half. Optical flow (Lucas–Kanade) on the "
            "downward-looking frames also gives a cheap slip estimate, which is used to detect when "
            "a foot is stuck."))
    A(("p", "The rest of pet mode is behaviour, not perception: idle animation, curious head tilt "
            "when a face is detected by a Haar cascade, happy wiggle when patted (IMU impulse), "
            "sleep after two minutes without interaction. It exists because a robot that people like "
            "gets used, and a robot that gets used generates data."))

    A(("h2", "6.9  Failure modes we expect"))
    A(("bullets", [
        "**Transparent and specular litter** — glass, clear bottles, wet cans. The detector will "
        "miss them; the robot is not allowed to pick up glass anyway.",
        "**Shadows and wet patches** — mitigated by hard negatives and by requiring three "
        "consecutive confirmations before committing.",
        "**Motion blur** — the camera is rolling-shutter and the body moves; blur is part of the "
        "augmentation set and part of the reason the robot stops to look.",
        "**Occlusion by its own legs** — the scoop and front legs enter the field of view during "
        "alignment; the behaviour machine ignores detections inside a fixed mask near the bottom of "
        "the frame during the final 0.3 m.",
        "**Domain shift from TACO** — measured, reported, and the reason for the custom dataset.",
    ]))

    # ---------------- 7 software ----------------
    A(("h1", "Software architecture and modes", "7"))
    A(("h2", "7.1  Processes"))
    A(("p", "Four processes on the Pi, one loop on each microcontroller. The Pi runs **capture** (pulls MJPEG, "
            "timestamps, drops stale frames), **perception** (detector, tracker, geometry), "
            "**behaviour** (the state machine) and **face+web** (display and dashboard). They "
            "communicate through a small in-process message bus rather than a middleware stack: a "
            "queue with a latest-frame policy for images and a normal queue for events. ROS 2 would "
            "work and would add two days of setup and a dependency we would have to explain; for "
            "four processes on one board it is not worth it."))
    A(("p", "The ESP32-S3 runs one loop at 100 Hz: read the latest command, step the gait, solve "
            "the two-angle leg geometry, send twelve joint targets over CAN, read the bin beam, "
            "buttons and battery, and send telemetry to the Pi at 20 Hz. Each leg controller runs "
            "field-oriented control [16] at 1 kHz or more with a position loop on top, and reports "
            "angle, current and temperature back. A 500 ms watchdog sits the robot down and "
            "de-energises the motors if the Pi stops talking; a second watchdog on each leg "
            "controller does the same if the CAN bus goes quiet. Everything below the Pi is "
            "deterministic and testable on a bench with no camera attached."))

    A(("h2", "7.2  Modes and states"))
    A(("p", "One physical button and one toggle on the web dashboard switch between **litter** "
            "(the course objective) and **pet / crab** (the thing people actually play with). They "
            "share capture, logging, the face and the gait; they do not share a detector. Litter "
            "mode runs YOLO11n, the tracker and the homography. Pet mode runs HSV ball-follow, a "
            "Haar face cascade and idle animations, on purpose without a neural network, so the "
            "classical half of the course has a home. Switching modes sits the robot down, flushes "
            "the tracker, and changes the OLED set."))
    A(("fig", "fig15_modes.png",
       "Figure 7.1  The two user-facing modes. Same body, same dashboard, two perception pipelines.",
       16.2))
    A(("p", "Inside litter mode the machine is the loop in Figure 7.2. Every state has a timeout and "
            "a recovery edge back to SEARCH, because the most common failure of a student robot is "
            "not a wrong decision — it is a state that waits forever."))
    A(("fig", "fig06_fsm.png",
       "Figure 7.2  Behaviour machine. FAULT is reachable from anywhere and de-energises the motors; "
       "it is the only state that does not try to recover by itself.", 15.4))
    A(("h3", "Dashboard"))
    A(("p", "The dashboard is a small FastAPI page on the Pi: live MJPEG with boxes, current mode, "
            "battery, last ten detections, a big LITTER / PET toggle, and an e-stop that is software "
            "as well as hardware. It is how a teammate who is not standing over the robot knows what "
            "it thinks it saw."))

    A(("h2", "7.3  Safety"))
    A(("bullets", [
        "A physical e-stop cuts the motor rail; the Pi keeps running so the log survives.",
        "The watchdog sits the robot down and disables drivers after 500 ms without a command.",
        "Joint limits are enforced on the microcontrollers, not on the Pi, so a bad packet cannot "
        "drive a leg into the frame.",
        "Current limits are set on each leg controller (about 1.5 A continuous, 2.5 A for under "
        "a second), below the motor's thermal limit.",
        "The scoop has a spring return: loss of power raises the blade rather than dragging it.",
        "The robot is only run outdoors under supervision, and never near traffic or water.",
    ]))

    A(("h2", "7.4  Logging and reproducibility"))
    A(("p", "Every run writes a JSONL log: timestamp, frame id, detections, chosen target, state "
            "transitions, joint setpoints, battery voltage. Keyframes (one per second, plus one at "
            "every state transition) are stored as JPEG beside the log. This is what makes the "
            "evaluation in Section 8 possible without re-running the robot, and it is what lets us "
            "answer “why did it miss that bottle” with evidence instead of memory."))

    # ---------------- 8 evaluation ----------------
    A(("h1", "Evaluation plan", "8"))
    A(("p", "Every claim in the final report must trace to a script and a log in the repository. The "
            "experiments below are ordered by how much they can invalidate the project: if E1 fails, "
            "nothing else matters; if E6 fails, we have a robot that only works at noon."))
    A(("table",
       ["#", "Experiment", "Protocol", "Reported as"],
       [["E1", "Detection quality", "300 held-out images from our camera; per-class and overall",
         "mAP@0.5, mAP@0.5–0.95, precision, recall, confusion matrix"],
        ["E2", "Compute budget", "320/416/640 input; ONNX vs NCNN; FP32 vs INT8",
         "latency p50/p95, FPS, accuracy delta"],
        ["E3", "Ground localisation", "20 tape-measured points per distance at 0.3/0.5/1.0/1.5 m",
         "mean and 95th-percentile error in cm"],
        ["E4", "Pick-up success", "20 trials per class on three surfaces", "success rate, time per item"],
        ["E5", "Autonomy", "10 runs in a 3 × 3 m arena with 8 scattered items",
         "items collected, interventions, time"],
        ["E6", "Robustness", "200 / 1,000 / 10,000 lux; dry vs wet paving",
         "recall and false positives per condition"],
        ["E7", "Ablation", "detector alone vs + tracker vs + hard negatives",
         "mAP and false-positive rate"],
        ["E8", "Power and thermal", "60 min walk with 10 pick-ups", "Wh, runtime, motor temperatures"]],
       "Table 8.1  Experiments. E2 and E3 are the ones a computer-vision course will ask about; E4 "
       "and E5 are the ones that decide whether the robot is a robot or a demo.", [1.2, 3.4, 6.6, 5.4]))

    A(("h2", "8.1  What “good” will mean"))
    A(("p", "Detection accuracy is reported against the annotator-agreement ceiling from Section 6.2, "
            "not against 100 %. If two annotators agree on 92 % of boxes, a model at 88 % is close to "
            "the limit of the labels and saying so is more honest than chasing mAP. Localisation "
            "error is reported as a distribution, not a mean, because the failures are in the tail. "
            "Pick-up success is reported per class, because an 80 % average that hides 40 % on film "
            "is a misleading average."))

    A(("h2", "8.2  Threats to validity"))
    A(("bullets", [
        "**One camera, one robot.** Results will not transfer to other sensors; we say so rather "
        "than implying generality.",
        "**Small test set.** 300 images gives wide confidence intervals on per-class recall; we "
        "report them.",
        "**Operator effect.** A person is present for safety; we log every intervention and count "
        "it as a failure.",
        "**Seasonal light.** Captures in one semester will not cover winter low sun; the lighting "
        "matrix is deliberately coarse.",
        "**Mechanical drift.** Backlash and belt-free printed joints wear in; torque is measured at "
        "the start and end of the trial period.",
    ]))

    # ---------------- 9 timeline ----------------
    A(("h1", "Timeline and milestones", "9"))
    A(("p", "Fourteen weeks, four workstreams, three gates. The gates are real: if the actuator gate "
            "at week 6 is missed, the stepper fallback is taken and the schedule continues — the "
            "project does not wait for the better actuator."))
    A(("fig", "fig11_gantt.png",
       "Figure 9.1  Schedule. Dataset capture and YOLO training overlap with the mechanical build on "
       "purpose: the two workstreams share no hardware.", 16.4))
    A(("table",
       ["Week", "Milestone", "Evidence"],
       [["2", "Datasets downloaded, class list frozen, BOM ordered", "BOM with prices; dataset inventory"],
        ["4", "One leg printed and assembled; one drive on the bench", "Photograph, measured backlash"],
        ["6", "Gate: one actuator holds 2 N·m and tracks a position command",
         "Torque log; decision to keep BLDC or fall back to steppers"],
        ["9", "First unaided walk; camera mount final", "Video, gait trace, IMU log"],
        ["11", "Full pipeline on board: detect → walk → scoop", "Run log with state transitions"],
        ["13", "Code freeze; field trials complete", "Ten arena runs, E1–E8 data"],
        ["14", "Report, video, defence", "Submitted artefacts"]],
       "Table 9.1  Milestones. The week-6 gate is the only one that can change the architecture.",
       [1.4, 8.2, 7.0]))

    # ---------------- 10 team ----------------
    A(("h1", "Team and responsibilities", "10"))
    A(("p", "Four roles, one owner each, with the interfaces written down so that a missing person "
            "does not stop the build. Names and student IDs go in the table before submission."))
    A(("table",
       ["Role", "Owns", "Deliverables", "Interface to"],
       [["Vision / ML", "datasets, training, export, evaluation E1–E3, E7",
         "model, dataset card, metrics scripts", "Behaviour (target list)"],
        ["Mechanical", "CAD, printing, drives, collector, assembly",
         "STEP files, print settings, torque measurements", "Firmware (joint limits)"],
        ["Embedded / control", "ESP32-S3 and leg-controller firmware, FOC tuning, power, UART/CAN",
         "firmware, protocol spec, current log", "Vision (telemetry), Mechanical (limits)"],
        ["Integration / UI", "behaviour machine, face, dashboard, logs, report",
         "run logs, demo video, report", "everyone"]],
       "Table 10.1  Responsibilities. Weekly 30-minute review; every interface change is written in "
       "the repository, not agreed verbally.", [3.0, 6.2, 5.0, 4.4]))

    # ---------------- 11 budget ----------------
    A(("h1", "Budget", "11"))
    A(("p", "Prices are AliExpress/Amazon order-of-magnitude figures in USD as of October 2026, "
            "before shipping; the Pi 5 is already owned and is not listed. The drive files are a "
            "one-time purchase that covers all twelve joints; the per-joint cost is motor, encoder, "
            "driver, a share of a leg controller and hardware."))
    budget_rows = [[name, ql, str(u), str(q * u), note] for name, ql, q, u, note in BUDGET]
    budget_rows += [["Contingency (camera upgrade, spares)", "—", "—", str(CONTINGENCY), "10 %"],
                    ["Total", "", "", str(TOTAL), "excluding the Pi 5"]]
    A(("table",
       ["Item", "Qty", "Unit", "Total", "Note"],
       budget_rows,
       f"Table 11.1  Budget: ≈ {TOTAL} USD, including a 10 % contingency and the fallback drivers.",
       [6.4, 1.4, 1.4, 1.6, 5.8], 8.6, {"align_right": (2, 3), "bold_last": True}))

    A(("p", f"The largest block is the joints and their electronics ({JOINT_ELEC} USD, "
            f"{round(100 * JOINT_ELEC / TOTAL)} % of the total). The BLDC motors are bought in two "
            "batches — four before the week-6 gate (two joints plus spares), eight after it — so if "
            "the gate fails, the money for the remaining eight pays for twelve NEMA 17 motors "
            "instead. If the budget must shrink, the honest cut is the fallback driver set "
            "(24 USD) and the contingency; the next honest cut is the display, which is a demo "
            "aid rather than a requirement. The dishonest cut is the encoders, which would turn the "
            "BLDC joints back into open-loop motors with all the calibration risk and none of the "
            "benefit."))

    # ---------------- 12 risks ----------------
    A(("h1", "Risks and mitigations", "12"))
    A(("table",
       ["#", "Risk", "Likelihood", "Impact", "Mitigation"],
       [["R1", "Custom BLDC joints cannot be tuned in time", "medium", "high",
         "Build two joints in week 3; gate at week 6; motors bought in two batches; stepper "
         "fallback already specified"],
        ["R2", "Dataset too small or biased", "medium", "high",
         "1,500 targeted images; TACO pre-training; hard negatives; report the domain gap"],
        ["R3", "ESP32-CAM frame rate or focus insufficient", "medium", "medium",
         "Stream 640×480, infer at 320; lens shim; +2 diopter close-up; LED ring"],
        ["R4", "Printed drives wear or develop backlash", "medium", "medium",
         "PETG, 0.12 mm layers on the discs, spare discs printed, torque logged weekly"],
        ["R5", "Power brown-outs on motor start", "medium", "medium",
         "Separate rails, soft-start FET, bulk capacitor, star ground"],
        ["R6", "Gait unstable on grass", "high", "medium",
         "Test paving first; reduce speed and stride on compliant surfaces; IMU tilt limit"],
        ["R7", "Scope creep (pet mode, new features)", "high", "medium",
         "Pet mode is timeboxed to 1.5 weeks and is not on the critical path"],
        ["R8", "Team member unavailable", "low", "high",
         "Interfaces documented; every module has a named backup owner"],
        ["R9", "CAN bus or leg-controller firmware unreliable", "low", "high",
         "One leg on the bench by week 4; CAN error counters logged; a leg that loses the bus "
         "sits down on its own"]],
       "Table 12.1  Risks. R1 is the one that changes the architecture; the rest change the "
       "schedule or the results.", [1.0, 4.8, 2.2, 1.8, 7.0], 8.4))

    # ---------------- 13 ethics ----------------
    A(("h1", "Ethics, safety and licensing", "13"))
    A(("bullets", [
        "**Privacy.** The camera points at the ground and 1 m ahead, but it will inevitably capture "
        "people's feet and, in pet mode, faces. We run in supervised sessions on campus, do not "
        "retain recordings of identifiable people, and blur or discard frames containing them before "
        "anything is published.",
        "**Safety.** Litter in the real world includes broken glass and sharp metal. The robot is "
        "not designed to pick these up, the dataset excludes them, and every outdoor session is "
        "supervised. The bin is checked by hand before disposal.",
        "**Battery.** Li-ion packs are charged on a fire-resistant surface, with a BMS and a fuse, "
        "and never left unattended.",
        "**Environmental honesty.** SCUTTLE will collect a few dozen items in a demo. It is a "
        "demonstrator of a perception-and-manipulation loop, not a solution to litter; the report "
        "will say so plainly.",
        "**Licensing.** TACO images carry per-image Flickr licences and are used for training only; "
        "we redistribute our own dataset and our annotations, not theirs. The Sweep Dynamics drive "
        "files are licensed for personal use and are not redistributed. Jumper [19] is "
        "Apache-2.0 (the repository licence); we reuse its proportions and behaviour ideas, not its meshes. Our code is MIT; our dataset "
        "is CC BY 4.0 with a datasheet.",
    ]))

    # ---------------- 14 deliverables ----------------
    A(("h1", "Deliverables", "14"))
    A(("table",
       ["Artefact", "What it is", "Definition of done"],
       [["Robot", "one working SCUTTLE", "walks, detects, scoops, deposits; 10 arena runs logged"],
        ["Code", "Pi stack, MCU firmware, training and evaluation scripts",
         "clean clone reproduces the reported numbers on the test set"],
        ["Dataset", "1,500 images, labels, splits, datasheet", "released with licence and capture protocol"],
        ["Model", "YOLO11n weights + ONNX + NCNN", "exported, quantised, latency measured on the Pi"],
        ["Report", "8–12 pages + appendices", "every claim traced to a figure produced by a script"],
        ["Video", "2–3 minutes", "one unedited pick-up, one failure, one pet-mode interaction"],
        ["Demo", "live or recorded defence", "the robot performs the loop in front of the examiners"]],
       "Table 14.1  What we hand in.", [3.0, 6.8, 6.6]))

    A(("h1", "References", None))
    refs = [
        "[1]  P. F. Proença and P. Simões, “TACO: Trash Annotations in Context for Litter Detection,” "
        "arXiv:2003.06975, 2020.",
        "[2]  M. Kraft, M. Piechocki, B. Ptak and K. Walas, “Autonomous, Onboard Vision-Based Trash "
        "and Litter Detection in Low Altitude Aerial Images Collected by an Unmanned Aerial Vehicle,” "
        "Remote Sensing, vol. 13, no. 5, art. 965, 2021.",
        "[3]  P. Mittal et al., “SpotGarbage: smartphone app to detect garbage using deep learning,” "
        "UbiComp 2016.",
        "[4]  Searial Cleaners, “BeBot — beach cleaning robot,” product documentation, accessed "
        "October 2026.",
        "[5]  Disney Research Zurich, “Beachbot: a robot that draws on the beach,” 2015.",
        "[6]  CoretechR, “ZeroBug — DIY hexapod robot,” GitHub, 2021.",
        "[7]  ggldnl, “Hexapod — open-source six-legged robot,” GitHub, 2024.",
        "[8]  T. Michiels, “ARACHNE-18 — six legs, eighteen actuators,” GitHub, 2026.",
        "[9]  Sweep Dynamics, product listings for the 4:1 micro planetary, 8:1 micro lotus, 20:1 "
        "micro cycloidal, 26:1 high-torque cycloidal and 26:1 micro harmonic drives and the 25:1 "
        "Cricket Drive MK II, sweepdynamics.com, accessed October 2026.",
        "[10] “A Benchmark Reference for ESP32-CAM Module,” arXiv:2505.24081, 2025.",
        "[11] EdgeAIStack, “YOLOv8n on Raspberry Pi 5 (CPU) benchmark record,” 2026.",
        "[12] Hailo, “YOLO on Raspberry Pi 5 with Hailo-8L,” community benchmark thread, 2025.",
        "[13] G. Jocher et al., “Ultralytics YOLO11,” 2024.",
        "[14] Z. Zhang, “A Flexible New Technique for Camera Calibration,” IEEE TPAMI, vol. 22, "
        "no. 11, pp. 1330–1334, 2000.",
        "[15] R. Hartley and A. Zisserman, Multiple View Geometry in Computer Vision, 2nd ed., "
        "Cambridge University Press, 2004.",
        "[16] A. Skuric et al., “SimpleFOC: A Field Oriented Control Library for Arduino,” 2023.",
        "[17] B. Katz, J. Di Carlo and S. Kim, “The MIT Mini Cheetah: Design and Control of a Robust "
        "Quadruped Robot,” ICRA 2019.",
        "[18] OpenCV, “Camera calibration and 3D reconstruction,” documentation, accessed October 2026.",
        "[19] KingKong Robotics, “Jumper: a 22-DoF crab robot,” GitHub repository "
        "KingKongRobotics/jumper and hardware specification (docs/HARDWARE.md), Apache-2.0, "
        "accessed October 2026.",
    ]
    A(("refs", refs))

    A(("pagebreak",))

    # ---------------- appendices ----------------
    A(("h1", "Appendix A  Reduction drive data", None))
    A(("p", "The numbers in Table 4.1 as published by the manufacturer [9], with the operating "
            "points we care about. Backlash is quoted as ± arcminutes at the output; efficiency is "
            "at rated torque."))
    A(("table",
       ["Drive", "Ratio", "Mass", "Size (mm)", "Backlash", "Efficiency", "Rated torque", "Input"],
       [["4:1 micro planetary", "4:1", "45 g", "42 × 42 × 26", "±35′", "93.0 %", "1–2 N·m", "NEMA 17"],
        ["20:1 micro cycloidal", "20:1", "55 g", "42 × 42 × 26", "±28′", "91.0 %", "4–5 N·m", "NEMA 17"],
        ["26:1 high-torque cycloidal", "26:1", "150 g", "62 × 62 × 35", "±15.5′", "91.5 %", "6–7 N·m",
         "NEMA 17"],
        ["26:1 micro harmonic", "26:1", "45 g", "42 × 42 × 26", "±10.5′", "73.5 %", "3–4 N·m", "NEMA 17"],
        ["8:1 micro lotus", "8:1", "n/p", "n/p", "n/p", "n/p", "n/p", "NEMA 17"],
        ["25:1 Cricket Drive MK II (metal kit)", "25:1", "80 g", "42 × 42 × 26", "n/p", "n/p",
         "11–12 N·m", "NEMA 17"]],
       "Table A.1  Published drive data; n/p = not published at the time of writing. The lotus is "
       "listed because it exists, the Cricket Drive because it is the metal upgrade path; neither "
       "is in the baseline design.", [4.4, 1.4, 1.4, 2.6, 1.8, 1.8, 2.2, 1.8], 8.2))
    A(("p", "Our own measurements will be taken with a lever arm and a luggage scale at the output "
            "shaft, at 0.5, 1, 2 and 3 N·m, recording the current and the temperature after 60 s. "
            "The purpose is not to re-derive the datasheet but to find out what the printed version "
            "does after ten hours of use."))

    A(("h1", "Appendix B  Bill of materials", None))
    A(("table",
       ["Subsystem", "Part", "Qty", "Interface"],
       [["Structure", "PETG shell, 5 printed modules", "1 set", "M3 inserts"],
        ["Legs", "coxa, femur, foot, 2 per leg", "6 sets", "42 mm drive mount"],
        ["Drive", "20:1 cycloidal printed set + 4008 adapter plate", "12", "NEMA 17 face"],
        ["Motor", "4008 gimbal BLDC, ≈ 100 KV", "12", "3-phase, pack voltage"],
        ["Sensor", "AS5600 magnetic encoder", "12", "I²C, one per bus"],
        ["Driver", "SimpleFOC Mini (DRV8313)", "12", "3 PWM + enable"],
        ["Leg control", "ESP32 DevKit + CAN transceiver", "6", "CAN, 2 × I²C, 6 PWM"],
        ["Motion", "ESP32-S3 DevKitC + CAN transceiver", "1", "UART to Pi, CAN to legs"],
        ["Vision", "ESP32-CAM (OV2640 or OV5640)", "1", "Wi-Fi"],
        ["Face", "1.3″ OLED 128 × 64 (SH1106/SSD1306)", "1", "I²C 0x3C"],
        ["Collector", "scoop blade + 1 L bin", "1", "2 × MG996R"],
        ["Power", "4S 5 Ah Li-ion + BMS + buck", "1", "pack 13–16.8 V, 5 V, 3.3 V"],
        ["Sensing", "MPU-6050, IR beam, 2 limit switches", "1 set", "I²C / GPIO"]],
       "Table B.1  Subsystem bill of materials.", [2.8, 7.2, 1.6, 5.0], 8.4))

    A(("h1", "Appendix C  Interface definitions", None))
    A(("p", "The Pi-to-MCU link is a framed binary protocol over UART at 921600 baud. The frame "
            "format is deliberately boring: two sync bytes, a length, a type, a payload and a "
            "CRC-16/CCITT, with a maximum payload of 64 bytes. Commands are 20 Hz; telemetry is "
            "20 Hz; a missing command for 500 ms triggers the sit-down and de-energise sequence."))
    A(("table",
       ["Field", "Bytes", "Meaning"],
       [["0xA5 0x5A", "2", "sync"],
        ["len", "1", "payload length, 0–64"],
        ["type", "1", "0x01 setpoints, 0x02 telemetry, 0x03 config, 0x04 fault"],
        ["payload", "len", "see below"],
        ["crc16", "2", "CRC-16/CCITT over len, type and payload"]],
       "Table C.1  Frame format.", [3.4, 1.8, 11.2], 8.6))
    A(("p", "Setpoint payload: twelve signed 16-bit joint angles in 0.01°, a 16-bit flags word and a "
            "sequence number. Telemetry payload: twelve joint angles, battery millivolts, current "
            "estimate, limit-switch states, sequence echo. The sequence echo is what lets the Pi "
            "detect a dropped frame without a retransmission protocol."))
    A(("p", "Inside the robot, the ESP32-S3 talks to the leg controllers over CAN at 1 Mbit/s. "
            "Each leg has one command identifier (0x110 + leg) carrying two int16 joint targets in "
            "0.01°, two int8 feed-forward torques and a flags byte at 100 Hz, and one status "
            "identifier (0x120 + leg) carrying both measured angles, phase currents and motor "
            "temperature at 50 Hz. Six legs at those rates use about 12 % of the bus, which leaves "
            "room to raise the command rate if the gait needs it."))

    A(("pagebreak",))
    A(("h1", "Appendix D  Motor catalogue", None))
    A(("p", "The motors the team can actually order, ranked against the joint requirement of "
            "Section 4.1. Prices are typical AliExpress figures in October 2026; torque after a "
            "20:1 printed drive is an estimate, and replacing it with a bench measurement is what "
            "the week-6 gate is for."))
    A(("table",
       ["Motor", "Type", "Mass", "≈ Price", "Joint torque after 20:1", "Verdict"],
       [["N20 micro gearmotor", "brushed DC + spur box", "10–18 g", "3 USD", "≈ 0.15 N·m",
         "toy scale"],
        ["GB37 gearmotor", "brushed DC + spur box", "≈ 120 g", "8 USD", "≈ 0.8 N·m",
         "already geared, noisy, backlash"],
        ["775 brushed", "brushed DC", "≈ 310 g", "5 USD", "≈ 1.2 N·m",
         "9,000 rpm, needs ~160:1"],
        ["2804 gimbal", "BLDC outrunner", "≈ 52 g", "10 USD", "≈ 1.1 N·m",
         "light, under the 2 N·m line"],
        ["4008 gimbal, ≈ 100 KV", "BLDC outrunner, hollow shaft", "≈ 80 g", "16 USD",
         "≈ 2.0 cont. / 3.6 peak", "chosen"],
        ["NEMA 17 42-34", "hybrid stepper", "≈ 220 g", "10 USD", "≈ 4.0 N·m",
         "fallback; the mass trap"],
        ["NEMA 17 42-40", "hybrid stepper", "≈ 280 g", "12 USD", "4.5 N·m (drive-limited)",
         "no gain over 42-34"]],
       "Table D.1  Motor catalogue. Figure 4.4 plots the mass and torque columns.",
       [3.4, 3.4, 1.6, 1.6, 3.2, 3.4], 8.4))
    A(("h3", "What to check when ordering the 4008"))
    A(("bullets", [
        "**KV around 80–120.** Lower KV means more torque per amp; Kt ≈ 60 / (2π·KV).",
        "**Phase resistance of about 5 Ω or less.** High-resistance gimbal windings cannot pass "
        "the 1.2 A the joint needs from a 4S pack without overheating.",
        "**Hollow shaft or a rear magnet seat**, so the AS5600 magnet can sit on the rotor axis.",
        "**Pole count (usually 24N22P, 11 pole pairs)**, which goes into the SimpleFOC "
        "configuration.",
        "**Bolt circle and rotor height**, which set the printed adapter plate to the drive's "
        "NEMA 17 face.",
        "**Buy four first.** Two become the week-3 test joints, two are spares; the other eight "
        "are ordered only after the week-6 gate passes.",
    ]))

    entries = [(blk[2], blk[1]) for blk in B if blk[0] == "h1" and blk[1] != "Contents"]
    B = [("toc", entries, pages) if blk == ("toc",) else blk for blk in B]
    b.render(B)
    return entries


DOCX = os.path.join(HERE, "SCUTTLE_proposal.docx")
PDF = os.path.join(HERE, "SCUTTLE_proposal.pdf")


def build(pages):
    b = Builder()
    cover(b)
    entries = content(b, pages)
    b.doc.save(DOCX)
    return entries


def to_pdf():
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", HERE, DOCX],
                   check=True, capture_output=True)


def find_pages(entries):
    """Page number of every h1, read back from the PDF (pages after the contents page)."""
    text = subprocess.run(["pdftotext", "-layout", PDF, "-"], check=True,
                          capture_output=True, text=True).stdout
    sheets = text.split("\f")
    found = {}
    for number, title in entries:
        key = heading_key(number, title)
        for i, sheet in enumerate(sheets[2:], start=3):
            if any(" ".join(line.split()) == key for line in sheet.splitlines()):
                found[key] = i
                break
    return found


def main():
    entries = build({})
    if "--no-pdf" in sys.argv or not (shutil.which("soffice") and shutil.which("pdftotext")):
        print("wrote", DOCX, "(contents without page numbers)")
        return
    pages = {}
    for _ in range(4):  # page numbers can shift the layout; stop once they are stable
        to_pdf()
        new = find_pages(entries)
        if new == pages:
            break
        pages = new
        build(pages)
    else:
        to_pdf()
    missing = [heading_key(n, t) for n, t in entries if heading_key(n, t) not in pages]
    print("wrote", DOCX, "and", PDF, "| headings without a page:", missing or "none")


if __name__ == "__main__":
    main()
