"""Generate print-ready ISO A0 and A1 academic posters for SCUTTLE v3.

Synthesizes the midterm IEEE paper (`paper/SCUTTLE_IEEE_Paper.tex`),
presentation (`presentation/source/deck/`), and verified MuJoCo digital-twin
benchmarks (`Projects/scuttle-crab/experiments/results/`) using exact local
fonts, Blender Cycles renders, and inline vector charts.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

OUT_DIR = Path("/home/mir/output/scuttle-crab/poster")
ROOT = Path("/home/mir/output/scuttle-crab")
DECK = ROOT / "presentation" / "source" / "deck"
FONTS_DIR = ROOT / "presentation" / "source" / "fonts"
DECK_OUT = ROOT / "presentation" / "source" / "out"
DECK_ASSETS = DECK / "assets"
RENDERS_V3 = ROOT / "renders_v3"
SIM_RESULTS = Path("/home/mir/Projects/scuttle-crab/experiments/results")

CHROME = Path(
    "/home/mir/.cache/ms-playwright/chromium_headless_shell-1243/"
    "chrome-headless-shell-linux64/chrome-headless-shell"
)


def uri(path: Path) -> str:
    return path.resolve().as_uri()


def font_css() -> str:
    specs = [
        ("Barlow", 400, "normal", "f7"),
        ("Barlow", 400, "italic", "f11"),
        ("Barlow", 500, "normal", "f9"),
        ("Barlow", 600, "normal", "f8"),
        ("Barlow", 700, "normal", "f10"),
        ("Barlow Condensed", 500, "normal", "f3"),
        ("Barlow Condensed", 600, "normal", "f2"),
        ("Barlow Condensed", 700, "normal", "f1"),
        ("Pixelify Sans", 400, "normal", "f15"),
        ("Pixelify Sans", 500, "normal", "f14"),
        ("Pixelify Sans", 600, "normal", "f12"),
        ("Pixelify Sans", 700, "normal", "f13"),
    ]
    return "\n".join(
        f"@font-face{{font-family:'{fam}';font-weight:{w};font-style:{st};"
        f"src:url('{uri(FONTS_DIR / (fn + '.ttf'))}') format('truetype');}}"
        for fam, w, st, fn in specs
    )


def qr_svg(url: str) -> str:
    res = subprocess.run(
        ["qrencode", "-t", "SVG", "-m", "1", "--foreground=14161B", "--background=FFFFFF", "-o", "-", url],
        check=True,
        capture_output=True,
        text=True,
    )
    svg = res.stdout
    if "?>\n" in svg:
        svg = svg.split("?>\n", 1)[1]
    return svg.strip()


def oled_faces_svg() -> str:
    """Render the 6 SH1106 1.3-inch OLED expression states from make_paper_figures.py."""
    moods = ["idle", "curious", "happy", "working", "sleepy", "oops"]
    patterns = {
        "idle": ["  ##      ##  ", " ####    #### ", " ####    #### ", "  ##      ##  ", "              ", "   ########   "],
        "curious": [" ###      ##  ", "#####    ###  ", "#####     ##  ", " ###       #  ", "         ###  ", "      ##      "],
        "happy": [" ##        ## ", "##############", " ##        ## ", "              ", "  ##      ##  ", "   ########   "],
        "working": ["##############", "              ", "  ##  ##  ##  ", "  ##  ##  ##  ", "              ", "##  ##  ##  ##"],
        "sleepy": ["              ", " ###      ### ", "##############", "              ", "     ####     ", "              "],
        "oops": ["##  ##  ##  ##", " ##  ##  ##   ", "  ##      ##  ", " ##  ##  ##   ", "##  ##  ##  ##", "   ########   "],
    }
    parts = ['<div class="oled-strip">']
    for mood in moods:
        rows = patterns[mood]
        rects = []
        for r_i, row in enumerate(rows):
            for c_i, ch in enumerate(row):
                if ch == "#":
                    x = 8 + c_i * 6.0
                    y = 8 + r_i * 6.0
                    rects.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="4.8" height="4.8" rx="0.8" fill="#C4E0FF"/>')
        parts.append(
            '<div class="oled-item">'
            '<svg viewBox="0 0 100 52" width="100%" aria-label="' + mood + '">'
            '<rect x="1" y="1" width="98" height="50" rx="6" fill="#14161B" stroke="#3A404C" stroke-width="1.5"/>'
            + "".join(rects)
            + "</svg>"
            f"<span>{mood}</span></div>"
        )
    parts.append("</div>")
    return "".join(parts)


def footfall_svg() -> str:
    """Crisp phase-diagram SVG from presentation/source/out/footfall.json."""
    data = json.loads((DECK_OUT / "footfall.json").read_text(encoding="utf-8"))
    legs = ["LF", "LM", "LR", "RF", "RM", "RR"]
    gaits = [
        ("tripod", "Tripod (3 down)"),
        ("tetrapod", "Ripple / Tetrapod (4 down)"),
        ("wave", "Wave / Fallback (5 down)"),
    ]
    w, h = 760, 152
    panel_w = 220
    gap = 24
    x0 = 38
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" style="display:block">']
    for i, leg in enumerate(legs):
        y = 33 + i * 19.5 + 10
        out.append(f'<text x="0" y="{y:.1f}" font-size="13" font-weight="700" fill="#4B515C">{leg}</text>')

    for g_idx, (key, title) in enumerate(gaits):
        gx = x0 + g_idx * (panel_w + gap)
        out.append(f'<text x="{gx}" y="17" font-size="13" font-weight="700" fill="#14161B">{title}</text>')
        for i, leg in enumerate(legs):
            ly = 29 + i * 19.5
            out.append(f'<rect x="{gx}" y="{ly:.1f}" width="{panel_w}" height="12.5" rx="2.5" fill="#D2D7DF"/>')
            for a, b in data[key][leg]:
                sx = gx + a * panel_w
                sw = max(2.5, (b - a) * panel_w)
                out.append(f'<rect x="{sx:.1f}" y="{ly:.1f}" width="{sw:.1f}" height="12.5" rx="2.5" fill="#1F47B8"/>')
    out.append("</svg>")
    return "".join(out)


def gait_margins_svg() -> str:
    """Horizontal bar chart SVG built from margins.json (v3 vs v2 vs targets)."""
    m = json.loads((DECK / "gen" / "margins.json").read_text(encoding="utf-8"))
    rows = m["rows"]
    w = 780
    name_w = 126
    val_w = 56
    plot_w = w - name_w - val_w - 8
    scale = plot_w / 44.0

    y_cur = 22
    elems = []
    grid_elems = []
    for mm in (0, 10, 20, 30, 40):
        gx = name_w + mm * scale
        grid_elems.append(
            f'<line x1="{gx:.1f}" y1="18" x2="{gx:.1f}" y2="{{END_Y}}" stroke="#B3B9C2" stroke-width="1" stroke-opacity="0.6"/>'
        )
        grid_elems.append(
            f'<text x="{gx:.1f}" y="{{LBL_Y}}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#4B515C">{mm}{" mm" if mm == 40 else ""}</text>'
        )

    group_spans = {}
    cur_group = None
    for item in rows:
        if item[0] == "g":
            if cur_group is not None:
                group_spans[cur_group][1] = y_cur - 6
            cur_group = item[1]
            elems.append(
                f'<text x="{name_w}" y="{y_cur + 12}" font-size="12" font-weight="700" letter-spacing="0.5" fill="#4B515C">{item[1].upper()}</text>'
            )
            y_cur += 20
            group_spans[cur_group] = [y_cur - 2, y_cur, 25]
        else:
            _, label, v3, v2, target, _ = item
            elems.append(
                f'<text x="{name_w - 8}" y="{y_cur + 13}" text-anchor="end" font-size="13" font-weight="600" fill="#14161B">{label}</text>'
            )
            bar_col = "#1F47B8" if v3 >= target else "#C41E26"
            w3 = v3 * scale
            w2 = v2 * scale
            elems.append(f'<rect x="{name_w}" y="{y_cur + 2}" width="{w3:.1f}" height="10.5" rx="2.5" fill="{bar_col}"/>')
            elems.append(f'<rect x="{name_w}" y="{y_cur + 14}" width="{w2:.1f}" height="4.5" rx="1.5" fill="#8D95A1"/>')
            # Place numeric label cleanly with halo and nudge past dashed target line if overlapping
            tx = name_w + target * scale
            lx = name_w + max(w3, w2) + 6
            if abs(lx - tx) < 18 and lx < tx + 6:
                lx = tx + 6
            elems.append(
                f'<text x="{lx:.1f}" y="{y_cur + 12}" font-size="12.5" font-weight="700" '
                f'paint-order="stroke" stroke="#ECEEF1" stroke-width="4" fill="{bar_col}">{v3:.1f}</text>'
            )
            group_spans[cur_group][2] = target
            y_cur += 23

    if cur_group is not None:
        group_spans[cur_group][1] = y_cur - 2

    for y0, y1, tgt in group_spans.values():
        tx = name_w + tgt * scale
        elems.append(
            f'<line x1="{tx:.1f}" y1="{y0}" x2="{tx:.1f}" y2="{y1}" stroke="#14161B" stroke-width="1.8" stroke-dasharray="4 3"/>'
        )

    end_y = y_cur + 3
    total_h = end_y + 20
    grid_str = "".join(grid_elems).replace("{END_Y}", f"{end_y}").replace("{LBL_Y}", f"{end_y + 15}")
    return f'<svg viewBox="0 0 {w} {total_h}" width="100%" style="display:block">{grid_str}{"".join(elems)}</svg>'


def load_tof_svg(name: str) -> str:
    raw = (DECK / "gen" / name).read_text(encoding="utf-8")
    return raw.replace('width="560" height="560"', 'width="100%" height="100%"')


def build_html(scale_a1: bool = False) -> str:
    qr = qr_svg("https://github.com/neo6463/scuttle-crab")
    svg_a = load_tof_svg("A_600.svg")
    svg_b = load_tof_svg("B_600.svg")

    pins = [
        (487, 338, "1"),
        (478, 532, "2"),
        (561, 479, "3"),
        (577, 587, "4"),
        (657, 533, "4"),
        (622, 565, "5"),
        (444, 582, "6"),
        (412, 483, "6"),
        (482, 609, "7"),
        (561, 646, "8"),
        (566, 712, "9"),
    ]
    pin_html = "".join(
        f'<span class="pin" style="left:{(lx - 128) / 816 * 100:.2f}%;top:{(ty - 236) / 680 * 100:.2f}%">{num}</span>'
        for lx, ty, num in pins
    )

    page_rule = "@page { size: 594mm 841mm; margin: 0; }" if scale_a1 else "@page { size: 841mm 1189mm; margin: 0; }"
    body_wrap_style = (
        "width:594mm;height:841mm;overflow:hidden;position:relative;"
        if scale_a1
        else "width:841mm;height:1189mm;overflow:hidden;position:relative;"
    )
    poster_transform = "transform:scale(0.706302);transform-origin:top left;" if scale_a1 else ""

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SCUTTLE v3 — Academic Poster</title>
<style>
{font_css()}
{page_rule}
:root {{
  --paper: #DDE0E4;
  --card: #ECEEF1;
  --border: #C0C6D0;
  --ink: #14161B;
  --ink2: #4B515C;
  --chip: #D4D9E0;
  --red: #C41E26;
  --redt: #B31820;
  --blue: #1F47B8;
  --coral: #FF6B61;
  --sky: #8FB8F2;
  --glow: #C4E0FF;
  --snow: #F1F3F6;
  --mist: #B2B9C5;
  --night: #1D2129;
}}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  margin: 0;
  background: var(--paper);
  color: var(--ink);
  font-family: "Barlow", sans-serif;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}}
.page-wrap {{ {body_wrap_style} }}
.poster {{
  width: 841mm;
  height: 1189mm;
  padding: 14mm;
  background: var(--paper);
  display: flex;
  flex-direction: column;
  gap: 8mm;
  overflow: hidden;
  {poster_transform}
}}

/* HEADER HERO (174 mm) */
.hero {{
  position: relative;
  height: 174mm;
  background: var(--ink);
  color: var(--snow);
  border-radius: 6mm;
  overflow: hidden;
  display: flex;
  align-items: stretch;
  justify-content: space-between;
  padding: 11mm 13mm;
  flex-shrink: 0;
}}
.hero-bg {{
  position: absolute;
  right: 0;
  top: 0;
  width: 470mm;
  height: 100%;
  object-fit: cover;
  object-position: 55% 42%;
  opacity: 0.94;
}}
.hero-scrim {{
  position: absolute;
  inset: 0;
  background: linear-gradient(90deg, rgba(20,22,27,0.98) 0%, rgba(20,22,27,0.94) 52%, rgba(20,22,27,0.42) 76%, rgba(20,22,27,0.10) 100%);
}}
.hero-left {{
  position: relative;
  z-index: 2;
  width: 530mm;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}}
.hero-kicker {{
  font-size: 14.5pt;
  font-weight: 700;
  letter-spacing: 2.2px;
  text-transform: uppercase;
  color: var(--coral);
}}
.hero-title-row {{
  display: flex;
  align-items: baseline;
  gap: 7mm;
  margin-top: 2mm;
}}
.hero-brand {{
  font-family: "Barlow Condensed", sans-serif;
  font-size: 80pt;
  font-weight: 700;
  line-height: 0.9;
  letter-spacing: 2.5px;
  color: #FFFFFF;
  flex-shrink: 0;
}}
.hero-sub {{
  font-family: "Barlow", sans-serif;
  font-size: 24pt;
  font-weight: 600;
  line-height: 1.18;
  color: #E7ECF3;
}}
.hero-authors {{
  font-size: 16.5pt;
  line-height: 1.35;
  color: var(--mist);
  margin-top: 3mm;
}}
.hero-authors strong {{ color: #FFFFFF; font-weight: 600; }}
.hero-kpis {{
  display: flex;
  gap: 4.5mm;
  margin-top: 3mm;
}}
.hkpi {{
  background: rgba(255,255,255,0.09);
  border: 0.4mm solid rgba(255,255,255,0.18);
  border-radius: 3.5mm;
  padding: 3.4mm 5.4mm;
  display: flex;
  flex-direction: column;
}}
.hkpi-v {{
  font-family: "Barlow Condensed", sans-serif;
  font-size: 29pt;
  font-weight: 700;
  line-height: 1;
  color: #FFFFFF;
}}
.hkpi-l {{
  font-size: 12pt;
  color: var(--mist);
  margin-top: 1.4mm;
}}
.hero-right {{
  position: relative;
  z-index: 2;
  width: 245mm;
  display: flex;
  flex-direction: column;
  justify-content: flex-end;
  align-items: flex-end;
}}
.hero-speech {{
  background: rgba(20, 22, 27, 0.88);
  border: 0.5mm solid rgba(196, 224, 255, 0.5);
  border-radius: 3.8mm;
  padding: 4.8mm 6.2mm;
  max-width: 222mm;
}}
.hero-speech .lab {{
  font-size: 12pt;
  letter-spacing: 1.4px;
  color: var(--coral);
  margin-bottom: 1.4mm;
}}
.hero-speech .say {{
  font-family: "Pixelify Sans", sans-serif;
  font-size: 16.5pt;
  line-height: 1.26;
  color: var(--glow);
}}

/* 3-COLUMN BODY (925 mm) */
.grid {{
  flex: 1;
  min-height: 0;
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8.5mm;
}}
.col {{
  display: flex;
  flex-direction: column;
  gap: 9mm;
  min-height: 0;
}}
.card {{
  background: var(--card);
  border: 0.45mm solid var(--border);
  border-radius: 5mm;
  padding: 9.5mm 9.5mm;
  display: flex;
  flex-direction: column;
  gap: 6.8mm;
}}
.card.grow {{
  flex: 1;
  justify-content: flex-start;
}}
.sec-head {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 3mm;
  border-bottom: 0.6mm solid var(--border);
  padding-bottom: 3.5mm;
}}
.sec-title {{
  display: flex;
  align-items: center;
  gap: 3.8mm;
  font-family: "Barlow Condensed", sans-serif;
  font-size: 36.5pt;
  font-weight: 700;
  line-height: 1.02;
  letter-spacing: 0.3px;
}}
.bar {{
  width: 3.4mm;
  height: 10.4mm;
  border-radius: 1mm;
  background: var(--ink);
  flex-shrink: 0;
}}
.bar.r {{ background: var(--red); }}
.bar.b {{ background: var(--blue); }}
.badge {{
  font-size: 14.5pt;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.9px;
  padding: 1.8mm 4.4mm;
  border-radius: 99mm;
  background: var(--chip);
  color: var(--ink2);
  white-space: nowrap;
}}
.badge.ok {{ background: #D7E4FB; color: #163794; }}
.badge.lock {{ background: #F8D8DA; color: #9E141B; }}
.badge.sim {{ background: #D5ECE9; color: #145B56; }}

p.body {{ font-size: 24pt; line-height: 1.42; color: var(--ink); }}
p.small {{ font-size: 18.8pt; line-height: 1.38; color: var(--ink2); }}
.lab {{
  font-size: 15.6pt;
  font-weight: 700;
  letter-spacing: 1.2px;
  text-transform: uppercase;
  color: var(--ink2);
}}
.cr {{ color: var(--redt); }}
.cb {{ color: var(--blue); }}

/* VIEWPOINT + TABLES */
.two-img {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 5mm;
}}
.img-box {{
  background: #DFE3E8;
  border-radius: 3.2mm;
  overflow: hidden;
  border: 0.35mm solid var(--border);
}}
.img-box img {{
  width: 100%;
  height: 112mm;
  object-fit: cover;
  display: block;
}}
.img-cap {{
  padding: 3.4mm 4mm;
  font-size: 17pt;
  font-weight: 600;
  color: var(--ink2);
}}
.img-cap.cr {{ color: var(--redt); }}

table.tbl {{
  width: 100%;
  border-collapse: collapse;
  font-size: 19pt;
  line-height: 1.36;
  font-variant-numeric: tabular-nums;
}}
table.tbl th, table.tbl td {{
  padding: 4.5mm 3.2mm;
  text-align: left;
  border-bottom: 0.35mm solid #CBD1DA;
  vertical-align: top;
}}
table.tbl th {{
  font-weight: 700;
  color: var(--ink2);
  font-size: 15pt;
  text-transform: uppercase;
  letter-spacing: 0.6px;
  border-bottom: 0.55mm solid #AEB6C2;
}}
table.tbl tr.hl {{
  background: #DCE5F6;
  font-weight: 600;
}}

/* HYPOTHESES */
.hyps {{
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 4.8mm;
}}
.hcard {{
  background: #FFFFFF;
  border: 0.4mm solid var(--border);
  border-radius: 3.8mm;
  padding: 6.8mm 5.8mm;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 4mm;
}}
.hnum {{
  font-family: "Barlow Condensed", sans-serif;
  font-size: 62pt;
  font-weight: 700;
  line-height: 0.94;
  margin: 2mm 0;
}}
.hunit {{ font-size: 19pt; font-weight: 700; color: var(--ink); line-height: 1.24; }}

/* PIPELINE & HOMOGRAPHY */
.sens-row {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 3.6mm;
}}
.sens-box {{
  background: #FFFFFF;
  border: 0.35mm solid var(--border);
  border-radius: 2.8mm;
  padding: 4.8mm 4mm;
}}
.sens-box b {{ display: block; font-size: 18pt; }}
.sens-box span {{ font-size: 15pt; color: var(--ink2); }}
.lanes {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 5mm;
}}
.step {{
  background: #FFFFFF;
  border-radius: 2.8mm;
  padding: 5.6mm 5mm;
  border-left: 2mm solid var(--red);
  margin-bottom: 4.6mm;
}}
.step.b {{ border-left-color: var(--blue); }}
.step b {{ font-size: 18.6pt; display: inline-block; margin-right: 1.8mm; }}
.step span {{ font-size: 16.8pt; color: var(--ink2); }}

.homog-panel {{
  background: #FFFFFF;
  border: 0.4mm solid var(--border);
  border-radius: 3.8mm;
  padding: 6.4mm 6mm;
  display: flex;
  flex-direction: column;
  gap: 5.2mm;
}}
.side-diagram {{
  position: relative;
  width: 100%;
  aspect-ratio: 1820 / 335;
  background: #E8ECF1;
  border-radius: 2.5mm;
  overflow: hidden;
}}
.side-diagram img {{
  position: absolute;
  left: 0;
  top: 0;
  width: 100%;
  height: 89.552%;
}}
.side-diagram svg {{
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
}}
.eq-box {{
  background: var(--night);
  color: var(--snow);
  border-radius: 3.2mm;
  padding: 5.8mm 6mm;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 4mm;
}}
.eq-math {{
  font-size: 19.5pt;
  font-weight: 600;
  color: var(--glow);
  line-height: 1.35;
}}
.guard-row {{
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 3.8mm;
}}
.guard-box {{
  background: #F4F6F9;
  border: 0.35mm solid var(--border);
  border-radius: 2.8mm;
  padding: 4.8mm 4.6mm;
}}
.guard-box b {{ display: block; font-size: 17pt; color: var(--ink); }}
.guard-box span {{ font-size: 15.2pt; color: var(--ink2); line-height: 1.3; display: block; margin-top: 1.2mm; }}

/* RIDDLE MODE */
.riddle-top {{
  display: grid;
  grid-template-columns: 1.08fr 1fr;
  gap: 5mm;
  align-items: center;
}}
.det-wrap {{
  position: relative;
  min-width: 0;
  width: 100%;
  height: auto;
  border-radius: 3.2mm;
  overflow: hidden;
  background: var(--ink);
  aspect-ratio: 16 / 9;
}}
.det-wrap img {{
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}}
.det-box {{
  position: absolute;
  left: 63.6%;
  top: 18.6%;
  width: 19.5%;
  height: 30.5%;
  border: 0.9mm solid var(--coral);
  border-radius: 1.2mm;
}}
.det-tag {{
  position: absolute;
  left: 63.6%;
  top: 10.5%;
  background: var(--coral);
  color: var(--ink);
  font-size: 14pt;
  font-weight: 700;
  padding: 0.8mm 2.6mm;
  border-radius: 1.2mm;
}}
.det-cap {{
  position: absolute;
  left: 2.5mm;
  top: 2.5mm;
  background: rgba(20,22,27,0.82);
  color: #FFFFFF;
  font-size: 13.5pt;
  padding: 1.1mm 2.8mm;
  border-radius: 1.5mm;
}}
.oled-card {{
  min-width: 0;
  background: var(--ink);
  color: var(--snow);
  border-radius: 3.5mm;
  padding: 5.6mm 5.8mm;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 3.4mm;
}}
.oled-card .lab {{ color: var(--coral); }}
.oled-card .say {{
  font-family: "Pixelify Sans", sans-serif;
  font-size: 18.2pt;
  line-height: 1.32;
  color: var(--glow);
}}
.oled-card .small {{ color: var(--mist); font-size: 15.2pt; }}
.pills {{ display: flex; flex-wrap: wrap; gap: 2.8mm; }}
.pill {{
  font-size: 15.5pt;
  font-weight: 600;
  padding: 1.8mm 4.2mm;
  border-radius: 99mm;
  background: var(--chip);
  color: var(--ink);
}}
.oled-strip {{
  display: grid;
  grid-template-columns: repeat(6, 1fr);
  gap: 4mm;
}}
.oled-item {{ text-align: center; }}
.oled-item span {{
  display: block;
  font-size: 15.5pt;
  font-weight: 600;
  color: var(--ink2);
  margin-top: 1.6mm;
}}

/* GROUND SENSE SWATCHES */
.swatches {{
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 4mm;
}}
.sw img {{
  width: 100%;
  height: 54mm;
  object-fit: cover;
  border-radius: 2.5mm;
  display: block;
  margin-bottom: 2.2mm;
}}
.sw b {{ display: block; font-size: 17.5pt; }}
.sw span {{ display: block; font-size: 14.8pt; color: var(--blue); font-weight: 600; line-height: 1.26; }}

/* VERSIONS + CUTAWAY */
.vers {{
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 4.5mm;
}}
.ver {{
  background: #FFFFFF;
  border: 0.35mm solid var(--border);
  border-radius: 3.2mm;
  padding: 5mm 5mm;
}}
.ver img {{
  width: 100%;
  height: 76mm;
  object-fit: contain;
  display: block;
}}
.ver-mass {{
  font-family: "Barlow Condensed", sans-serif;
  font-size: 35pt;
  font-weight: 700;
  line-height: 1;
}}
.mbar {{
  height: 3.5mm;
  border-radius: 1mm;
  background: var(--blue);
  margin: 2mm 0;
}}
.inside-grid {{
  display: grid;
  grid-template-columns: 1.18fr 1fr;
  gap: 5.2mm;
  align-items: center;
}}
.open-wrap {{
  position: relative;
  border-radius: 3.2mm;
  overflow: hidden;
  background: #D6DAE0;
}}
.open-wrap img {{ width: 100%; display: block; }}
.pin {{
  position: absolute;
  transform: translate(-50%, -50%);
  width: 7.4mm;
  height: 7.4mm;
  border-radius: 50%;
  background: var(--red);
  color: #FFFFFF;
  font-size: 12.8pt;
  font-weight: 700;
  display: flex;
  align-items: center;
  justify-content: center;
  border: 0.45mm solid #FFFFFF;
}}
.legend-list {{
  display: flex;
  flex-direction: column;
  gap: 3.6mm;
}}
.leg-item {{
  display: flex;
  align-items: center;
  gap: 3mm;
  font-size: 16.8pt;
  line-height: 1.28;
}}
.leg-num {{
  width: 6.8mm;
  height: 6.8mm;
  border-radius: 50%;
  background: var(--red);
  color: #FFFFFF;
  font-size: 12.8pt;
  font-weight: 700;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}}
.hw-dark-pair {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 4.5mm;
}}
.dark-mini {{
  position: relative;
  border-radius: 3.2mm;
  overflow: hidden;
  background: var(--ink);
  height: 105mm;
}}
.dark-mini img {{
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
  opacity: 0.90;
}}
.dark-mini .ov {{
  position: absolute;
  inset: 0;
  background: linear-gradient(0deg, rgba(20,22,27,0.92) 0%, rgba(20,22,27,0.22) 55%, rgba(20,22,27,0.05) 100%);
  padding: 4.6mm 5mm;
  display: flex;
  flex-direction: column;
  justify-content: flex-end;
}}
.dark-mini b {{ color: #FFFFFF; font-size: 18pt; }}
.dark-mini span {{ color: var(--mist); font-size: 15pt; }}

.plates-bar {{
  background: #FFFFFF;
  border: 0.35mm solid var(--border);
  border-radius: 3.2mm;
  padding: 5mm 5.2mm;
  display: grid;
  grid-template-columns: 92mm 1fr;
  gap: 5mm;
  align-items: center;
}}
.plates-bar img {{
  width: 100%;
  height: 58mm;
  object-fit: contain;
  display: block;
}}

/* TOF & GAITS */
.check-kpis {{
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 3.6mm;
}}
.ck {{
  background: #FFFFFF;
  border: 0.35mm solid var(--border);
  border-radius: 2.8mm;
  padding: 4.6mm 3.2mm;
  text-align: center;
}}
.ck b {{
  font-family: "Barlow Condensed", sans-serif;
  font-size: 34pt;
  display: block;
  line-height: 1;
}}
.ck span {{ font-size: 15pt; color: var(--ink2); }}
.tof-pair {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 5mm;
}}
.tof-box {{
  background: #FFFFFF;
  border: 0.35mm solid var(--border);
  border-radius: 3.2mm;
  padding: 5.5mm 4.8mm;
  text-align: center;
}}
.tof-ring {{
  position: relative;
  width: 90mm;
  height: 90mm;
  margin: 2.8mm auto;
}}
.tof-ring img.robot-top {{
  position: absolute;
  left: 40.9%;
  top: 40.2%;
  width: 18.2%;
  height: 19.6%;
}}
.tof-stat {{
  font-family: "Barlow Condensed", sans-serif;
  font-size: 29pt;
  font-weight: 700;
  color: var(--redt);
}}
.tof-stat.ok {{ color: var(--blue); }}

.tripod-banner {{
  position: relative;
  border-radius: 3.2mm;
  overflow: hidden;
  background: var(--ink);
  height: 72mm;
  display: flex;
  align-items: center;
}}
.tripod-banner img {{
  position: absolute;
  right: 0;
  top: 0;
  width: 68%;
  height: 100%;
  object-fit: cover;
  object-position: 62% 52%;
}}
.tripod-banner .scrim {{
  position: absolute;
  inset: 0;
  background: linear-gradient(90deg, #14161B 0%, #14161B 38%, rgba(20,22,27,0.15) 100%);
}}
.tripod-txt {{
  position: relative;
  z-index: 2;
  padding: 5.5mm 6.5mm;
  color: #FFFFFF;
  width: 62%;
}}
.tripod-txt .big {{
  font-family: "Barlow Condensed", sans-serif;
  font-size: 48pt;
  font-weight: 700;
  line-height: 0.95;
}}
.chart-key {{
  display: flex;
  align-items: center;
  gap: 5.8mm;
  font-size: 15.8pt;
  color: var(--ink2);
}}
.kswatch {{ display: inline-block; width: 6mm; height: 3mm; border-radius: 0.8mm; margin-right: 1.5mm; vertical-align: middle; }}

/* MUJOCO DIGITAL TWIN + STATUS & REFS */
.sim-box {{
  background: #FFFFFF;
  border: 0.4mm solid var(--border);
  border-radius: 3.5mm;
  padding: 5.6mm 5.6mm;
  display: flex;
  flex-direction: column;
  gap: 4.5mm;
}}
.sim-box img.wide-plot {{
  width: 100%;
  height: auto;
  aspect-ratio: 2100 / 630;
  object-fit: contain;
  display: block;
  background: #FFFFFF;
  border-radius: 2mm;
}}
.sim-box img.gait-plot-full {{
  width: 100%;
  height: 100mm;
  object-fit: contain;
  display: block;
  background: #FFFFFF;
  border: 0.3mm solid #E1E5EC;
  border-radius: 2.4mm;
}}
.sim-metrics {{
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 3.6mm;
}}
.sm {{
  background: #F4F6F9;
  border: 0.3mm solid var(--border);
  border-radius: 2.4mm;
  padding: 3.8mm 4mm;
}}
.sm b {{ display: block; font-size: 19pt; color: #145B56; }}
.sm span {{ font-size: 14.4pt; color: var(--ink2); line-height: 1.28; display: block; margin-top: 0.8mm; }}

.status-cols {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 5.2mm;
}}
.st-list {{
  list-style: none;
  display: flex;
  flex-direction: column;
  gap: 3.4mm;
}}
.st-list li {{
  font-size: 17.5pt;
  line-height: 1.35;
  padding-left: 5.8mm;
  position: relative;
}}
.st-list li::before {{
  content: "✓";
  position: absolute;
  left: 0;
  font-weight: 700;
  color: var(--blue);
}}
.st-list.pending li::before {{
  content: "○";
  color: var(--redt);
}}
.refs {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 2.2mm 5mm;
  font-size: 14.8pt;
  line-height: 1.38;
  color: var(--ink2);
}}

/* FOOTER (44 mm) */
.footer {{
  height: 44mm;
  background: var(--ink);
  color: var(--snow);
  border-radius: 5mm;
  padding: 4.5mm 9mm;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8mm;
  flex-shrink: 0;
}}
.foot-left {{
  display: flex;
  align-items: center;
  gap: 5.5mm;
}}
.foot-face {{
  width: 50mm;
  height: 30mm;
  border-radius: 2.8mm;
  object-fit: cover;
  object-position: center 62%;
  border: 0.4mm solid #343B48;
}}
.foot-right {{
  display: flex;
  align-items: center;
  gap: 5.5mm;
}}
.qr-box {{
  background: #FFFFFF;
  padding: 1.8mm;
  border-radius: 2.2mm;
  width: 30mm;
  height: 30mm;
  display: flex;
  align-items: center;
  justify-content: center;
}}
.qr-box svg {{ width: 100%; height: 100%; display: block; }}
</style>
</head>
<body>
<div class="page-wrap">
<div class="poster">

  <!-- TOP HERO BANNER -->
  <header class="hero">
    <img class="hero-bg" src="{uri(DECK_ASSETS / 'cover_poster.webp')}" alt="SCUTTLE v3 robot">
    <div class="hero-scrim"></div>
    <div class="hero-left">
      <div>
        <div class="hero-kicker">Central Asian University · Computer Vision (Category B: Robotics &amp; Embodied Vision)</div>
        <div class="hero-title-row">
          <div class="hero-brand">SCUTTLE</div>
          <div class="hero-sub">A Low-Cost Hexapod Robot for Low-Viewpoint Object Riddling and Proactive Visual Terrain-Adaptive Locomotion</div>
        </div>
        <div class="hero-authors">
          <strong>Mirkomol Mirjalolov</strong> (230696) &nbsp;·&nbsp;
          <strong>Maksat Kendjebekov</strong> (230571) &nbsp;·&nbsp;
          <strong>Rustam Ismailov</strong> (230219) &nbsp;|&nbsp;
          Supervisor: <strong>Ibragim Atadjanov</strong> &nbsp;|&nbsp; Tashkent, Uzbekistan · Dec 2026
        </div>
      </div>
      <div class="hero-kpis">
        <div class="hkpi"><span class="hkpi-v">832.2 g</span><span class="hkpi-l">v3 Spider Mass (−31% vs v1)</span></div>
        <div class="hkpi"><span class="hkpi-v">12 DOF</span><span class="hkpi-l">6 Identical Pods · 12× MG90S</span></div>
        <div class="hkpi"><span class="hkpi-v">0 / 633</span><span class="hkpi-l">CAD Static Interferences</span></div>
        <div class="hkpi"><span class="hkpi-v">37.0 / 39.4 mm</span><span class="hkpi-l">Tripod / Wave Margin</span></div>
        <div class="hkpi"><span class="hkpi-v">297° → 79°</span><span class="hkpi-l">Layout-B ToF Blind Arc</span></div>
      </div>
    </div>
    <div class="hero-right">
      <div class="hero-speech">
        <div class="lab">Riddle Mode Example (Target: Cat)</div>
        <div class="say">“On my left, about a metre away: a ginger creature with four legs that sleeps a lot.”</div>
      </div>
    </div>
  </header>

  <!-- THREE-COLUMN CONTENT -->
  <main class="grid">

    <!-- COLUMN 1: MOTIVATION, HYPOTHESES & ARCHITECTURE -->
    <div class="col">
      <section class="card">
        <div class="sec-head">
          <div class="sec-title"><span class="bar r"></span>1. Low-Viewpoint Motivation &amp; Gap</div>
          <span class="badge">Embodied Vision</span>
        </div>
        <p class="body">
          A single forward camera <strong>11.3 cm above ground</strong> drives both <strong>Riddle Mode</strong> (semantic object guessing) and <strong>Ground Sense</strong> (proactive terrain-adaptive walking). Proprioception cannot tell a sleeping cat from a chair before collision, nor loose sand from paving before feet slip or sink.
        </p>
        <div class="two-img">
          <div class="img-box">
            <img src="{uri(DECK_OUT / 'room_person.png')}" alt="Standing person viewpoint">
            <div class="img-cap">Standing Person View (COCO-like)</div>
          </div>
          <div class="img-box">
            <img src="{uri(DECK_OUT / 'room_robot.png')}" alt="SCUTTLE 113 mm viewpoint">
            <div class="img-cap cr">SCUTTLE View · 113 mm Up</div>
          </div>
        </div>
        <table class="tbl">
          <thead><tr><th>Prior Work</th><th>Contribution</th><th>Gap Addressed by SCUTTLE</th></tr></thead>
          <tbody>
            <tr><td>Farhadi '09 [1]; Lampert '09 [2]</td><td>Attribute-based object descriptions</td><td>Disembodied still photos; no low viewpoint</td></tr>
            <tr><td>Mao et al. '16 [3]</td><td>Listener comprehension evaluation</td><td>May name target; no embedded Pi 5 speech</td></tr>
            <tr><td>RUGD '19 [4]</td><td>Robot RGB outdoor terrain dataset</td><td>Wheeled robot; labels do not modulate gait</td></tr>
            <tr><td>Kumar et al. RMA '21 [5]</td><td>Proprioceptive gait adaptation</td><td>Blind controller; reacts only after foot slip</td></tr>
            <tr class="hl"><td>SCUTTLE v3 (Ours)</td><td>Single-stream riddles + look-ahead gait</td><td>Unified Pi 5 loop on verified 832.2 g hexapod</td></tr>
          </tbody>
        </table>
      </section>

      <section class="card">
        <div class="sec-head">
          <div class="sec-title"><span class="bar"></span>2. Falsifiable Hypotheses &amp; Targets</div>
          <span class="badge lock">Protocol Locked</span>
        </div>
        <div class="hyps">
          <div class="hcard">
            <div>
              <div class="lab cr">H1 · See (RQa)</div>
              <div class="hnum cr">0.60</div>
              <div class="hunit">mAP@0.5 at ≥ 8 Hz (Pi 5)</div>
            </div>
            <p class="small">Low-view fine-tuned YOLO11n INT8 outperforms COCO-only weights on 1,500 held-out frames.</p>
          </div>
          <div class="hcard">
            <div>
              <div class="lab cr">H2 · Describe (RQb)</div>
              <div class="hnum cr">70%</div>
              <div class="hunit">Solved ≤ 2 Clues (0% Leak)</div>
            </div>
            <p class="small">≤ 10% wrong-object riddles in a blind randomised study with ≥ 20 human listeners.</p>
          </div>
          <div class="hcard">
            <div>
              <div class="lab cb">H3 · Sense &amp; Adapt</div>
              <div class="hnum cb">0.85</div>
              <div class="hunit">Terrain Macro-F1 (RQc–d)</div>
            </div>
            <p class="small">≤ 10 pt drop on unseen carpet; camera-switched gait beats fixed tripod on sand &amp; grass.</p>
          </div>
        </div>
      </section>

      <section class="card grow">
        <div class="sec-head">
          <div class="sec-title"><span class="bar b"></span>3. Dual-Branch Pi 5 Architecture</div>
          <span class="badge">Paper Fig. 2</span>
        </div>
        <div class="sens-row">
          <div class="sens-box"><b>Forward Cam</b><span>640×480 @ 10–15 fps</span></div>
          <div class="sens-box"><b>MPU-6050 IMU</b><span>Roll/Pitch 100 Hz</span></div>
          <div class="sens-box"><b>3× VL53L1X ToF</b><span>L / R / Rear (8° up)</span></div>
          <div class="sens-box"><b>Servo Bus</b><span>12× MG90S · 500 ms WD</span></div>
        </div>
        <div class="lanes">
          <div>
            <div class="lab cr" style="margin-bottom:2mm">Branch 1 · Riddle Mode</div>
            <div class="step"><b>1. Detect</b><span>YOLO11n INT8 320×320 (≤140 ms)</span></div>
            <div class="step"><b>2. Track</b><span>Greedy IoU ≥ 0.3, 5-frame vote</span></div>
            <div class="step"><b>3. Localise</b><span>Eq. (1) IMU ground homography</span></div>
            <div class="step"><b>4. Fuse</b><span>Attribute card + HSV hue + side</span></div>
            <div class="step"><b>5. Express</b><span>2 clues (10 s), Piper TTS + OLED</span></div>
          </div>
          <div>
            <div class="lab cb" style="margin-bottom:2mm">Branch 2 · Ground Sense</div>
            <div class="step b"><b>1. Crop</b><span>Bottom band (1–2 steps ahead)</span></div>
            <div class="step b"><b>2. Classify</b><span>MobileNetV3-Small (5 surfaces)</span></div>
            <div class="step b"><b>3. Confirm</b><span>IMU vibration + 1 s vote</span></div>
            <div class="step b"><b>4. Map</b><span>Select gait or Wave fallback</span></div>
            <div class="step b"><b>5. Actuate</b><span>6 V servo rail, LM/RM ±45°</span></div>
          </div>
        </div>

        <div class="homog-panel">
          <div class="lab">Metric Range From Single Ground-Plane Ray (Paper Eq. 1)</div>
          <div class="side-diagram">
            <img src="{uri(DECK_ASSETS / 'room_side_c.webp')}" alt="Side geometry">
            <svg viewBox="0 0 1820 335" preserveAspectRatio="none">
              <line x1="20" y1="260.4" x2="1790" y2="260.4" stroke="#B3B9C2" stroke-width="2.5"/>
              <line x1="288.3" y1="111.8" x2="1780" y2="111.8" stroke="#4B515C" stroke-width="2.2" stroke-dasharray="9 7"/>
              <line x1="288.3" y1="111.8" x2="631.6" y2="260.4" stroke="#1F47B8" stroke-width="3" stroke-dasharray="9 7"/>
              <line x1="288.3" y1="111.8" x2="1603.3" y2="260.4" stroke="#C41E26" stroke-width="4.5"/>
              <line x1="288.3" y1="292" x2="1603.3" y2="292" stroke="#14161B" stroke-width="3"/>
              <line x1="288.3" y1="278" x2="288.3" y2="306" stroke="#14161B" stroke-width="3"/>
              <line x1="1603.3" y1="278" x2="1603.3" y2="306" stroke="#14161B" stroke-width="3"/>
              <circle cx="288.3" cy="111.8" r="8" fill="#C41E26" stroke="#FFFFFF" stroke-width="2.5"/>
              <circle cx="1603.3" cy="260.4" r="8" fill="#C41E26" stroke="#FFFFFF" stroke-width="2.5"/>
              <circle cx="631.6" cy="260.4" r="7" fill="#1F47B8" stroke="#FFFFFF" stroke-width="2.5"/>
              <text x="44" y="82" font-size="26" font-weight="700" fill="#14161B">Lens h = 113 mm</text>
              <text x="588" y="138" font-size="25" font-weight="700" paint-order="stroke" stroke="#E8ECF1" stroke-width="6" fill="#C41E26">6.45°</text>
              <text x="656" y="246" font-size="24" font-weight="700" paint-order="stroke" stroke="#ECEEF1" stroke-width="6" fill="#1F47B8">Floor in view: 261 mm</text>
              <text x="946" y="326" text-anchor="middle" font-size="26" font-weight="700" fill="#14161B">1.00 m target range</text>
            </svg>
          </div>
          <div class="eq-box">
            <div class="eq-math">
              d<sub>b</sub> = R<sub>bc</sub> K<sup>−1</sup> p &nbsp;|&nbsp;
              s = −h / (n · d<sub>b</sub>) &nbsp;|&nbsp;
              P<sub>b</sub> = s d<sub>b</sub> + t<sub>bc</sub>
            </div>
            <div style="font-size:12pt;color:#B2B9C5;text-align:right;line-height:1.28">
              <strong>n = R(φ, θ) [0, 0, 1]<sup>T</sup></strong><br>
              α = 0.98 complementary IMU filter
            </div>
          </div>
        </div>
        <div class="guard-row">
          <div class="guard-box"><b>Stereo Baseline</b><span>2× OV9281 · 52 mm global shutter</span></div>
          <div class="guard-box"><b>Fail-Safe Watchdog</b><span>500 ms command timeout → neutral</span></div>
          <div class="guard-box"><b>Ground Hysteresis</b><span>1 s majority vote + IMU confirm</span></div>
        </div>
      </section>
    </div>

    <!-- COLUMN 2: RIDDLE MODE, GROUND SENSE & SCUTTLE V3 HARDWARE -->
    <div class="col">
      <section class="card">
        <div class="sec-head">
          <div class="sec-title"><span class="bar r"></span>4. Riddle Mode &amp; SH1106 OLED</div>
          <span class="badge">12 COCO Classes</span>
        </div>
        <div class="riddle-top">
          <div class="det-wrap">
            <img src="{uri(DECK_ASSETS / 'room_witness.webp')}" alt="Low-view detection of cat">
            <div class="det-box"></div>
            <div class="det-tag">cat · 0.91</div>
            <div class="det-cap">Witness view · 113 mm eye</div>
          </div>
          <div class="oled-card">
            <div class="lab">Live Clue Synthesis + Lexical Guard</div>
            <div class="say">“On my left, about a metre away: a ginger creature with four legs that sleeps a lot.”</div>
            <div class="say" style="color:#FFFFFF;font-size:12pt">10 s later → “It purrs when you stroke it.”</div>
            <p class="small">Blocks class name &amp; synonyms. Low confidence triggers: <span style="color:#C4E0FF">“Not sure yet, let me look closer.”</span></p>
          </div>
        </div>
        <div class="pills">
          <span class="pill">person</span><span class="pill">cat</span><span class="pill">dog</span><span class="pill">bird</span>
          <span class="pill">chair</span><span class="pill">bench</span><span class="pill">bottle</span><span class="pill">cup</span>
          <span class="pill">sports ball</span><span class="pill">backpack</span><span class="pill">potted plant</span><span class="pill">bicycle</span>
        </div>
        {oled_faces_svg()}
      </section>

      <section class="card">
        <div class="sec-head">
          <div class="sec-title"><span class="bar b"></span>5. Ground Sense Terrain-to-Gait Map</div>
          <span class="badge">Paper Table II</span>
        </div>
        <div class="swatches">
          <div class="sw"><img src="{uri(DECK_ASSETS / 'sw_paving.webp')}" alt="Paving"><b>Paving</b><span>Tripod · fast, low</span></div>
          <div class="sw"><img src="{uri(DECK_ASSETS / 'sw_tile.webp')}" alt="Tile"><b>Tile</b><span>Short tripod · anti-slip</span></div>
          <div class="sw"><img src="{uri(DECK_ASSETS / 'sw_grass.webp')}" alt="Grass"><b>Grass</b><span>High tripod · clears blades</span></div>
          <div class="sw"><img src="{uri(DECK_ASSETS / 'sw_gravel.webp')}" alt="Gravel"><b>Gravel</b><span>Ripple (4 down) · steady</span></div>
          <div class="sw"><img src="{uri(DECK_ASSETS / 'sw_sand.webp')}" alt="Sand"><b>Sand / Unsure</b><span>Wave (5 down) · fallback</span></div>
        </div>
        {footfall_svg()}
      </section>

      <section class="card grow">
        <div class="sec-head">
          <div class="sec-title"><span class="bar"></span>6. SCUTTLE v3 Spider Mechanics</div>
          <span class="badge ok">CAD Complete</span>
        </div>
        <div class="vers">
          <div class="ver">
            <img src="{uri(DECK_OUT / 'ver_v1.png')}" alt="v1">
            <div class="lab">v1 · Octagonal Tub</div>
            <div class="ver-mass">1,214 g</div>
            <div class="mbar" style="width:100%;background:#8D95A1"></div>
            <p class="small">150×125 mm (~1.3 L)</p>
          </div>
          <div class="ver">
            <img src="{uri(DECK_OUT / 'ver_v2.png')}" alt="v2">
            <div class="lab">v2 · Beetle Shell</div>
            <div class="ver-mass">866.6 g</div>
            <div class="mbar" style="width:71%;background:#8D95A1"></div>
            <p class="small">0.38 L (−71% vol)</p>
          </div>
          <div class="ver">
            <img src="{uri(DECK_OUT / 'ver_v3.png')}" alt="v3">
            <div class="lab cb">v3 · Spider Legs</div>
            <div class="ver-mass cb">832.2 g</div>
            <div class="mbar" style="width:69%"></div>
            <p class="small">62 mm lift · 45.4 mm clear</p>
          </div>
        </div>
        <div class="inside-grid">
          <div class="open-wrap">
            <img src="{uri(DECK_ASSETS / 'open_c.webp')}" alt="Inside SCUTTLE v3">
            {pin_html}
          </div>
          <div class="legend-list">
            <div class="leg-item"><span class="leg-num">1</span><span>Removable PETG dome shell</span></div>
            <div class="leg-item"><span class="leg-num">2</span><span>Raspberry Pi 5 + Active Cooler</span></div>
            <div class="leg-item"><span class="leg-num">3</span><span>18650 Li-ion cell (Keystone 1042)</span></div>
            <div class="leg-item"><span class="leg-num">4</span><span>2× OV9281 stereo (52 mm baseline)</span></div>
            <div class="leg-item"><span class="leg-num">5</span><span>1.3" SH1106 I2C OLED display</span></div>
            <div class="leg-item"><span class="leg-num">6</span><span>3× VL53L1X ToF windows (L/R/B)</span></div>
            <div class="leg-item"><span class="leg-num">7</span><span>Updated v3 tray (18 CSK holes)</span></div>
            <div class="leg-item"><span class="leg-num">8</span><span>Static hip_mount (zero wire flex)</span></div>
            <div class="leg-item"><span class="leg-num">9</span><span>12× MG90S + dual 623ZZ bearings</span></div>
          </div>
        </div>
        <div class="hw-dark-pair">
          <div class="dark-mini">
            <img src="{uri(DECK_ASSETS / 'pod_poster.webp')}" alt="Spider pod X-ray">
            <div class="ov">
              <b>89.8 g / Pod · 45 Parts (×6 Identical)</b>
              <span>Double-supported horn + 623ZZ bearing clevis</span>
            </div>
          </div>
          <div class="dark-mini">
            <img src="{uri(RENDERS_V3 / 'climbing.png')}" alt="50 mm step climb">
            <div class="ov">
              <b>62.0 mm Lift · Clean 50 mm Step-Up</b>
              <span>49.9 mm foot height at +58° lift (x = 121.9 mm)</span>
            </div>
          </div>
        </div>
        <div class="plates-bar">
          <img src="{uri(DECK_OUT / 'plates.png')}" alt="8 Snapmaker U1 print plates">
          <div>
            <div class="lab">Snapmaker U1 Print Schedule (Plates E–M)</div>
            <p class="small" style="margin-top:1mm">
              <strong>66 printed parts</strong> (20 watertight types) on <strong>8× 270×270 mm beds</strong>: 346.2 g PETG (5 colours) + 6.3 g TPU 95A feet. 0.2 mm layers, 3 perimeters, 30% gyroid infill.
            </p>
          </div>
        </div>
      </section>
    </div>

    <!-- COLUMN 3: VERIFIED RESULTS, MUJOCO TWIN, STATUS & REFERENCES -->
    <div class="col">
      <section class="card">
        <div class="sec-head">
          <div class="sec-title"><span class="bar"></span>7. CAD Checks &amp; ToF Coverage Study</div>
          <span class="badge ok">Verified</span>
        </div>
        <div class="check-kpis">
          <div class="ck"><b>0 / 633</b><span>Static pairs overlap</span></div>
          <div class="ck"><b>0.000 mm³</b><span>30 joint sweeps</span></div>
          <div class="ck"><b>20 / 20</b><span>Watertight STLs</span></div>
          <div class="ck"><b>15 / 15</b><span>Valid STEP solids</span></div>
        </div>
        <div class="tof-pair">
          <div class="tof-box">
            <div class="lab">Layout A · 3× Front Low (v1)</div>
            <div class="tof-ring">{svg_a}<img class="robot-top" src="{uri(DECK_ASSETS / 'top_s.webp')}" alt="top"></div>
            <div class="tof-stat">297° Blind · 39.6% Occl.</div>
            <p class="small">18% coverage (75°) · floor hit 277 mm</p>
          </div>
          <div class="tof-box">
            <div class="lab cb">Layout B · Rear + L/R 8° Up (v3)</div>
            <div class="tof-ring">{svg_b}<img class="robot-top" src="{uri(DECK_ASSETS / 'top_s.webp')}" alt="top"></div>
            <div class="tof-stat ok">79° Blind · 0.35% Occl.</div>
            <p class="small">32% (75°) / 41% (110°) · floor 3,224 mm</p>
          </div>
        </div>
      </section>

      <section class="card">
        <div class="sec-head">
          <div class="sec-title"><span class="bar b"></span>8. Quasi-Static Gaits &amp; Fault Tolerance</div>
          <span class="badge ok">Paper Table IV</span>
        </div>
        <div class="tripod-banner">
          <img src="{uri(DECK_ASSETS / 'tripod_poster.webp')}" alt="Tripod stability polygon">
          <div class="scrim"></div>
          <div class="tripod-txt">
            <div class="lab" style="color:var(--sky)">6-Leg Tripod · COM Margin</div>
            <div class="big">37.0 mm <span style="font-size:14pt;font-weight:500">min (target 25)</span></div>
            <div style="font-size:12pt;color:#D4DCE8;margin-top:1.5mm">
              73.3 mm/s · 39% static / 50% dynamic stall · Wave: 39.4 mm @ 40% stall
            </div>
          </div>
        </div>
        <div class="chart-key">
          <span><span class="kswatch" style="background:#1F47B8"></span>v3 ≥ target</span>
          <span><span class="kswatch" style="background:#C41E26"></span>v3 &lt; target (positive)</span>
          <span><span class="kswatch" style="background:#8D95A1"></span>v2 baseline</span>
          <span>¦ Group target (25 / 15 / 12 mm)</span>
        </div>
        {gait_margins_svg()}
        <p class="small">
          <strong>Trade-Off:</strong> LM/RM software yaw clamped to <strong>±45°</strong>. 6-leg gaits &amp; 4-leg crawl (14.5 mm @ 16 mm/s, +23% vs v2) beat targets within ≤40% static stall; corner-leg-loss modes remain positive (4.9–9.0 mm) at 56–58% static torque.
        </p>
      </section>

      <section class="card grow">
        <div class="sec-head">
          <div class="sec-title"><span class="bar"></span>9. MuJoCo Digital Twin, Status &amp; Refs</div>
          <span class="badge sim">Sim + CAD</span>
        </div>
        <div class="sim-box">
          <div class="lab" style="color:#145B56">MuJoCo Physics &amp; OV9281 Stereo Validation (Simulation)</div>
          <img class="wide-plot" src="{uri(SIM_RESULTS / 'stereo_depth_validation.png')}" alt="MuJoCo StereoSGBM depth vs GT">
          <img class="gait-plot-full" src="{uri(SIM_RESULTS / 'gait_validation.png')}" alt="MuJoCo adaptive gait stance slip validation">
          <div class="sim-metrics">
            <div class="sm"><b>0.0445 m MAE</b><span>StereoSGBM (92.3% δ&lt;1.25)</span></div>
            <div class="sm"><b>−54% / −61%</b><span>Stance slip (tile_short / wave)</span></div>
            <div class="sm"><b>0 / 12 Leaks</b><span>Riddle cards · 100% sim terrain</span></div>
          </div>
        </div>
        <div class="status-cols">
          <div>
            <div class="lab cb" style="margin-bottom:1.5mm">Verified (CAD &amp; Simulation)</div>
            <ul class="st-list">
              <li>v3 B-rep, 633 static checks, 20 STLs, 15 STEPs</li>
              <li>10-config gait &amp; ToF ray-cast trade study</li>
              <li>832.1 g MuJoCo/MJX twin + stereo/ToF/IMU</li>
            </ul>
          </div>
          <div>
            <div class="lab cr" style="margin-bottom:1.5mm">Pending Physical Build &amp; Trials</div>
            <ul class="st-list pending">
              <li>Print plates E–M; mount servo &amp; 5 V/5 A boards</li>
              <li><strong>RQa–b:</strong> 1,500-frame capture + ≥20-user study</li>
              <li><strong>RQc–d:</strong> MobileNetV3 (carpet) + 10×3 m walks</li>
            </ul>
          </div>
        </div>
        <div>
          <div class="lab" style="margin-bottom:1.2mm">References (IEEE Paper [1]–[15])</div>
          <div class="refs">
            <div>[1] Farhadi et al., <i>CVPR</i> 2009 (Attributes)<br>[2] Lampert et al., <i>CVPR</i> 2009 (Zero-shot)<br>[3] Mao et al., <i>CVPR</i> 2016 (Referring expr.)<br>[4] Wigness et al., <i>IROS</i> 2019 (RUGD)<br>[5] Kumar et al., <i>RSS</i> 2021 (RMA)<br>[6] Lin et al., <i>ECCV</i> 2014 (MS COCO)<br>[7] Jocher et al., Ultralytics YOLO11, 2024<br>[8] Howard et al., <i>ICCV</i> 2019 (MobileNetV3)</div>
            <div>[9] Zhang, <i>IEEE TPAMI</i> 2000 (Calibration)<br>[10] Todorov et al., <i>IROS</i> 2012 (MuJoCo)<br>[11] KingKong Robotics, Jumper toolkit, 2026<br>[12] Katz et al., <i>ICRA</i> 2019 (Mini Cheetah)<br>[13] Dalal &amp; Triggs, <i>CVPR</i> 2005 (HOG)<br>[14] Ojala et al., <i>IEEE TPAMI</i> 2002 (LBP)<br>[15] Hartley &amp; Zisserman, <i>MVG</i>, 2004</div>
          </div>
        </div>
      </section>
    </div>

  </main>

  <!-- FOOTER STRIP -->
  <footer class="footer">
    <div class="foot-left">
      <img class="foot-face" src="{uri(DECK_ASSETS / 'talk_poster.webp')}" alt="SCUTTLE OLED face">
      <div>
        <div style="font-size:16.5pt;font-weight:700;color:#FFFFFF">SCUTTLE v3 · Research Integrity &amp; Reproducibility</div>
        <div style="font-size:13pt;color:#B2B9C5;margin-top:1.2mm">
          Central Asian University · 4th-Year Computer Vision (2026–2027) · All CAD checks &amp; MuJoCo benchmarks are directly measured; physical Pi 5, listener, and outdoor trials are protocol-locked pending hardware assembly.
        </div>
      </div>
    </div>
    <div class="foot-right">
      <div style="text-align:right">
        <div style="font-size:12pt;text-transform:uppercase;letter-spacing:1.2px;color:var(--sky);font-weight:700">Code · CAD · MuJoCo · Colab</div>
        <div style="font-size:17.5pt;font-weight:700;color:#FFFFFF;margin-top:1mm">github.com/neo6463/scuttle-crab</div>
      </div>
      <div class="qr-box">{qr}</div>
    </div>
  </footer>

</div>
</div>
</body>
</html>
"""


def render_pdf(html_path: Path, pdf_path: Path) -> None:
    xdg = Path("/tmp/xdg_poster")
    xdg.mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": "/tmp",
        "XDG_CONFIG_HOME": str(xdg),
        "XDG_CACHE_HOME": str(xdg),
    }
    subprocess.run(
        [
            str(CHROME),
            "--no-sandbox",
            "--disable-gpu",
            "--allow-file-access-from-files",
            f"--user-data-dir={xdg / 'prof'}",
            f"--print-to-pdf={pdf_path}",
            "--no-pdf-header-footer",
            html_path.resolve().as_uri(),
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    html_a0 = OUT_DIR / "poster_a0.html"
    pdf_a0 = OUT_DIR / "SCUTTLE_Academic_Poster_A0.pdf"
    html_a0.write_text(build_html(scale_a1=False), encoding="utf-8")
    render_pdf(html_a0, pdf_a0)

    html_a1 = OUT_DIR / "poster_a1.html"
    pdf_a1 = OUT_DIR / "SCUTTLE_Academic_Poster_A1.pdf"
    html_a1.write_text(build_html(scale_a1=True), encoding="utf-8")
    render_pdf(html_a1, pdf_a1)

    subprocess.run(
        ["pdftoppm", "-png", "-r", "90", "-singlefile", str(pdf_a0), str(OUT_DIR / "SCUTTLE_Academic_Poster_preview")],
        check=True,
    )
    print("Generated:", pdf_a0, pdf_a1, OUT_DIR / "SCUTTLE_Academic_Poster_preview.png")


if __name__ == "__main__":
    main()
