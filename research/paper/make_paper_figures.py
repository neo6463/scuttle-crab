"""Generate publication-quality IEEE paper figures for SCUTTLE v3."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

ROOT = Path("/home/mir/output/scuttle-crab")
OUT_DIR = ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1F3A5F"
TEAL = "#2A7B76"
ORANGE = "#C85A32"
STEEL = "#9AA9BC"
INK = "#1E293B"
LIGHT = "#E2E8F0"
GREY = "#64748B"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.7,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def crop_render(path: Path, pad_frac: float = 0.06, target_ar: float = 16.0 / 11.0) -> Image.Image:
    """Auto-crop uniform grey Cycles background while preserving a target aspect ratio."""
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, dtype=np.int16)
    # Sample top-left corner as background reference
    bg = arr[10, 10]
    diff = np.max(np.abs(arr - bg), axis=2)
    mask = diff > 10
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return im
    h_img, w_img = arr.shape[:2]
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = x1 - x0, y1 - y0
    px = int(bw * pad_frac)
    py = int(bh * pad_frac)
    x0 = max(0, x0 - px)
    x1 = min(w_img, x1 + px)
    y0 = max(0, y0 - py)
    y1 = min(h_img, y1 + py)

    # Expand to match target_ar cleanly around center, staying inside image bounds
    cw, ch = x1 - x0, y1 - y0
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    if cw / max(ch, 1) < target_ar:
        cw = ch * target_ar
    else:
        ch = cw / target_ar
    nx0 = max(0, int(round(cx - cw / 2)))
    nx1 = min(w_img, int(round(cx + cw / 2)))
    ny0 = max(0, int(round(cy - ch / 2)))
    ny1 = min(h_img, int(round(cy + ch / 2)))
    return im.crop((nx0, ny0, nx1, ny1))


def make_fig1_views() -> None:
    """2x2 composite of SCUTTLE v3 Blender Cycles renders."""
    panels = [
        ("hero.png", "(a) Isometric hero view (v3 Spider)"),
        ("front.png", "(b) Front: dual OV9281 stereo & 1.3\" OLED"),
        ("side.png", "(c) Side: 45.4 mm clearance & ToF window"),
        ("top.png", "(d) Top: symmetric 6-pod spider stance"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.95))
    for ax, (fname, title) in zip(axes.flat, panels):
        cropped = crop_render(ROOT / "renders_v3" / fname, pad_frac=0.06, target_ar=16.0 / 11.0)
        ax.imshow(cropped)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.8)
        ax.set_title(title, fontsize=7.8, fontweight="bold", color=NAVY, loc="left", pad=4)

    fig.subplots_adjust(left=0.015, right=0.985, top=0.945, bottom=0.015, wspace=0.05, hspace=0.14)
    fig.savefig(OUT_DIR / "fig1_scuttle_v3_views.png", dpi=300)
    plt.close(fig)


def make_fig3_cad_engineering() -> None:
    """1x3 strip: exploded assembly, spider leg detail, and 50 mm step climb."""
    panels = [
        ("exploded.png", "(a) Exploded v3 assembly"),
        ("leg_detail.png", "(b) 2-DOF spider pod (MG90S + 623ZZ)"),
        ("climbing.png", "(c) 50 mm step-climb (+58° lift)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.00))
    for ax, (fname, title) in zip(axes, panels):
        cropped = crop_render(ROOT / "renders_v3" / fname, pad_frac=0.05, target_ar=1.45)
        ax.imshow(cropped)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.8)
        ax.set_title(title, fontsize=6.8, fontweight="bold", color=NAVY, loc="left", pad=3.5)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.02, wspace=0.04)
    fig.savefig(OUT_DIR / "fig3_cad_engineering.png", dpi=300)
    plt.close(fig)


def make_fig4_oled_faces() -> None:
    """Vector strip of the 6 SH1106 1.3-inch OLED face states."""
    moods = ["idle", "curious", "happy", "working", "sleepy", "oops"]
    patterns = {
        "idle": [
            "  ##      ##  ",
            " ####    #### ",
            " ####    #### ",
            "  ##      ##  ",
            "              ",
            "   ########   ",
        ],
        "curious": [
            " ###      ##  ",
            "#####    ###  ",
            "#####     ##  ",
            " ###       #  ",
            "         ###  ",
            "      ##      ",
        ],
        "happy": [
            " ##        ## ",
            "##############",
            " ##        ## ",
            "              ",
            "  ##      ##  ",
            "   ########   ",
        ],
        "working": [
            "##############",
            "              ",
            "  ##  ##  ##  ",
            "  ##  ##  ##  ",
            "              ",
            "##  ##  ##  ##",
        ],
        "sleepy": [
            "              ",
            " ###      ### ",
            "##############",
            "              ",
            "     ####     ",
            "              ",
        ],
        "oops": [
            "##  ##  ##  ##",
            " ##  ##  ##   ",
            "  ##      ##  ",
            " ##  ##  ##   ",
            "##  ##  ##  ##",
            "   ########   ",
        ],
    }
    fig, axes = plt.subplots(1, 6, figsize=(3.48, 0.88))
    for ax, mood in zip(axes, moods):
        ax.set_aspect("equal")
        ax.set_xlim(-1.14, 1.14)
        ax.set_ylim(-0.70, 0.72)
        ax.axis("off")
        ax.add_patch(FancyBboxPatch(
            (-1.08, -0.62), 2.16, 1.24,
            boxstyle="round,pad=0.01,rounding_size=0.07",
            facecolor="#0B1F16", edgecolor="#2A4A38", lw=1.0,
        ))
        rows = patterns[mood]
        s = 0.13
        ox, oy = -len(rows[0]) * s / 2 + s / 2, 0.28
        for r, line in enumerate(rows):
            for c, ch in enumerate(line):
                ax.add_patch(Rectangle(
                    (ox + c * s - s * 0.42, oy - r * s - s * 0.42),
                    s * 0.84, s * 0.84,
                    facecolor="#C6F0B9" if ch == "#" else "#132B20",
                    edgecolor="none",
                ))
        ax.set_title(mood, fontsize=6.6, color=NAVY, fontweight="bold", pad=2)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.78, bottom=0.03, wspace=0.06)
    fig.savefig(OUT_DIR / "fig4_oled_faces.pdf")
    plt.close(fig)


def make_fig5_tof() -> None:
    """Copy verified ToF layout comparison figure."""
    shutil.copy2(ROOT / "analysis" / "tof_layout_comparison.png", OUT_DIR / "fig5_tof_layouts.png")


def make_fig6_gait_comparison() -> None:
    """Vector 2-panel comparison of stability margin and lift torque (v2 vs v3)."""
    g2 = json.loads((ROOT / "analysis_v2" / "gait_results_v2.json").read_text())
    g3 = json.loads((ROOT / "analysis_v3" / "gait_results_v3.json").read_text())

    by2 = {x["name"]: x for x in g2["gaits"]}
    by3 = {x["name"]: x for x in g3["gaits"]}

    order = [
        ("6 legs - tripod", "6L Trip."),
        ("6 legs - tetrapod", "6L Tetr."),
        ("6 legs - wave (5 in stance)", "6L Wave"),
        ("5 legs - LM lost", "5L -LM"),
        ("5 legs - RM lost", "5L -RM"),
        ("5 legs - LF lost", "5L -LF"),
        ("5 legs - RF lost", "5L -RF"),
        ("5 legs - LR lost", "5L -LR"),
        ("5 legs - RR lost", "5L -RR"),
        ("4 legs - crawl (middle pair lost)", "4L Crawl"),
    ]

    labels = [lbl for _, lbl in order]
    m_v2 = [by2[k]["min_margin"] for k, _ in order]
    m_v3 = [by3[k]["min_margin"] for k, _ in order]
    t_v2 = [by2[k]["tau_pct_of_stall"] for k, _ in order]
    t_v3 = [by3[k]["tau_pct_of_stall"] for k, _ in order]
    td_v3 = [by3[k]["tau_dyn_pct_of_stall"] for k, _ in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.85))
    xs = np.arange(len(labels))
    w = 0.36

    # Panel (a): Static stability margin
    b1 = ax1.bar(xs - w / 2, m_v2, width=w, color=STEEL, edgecolor=INK, lw=0.5, label="v2 (Crab)")
    b2 = ax1.bar(xs + w / 2, m_v3, width=w, color=TEAL, edgecolor=INK, lw=0.5, label="v3 (Spider)")

    # Target thresholds segmented cleanly over their respective groups
    ax1.hlines(25.0, -0.45, 2.45, colors=NAVY, linestyles="--", lw=1.0, label="6L / 5L / 4L target (25/15/12 mm)")
    ax1.hlines(15.0, 2.55, 8.45, colors=NAVY, linestyles="--", lw=1.0)
    ax1.hlines(12.0, 8.55, 9.45, colors=NAVY, linestyles="--", lw=1.0)

    for rect, val in zip(b2, m_v3):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.7, f"{val:.1f}",
                 ha="center", va="bottom", fontsize=5.6, color=INK, fontweight="bold")

    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels, rotation=32, ha="right", fontsize=7.0)
    ax1.set_ylabel("Min static margin (mm)", fontsize=8.0, color=INK)
    ax1.set_ylim(0, 46)
    ax1.set_title("(a) Quasi-static stability margin (v2 vs. v3)", fontsize=8.5, fontweight="bold", color=NAVY, loc="left")
    ax1.grid(axis="y", color=LIGHT, lw=0.7)
    ax1.set_axisbelow(True)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.tick_params(axis="y", labelsize=7.2)
    ax1.legend(fontsize=6.4, frameon=False, loc="upper right")

    # Panel (b): Lift servo torque (% of 6 V stall)
    w3 = 0.27
    ax2.bar(xs - w3, t_v2, width=w3, color=STEEL, edgecolor=INK, lw=0.45, label="v2 Static")
    b3 = ax2.bar(xs, t_v3, width=w3, color=NAVY, edgecolor=INK, lw=0.45, label="v3 Static")
    ax2.bar(xs + w3, td_v3, width=w3, color=ORANGE, edgecolor=INK, lw=0.45, label="v3 Dynamic")

    ax2.axhline(40.0, color=TEAL, ls="--", lw=1.0, label="40% continuous limit")
    ax2.axhline(70.0, color="#B91C1C", ls=":", lw=1.1, label="70% dynamic ceiling")

    for rect, val in zip(b3, t_v3):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.1, f"{val}",
                 ha="center", va="bottom", fontsize=5.6, color=NAVY, fontweight="bold")

    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels, rotation=32, ha="right", fontsize=7.0)
    ax2.set_ylabel("Peak lift torque (% of 6 V stall)", fontsize=8.0, color=INK)
    ax2.set_ylim(0, 92)
    ax2.set_title("(b) Peak lift torque (% of 2.2 kgf·cm stall)", fontsize=8.1, fontweight="bold", color=NAVY, loc="left")
    ax2.grid(axis="y", color=LIGHT, lw=0.7)
    ax2.set_axisbelow(True)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.tick_params(axis="y", labelsize=7.2)
    ax2.legend(fontsize=6.2, frameon=False, loc="upper left", ncol=2)

    fig.subplots_adjust(left=0.065, right=0.985, top=0.90, bottom=0.22, wspace=0.20)
    fig.savefig(OUT_DIR / "fig6_gait_comparison.pdf")
    plt.close(fig)


def main() -> None:
    make_fig1_views()
    make_fig3_cad_engineering()
    make_fig4_oled_faces()
    make_fig5_tof()
    make_fig6_gait_comparison()
    print("Generated all paper figures in:", OUT_DIR)


if __name__ == "__main__":
    main()
