#!/usr/bin/env python3
"""Generate every figure for the Litter Crab proposal.

All drawings are original vector art rendered to PNG at 200 dpi.
Run:  python3 make_figures.py
"""
from __future__ import annotations

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (Arc, Circle, FancyArrowPatch, FancyBboxPatch,
                                Polygon, Rectangle)
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))

NAVY = "#14263B"
INK = "#1F2A36"
TEAL = "#12867E"
ORANGE = "#D9542B"
SAND = "#F2E3C6"
GREY = "#8A949E"
LIGHT = "#EDF1F4"
RED = "#B23A48"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "savefig.facecolor": "white",
})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print("wrote", name)


def box(ax, x, y, w, h, text, fc="white", ec=INK, lw=1.1, fs=8.2, bold=False,
        tc=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.004,rounding_size=0.02",
                                linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                color=tc or INK, fontweight="bold" if bold else "normal",
                zorder=3, linespacing=1.35)


def arrow(ax, p0, p1, color=INK, lw=1.2, rad=0.0, ls="-", z=1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11,
                                 linewidth=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}",
                                 linestyle=ls, zorder=z, shrinkA=2, shrinkB=2))


# --------------------------------------------------------------------------
# 1. Robot illustration: top + side view
# --------------------------------------------------------------------------
def fig_robot():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.4),
                                   gridspec_kw={"width_ratios": [1.35, 1]})

    # ---------------- top view ----------------
    ax1.set_aspect("equal")
    ax1.set_xlim(-275, 285)
    ax1.set_ylim(-200, 195)
    ax1.axis("off")
    ax1.set_title("Top view", fontsize=10, color=NAVY, fontweight="bold", loc="left")

    body = Polygon([(-150, -95), (-165, 0), (-150, 95), (-40, 115), (60, 108),
                    (120, 60), (120, -60), (60, -108), (-40, -115)],
                   closed=True, facecolor=ORANGE, edgecolor=INK, lw=1.6, zorder=3)
    ax1.add_patch(body)
    ax1.add_patch(Arc((0, 0), 250, 190, theta1=20, theta2=160, color=INK, lw=1.0,
                      alpha=0.30, zorder=4))
    ax1.add_patch(Arc((0, 0), 250, 190, theta1=200, theta2=340, color=INK, lw=1.0,
                      alpha=0.30, zorder=4))

    def leg(side):
        for y0 in (70, 0, -70):
            hip = (side * 150, y0)
            knee = (side * 205, y0 + 18)
            foot = (side * 250, y0 + 26)
            ax1.plot([hip[0], knee[0]], [hip[1], knee[1]], color=INK, lw=9,
                     solid_capstyle="round", zorder=2)
            ax1.plot([hip[0], knee[0]], [hip[1], knee[1]], color="#5D6B7A", lw=6,
                     solid_capstyle="round", zorder=2)
            ax1.plot([knee[0], foot[0]], [knee[1], foot[1]], color=INK, lw=7,
                     solid_capstyle="round", zorder=2)
            ax1.plot([knee[0], foot[0]], [knee[1], foot[1]], color="#78858F", lw=4,
                     solid_capstyle="round", zorder=2)
            ax1.add_patch(Circle(hip, 11, facecolor=NAVY, edgecolor="white", lw=1.2, zorder=5))
            ax1.add_patch(Circle(knee, 8, facecolor=TEAL, edgecolor="white", lw=1.2, zorder=5))
            ax1.add_patch(Circle(foot, 6, facecolor=INK, edgecolor="white", lw=1.0, zorder=5))

    leg(1)
    leg(-1)

    for s in (1, -1):
        ax1.plot([s * 110, s * 150], [s * 45, s * 78], color=INK, lw=10,
                 solid_capstyle="round", zorder=2)
        ax1.plot([s * 110, s * 150], [s * 45, s * 78], color="#5D6B7A", lw=7,
                 solid_capstyle="round", zorder=2)
        ax1.add_patch(Polygon([(s * 150, s * 78), (s * 182, s * 96), (s * 176, s * 70),
                               (s * 160, s * 58)], closed=True, facecolor=ORANGE,
                              edgecolor=INK, lw=1.3, zorder=3))

    ax1.add_patch(FancyBboxPatch((-88, -28), 66, 56,
                                 boxstyle="round,pad=0.01,rounding_size=4",
                                 facecolor="#07140D", edgecolor="#2A4A38", lw=1.6, zorder=6))
    for dx in (-14, 14):
        ax1.add_patch(Rectangle((-55 + dx - 7, 2), 14, 10, facecolor="#C8F5C0",
                                edgecolor="none", zorder=8))
    ax1.add_patch(Rectangle((-68, -14), 26, 4, facecolor="#C8F5C0", edgecolor="none", zorder=8))

    ax1.add_patch(Rectangle((96, -16), 26, 32, facecolor=INK, edgecolor="white",
                            lw=1.2, zorder=6))
    ax1.add_patch(Circle((109, 0), 7, facecolor="#3B6E8F", edgecolor="white", lw=1, zorder=7))

    def note(xy, xytext, t, ha="center"):
        ax1.annotate(t, xy=xy, xytext=xytext, fontsize=7.8, ha=ha, color=INK,
                     arrowprops=dict(arrowstyle="-", lw=0.8, color=GREY,
                                     shrinkA=2, shrinkB=3),
                     bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=LIGHT, lw=0.8))

    note((-30, 112), (-30, 152), "printed PETG shell · 300 × 220 mm")
    note((-55, -28), (-55, -80), "1.3″ OLED face")
    note((105, 16), (128, 148), "ESP32-CAM", ha="center")
    note((160, -60), (205, -150), "scoop + 1 L bin", ha="center")
    note((-205, 88), (-250, 150), "2 DOF per leg\n(6 legs)", ha="center")

    # ---------------- side view ----------------
    ax2.set_aspect("equal")
    ax2.set_xlim(-165, 300)
    ax2.set_ylim(-215, 135)
    ax2.axis("off")
    ax2.set_title("Side view", fontsize=10, color=NAVY, fontweight="bold", loc="left")

    ground = -170
    ax2.plot([-165, 300], [ground, ground], color=GREY, lw=1.2)
    for gx in range(-165, 300, 20):
        ax2.plot([gx, gx - 7], [ground, ground + 9], color=GREY, lw=0.7, alpha=0.6)

    ax2.add_patch(FancyBboxPatch((-100, -25), 195, 80,
                                 boxstyle="round,pad=0.01,rounding_size=0.12",
                                 facecolor=ORANGE, edgecolor=INK, lw=1.6, zorder=3))
    ax2.add_patch(FancyBboxPatch((-48, 4), 70, 42,
                                 boxstyle="round,pad=0.01,rounding_size=3",
                                 facecolor="#07140D", edgecolor="#2A4A38", lw=1.0, zorder=4))
    ax2.add_patch(Rectangle((-28, 22), 12, 8, facecolor="#C8F5C0", zorder=5))
    ax2.add_patch(Rectangle((-4, 22), 12, 8, facecolor="#C8F5C0", zorder=5))

    hip, knee, foot = (55, -18), (132, -95), (120, -167)
    for a, b in ((hip, knee), (knee, foot)):
        ax2.plot([a[0], b[0]], [a[1], b[1]], color="#5D6B7A", lw=9,
                 solid_capstyle="round", zorder=2)
    ax2.add_patch(Circle(hip, 9, facecolor=NAVY, edgecolor="white", lw=1.2, zorder=4))
    ax2.add_patch(Circle(knee, 7, facecolor=TEAL, edgecolor="white", lw=1.2, zorder=4))
    ax2.add_patch(Circle(foot, 5, facecolor=INK, zorder=4))

    cam = (118, 20)
    ax2.add_patch(Rectangle((108, 8), 22, 26, facecolor=INK, zorder=4))
    pitch = math.radians(26)
    for dp in (-0.30, 0.30):
        a = pitch + dp
        x1 = cam[0] + (cam[1] - ground) / math.tan(a)
        ax2.plot([cam[0], x1], [cam[1], ground], color=TEAL, lw=0.9, ls=(0, (4, 3)))
    ax2.fill([cam[0], cam[0] + (cam[1] - ground) / math.tan(pitch - 0.30), cam[0] + (cam[1] - ground) / math.tan(pitch + 0.30)],
             [cam[1], ground, ground], color=TEAL, alpha=0.10, zorder=1)

    ax2.annotate("", xy=(0, ground), xytext=(0, -25),
                 arrowprops=dict(arrowstyle="<->", lw=0.9, color=INK))
    ax2.text(6, -100, "13 cm\nclearance", fontsize=7.6, va="center")
    ax2.text(200, ground + 10, "ground plane", fontsize=7.6, color=GREY)
    ax2.text(215, -90, "litter", fontsize=7.6, color=TEAL)
    ax2.add_patch(Circle((205, ground + 4), 5, color=TEAL, alpha=0.55, zorder=5))

    fig.subplots_adjust(wspace=0.02)
    save(fig, "fig01_robot.png")


# --------------------------------------------------------------------------
# 2. System architecture
# --------------------------------------------------------------------------
def fig_arch():
    fig, ax = plt.subplots(figsize=(11.4, 6.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box(ax, 0.02, 0.915, 0.96, 0.065,
        "4S Li-ion 5 Ah  →  BMS + fuse  →  motor bus 13–16.8 V   ·   5 V / 5 A buck (Pi 5)   ·   3.3 V LDOs (MCUs)",
        fc=SAND, ec="#C9A96A", fs=8.0)

    for x, t, c in ((0.115, "SENSING", TEAL), (0.405, "RASPBERRY PI 5", NAVY),
                    (0.755, "MOTION  ·  ESP32-S3 + 6 LEG NODES", ORANGE)):
        ax.text(x, 0.855, t, ha="center", fontsize=8.6, fontweight="bold", color=c)

    # column 1
    box(ax, 0.02, 0.66, 0.19, 0.15,
        "ESP32-CAM\nOV2640 · 640×480 JPEG\n10–15 fps over Wi-Fi", fc="#E7F3F1")
    box(ax, 0.02, 0.46, 0.19, 0.13, "IMU (MPU-6050)\ntilt and bump detection", fc="#E7F3F1")

    # column 2
    box(ax, 0.27, 0.66, 0.27, 0.15,
        "Perception\nYOLO11n → tracker → homography", fc="#E8EDF3")
    box(ax, 0.27, 0.46, 0.27, 0.13,
        "Behaviour FSM\nSEARCH · APPROACH · COLLECT · PET", fc="#E8EDF3")
    box(ax, 0.27, 0.29, 0.27, 0.11, "Face renderer → 1.3″ OLED\n128×64, I²C 0x3C", fc="#E8EDF3")
    box(ax, 0.27, 0.13, 0.27, 0.11, "Web dashboard\nFastAPI + WebSocket, annotated stream",
        fc="#E8EDF3")

    # column 3
    box(ax, 0.64, 0.66, 0.23, 0.15,
        "ESP32-S3 gait master\n100 Hz gait + leg IK\n500 ms watchdog", fc="#FBEDE7")
    box(ax, 0.64, 0.50, 0.23, 0.12, "6 × leg node (ESP32)\n2 × SimpleFOC Mini + 2 × AS5600", fc="#FBEDE7")
    box(ax, 0.64, 0.34, 0.23, 0.12, "12 home-made servos\n4008 BLDC + 20:1 cycloidal", fc="#FBEDE7")
    box(ax, 0.64, 0.18, 0.23, 0.12, "2 × hobby servo\nscoop + bin lid", fc="#FBEDE7")
    box(ax, 0.64, 0.04, 0.23, 0.10, "buttons, limit switches,\nbattery monitor", fc="#FBEDE7")

    # links
    arrow(ax, (0.21, 0.735), (0.27, 0.735), TEAL)
    ax.text(0.24, 0.775, "MJPEG", fontsize=6.6, ha="center", color=TEAL)
    arrow(ax, (0.21, 0.525), (0.27, 0.525), TEAL)
    arrow(ax, (0.54, 0.525), (0.64, 0.70), ORANGE, rad=-0.05)
    ax.text(0.585, 0.625, "UART\n921600", fontsize=6.6, ha="center", color=ORANGE)
    arrow(ax, (0.755, 0.66), (0.755, 0.62), ORANGE)
    ax.text(0.765, 0.637, "CAN 1 Mbit/s", fontsize=6.6, color=ORANGE, va="center")
    arrow(ax, (0.755, 0.50), (0.755, 0.46), ORANGE)
    arrow(ax, (0.755, 0.34), (0.755, 0.30), ORANGE)
    arrow(ax, (0.755, 0.18), (0.755, 0.14), ORANGE)

    ax.text(0.02, 0.38,
            "One process per lane.\nThe Pi owns vision and intent;\nthe MCU owns timing.\n"
            "The Pi never generates\nmotor PWM.",
            fontsize=7.2, color=GREY, va="top")
    save(fig, "fig02_architecture.png")


# --------------------------------------------------------------------------
# 3. Gearbox trade study
# --------------------------------------------------------------------------
def fig_gearbox():
    names = ["4:1 printed\nplanetary", "26:1 printed\nharmonic",
             "20:1 printed\ncycloidal", "26:1 high-torque\ncycloidal",
             "27:1 printed\nhelical (est.)"]
    backlash = [35.0, 10.5, 28.0, 15.5, 70.0]
    torque = [1.5, 3.5, 4.5, 6.5, 2.0]
    mass = [45, 45, 55, 150, 70]
    density = [t / (m / 1000) for t, m in zip(torque, mass)]
    colors = [GREY, "#9BB8C9", TEAL, "#0B5F59", "#C9A96A"]
    hatch = ["", "", "", "", "//"]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5))
    panels = [
        (backlash, "Backlash (arcmin — lower is better)", "{:.1f}"),
        (torque, "Rated output torque (N·m)", "{:.1f}"),
        (density, "Torque per unit mass (N·m/kg)", "{:.0f}"),
    ]
    for ax, (vals, title, fmt) in zip(axes, panels):
        y = np.arange(len(names))[::-1]
        bars = ax.barh(y, vals, color=colors, edgecolor=INK, linewidth=0.6,
                       height=0.62, hatch=hatch)
        for b, h in zip(bars, hatch):
            b.set_hatch(h)
        for yy, v in zip(y, vals):
            ax.text(v * 1.03, yy, fmt.format(v), va="center", fontsize=8.2)
        ax.set_yticks(y)
        ax.set_yticklabels(names if ax is axes[0] else [""] * len(names), fontsize=8.2)
        ax.set_title(title, fontsize=8.6, loc="left", color=NAVY, fontweight="bold")
        ax.set_xlim(0, max(vals) * 1.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color=LIGHT, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7)
    save(fig, "fig03_gearbox.png")


# --------------------------------------------------------------------------
# 4. Torque / mass analysis
# --------------------------------------------------------------------------
def fig_torque():
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0),
                                  gridspec_kw={"width_ratios": [1.45, 1]})

    L = np.linspace(0.06, 0.17, 200)
    for M, ls in ((3.2, "-"), (5.2, "--")):
        F = M * 9.81 / 3
        ax.plot(L * 1000, F * L, color=NAVY, lw=1.6, ls=ls,
                label=f"required, static ({M} kg body)")
        ax.plot(L * 1000, 1.8 * F * L, color=NAVY, lw=1.0, ls=":", alpha=0.7,
                label=f"required, peak ×1.8 ({M} kg)")

    ax.axhline(2.0, color=TEAL, lw=1.8, label="4008 BLDC + 20:1, continuous (2.0 N·m)")
    ax.axhline(3.6, color=TEAL, lw=1.8, ls="--", label="4008 BLDC + 20:1, peak (3.6 N·m)")
    ax.axhline(4.0, color=ORANGE, lw=1.8, label="NEMA 17 42-34 + 20:1 (4.0 N·m)")
    ax.axhline(4.5, color=RED, lw=1.2, ls=":", label="20:1 drive rating (4.5 N·m)")

    ax.set_xlabel("hip-to-foot reach (mm)")
    ax.set_ylabel("joint torque (N·m)")
    ax.set_title("What one leg actually needs", fontsize=9.4, loc="left",
                 color=NAVY, fontweight="bold")
    ax.set_xlim(60, 170)
    ax.set_ylim(0, 10.5)
    ax.grid(color=LIGHT, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=6.8, loc="upper left", frameon=False, ncol=2)
    ax.annotate("operating range\nof the chosen leg", xy=(130, 1.4), xytext=(140, 5.6),
                fontsize=6.8, color=GREY,
                arrowprops=dict(arrowstyle="->", color=GREY, lw=0.8))

    labels = ["NEMA 17\n42-40", "NEMA 17\n42-34", "4008 BLDC\n+ SimpleFOC"]
    per = [0.335, 0.275, 0.145]
    total = [p * 12 for p in per]
    colors = [RED, ORANGE, TEAL]
    bars = ax2.bar(labels, total, color=colors, edgecolor=INK, lw=0.7, width=0.55)
    for b, t, p in zip(bars, total, per):
        ax2.text(b.get_x() + b.get_width() / 2, t + 0.08, f"{t:.1f} kg",
                 ha="center", fontsize=8, fontweight="bold")
        ax2.text(b.get_x() + b.get_width() / 2, t / 2, f"{p*1000:.0f} g\nper joint",
                 ha="center", va="center", fontsize=7, color="white")
    ax2.set_ylabel("mass of 12 actuators (kg)")
    ax2.set_title("Actuator mass, 12 joints", fontsize=9.4, loc="left",
                  color=NAVY, fontweight="bold")
    ax2.set_ylim(0, 4.6)
    ax2.grid(axis="y", color=LIGHT, lw=0.8)
    ax2.set_axisbelow(True)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.tick_params(labelsize=7.4)

    fig.subplots_adjust(wspace=0.3)
    save(fig, "fig04_torque.png")


# --------------------------------------------------------------------------
# 5. Perception pipeline with latency budget
# --------------------------------------------------------------------------
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(11.4, 3.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    stages = [
        ("Capture\n640×480 JPEG", 0.115),
        ("Decode +\nletterbox", 0.265),
        ("YOLO11n\n320×320 INT8", 0.415),
        ("Track +\nclass vote", 0.565),
        ("Ground\nhomography", 0.715),
        ("Target pick\n+ FSM", 0.865),
    ]
    for i, (name, x) in enumerate(stages):
        fc = "#E7F3F1" if i < 2 else ("#E8EDF3" if i < 4 else "#FBEDE7")
        box(ax, x - 0.066, 0.60, 0.132, 0.24, name, fc=fc, fs=7.6)
        if i < len(stages) - 1:
            arrow(ax, (x + 0.066, 0.72), (stages[i + 1][1] - 0.066, 0.72), INK, lw=1.0)

    seg = [("Wi-Fi", 80, TEAL), ("decode", 6, "#9BB8C9"), ("inference", 45, NAVY),
           ("track", 4, "#9BB8C9"), ("geometry", 1, "#9BB8C9"), ("FSM", 2, ORANGE)]
    total = sum(s[1] for s in seg)
    x = 0.049
    for name, ms, c in seg:
        w = 0.902 * ms / total
        ax.add_patch(Rectangle((x, 0.40), w, 0.07, facecolor=c, edgecolor="white", lw=0.8))
        if ms >= 6:
            ax.text(x + w / 2, 0.51, f"{name} {ms} ms", ha="center", fontsize=7.4, color=INK)
        x += w
    ax.text(0.049, 0.31, f"glass-to-decision latency {total} ms  ·  1.7 cm travelled meanwhile at 0.12 m/s",
            fontsize=7.8, color=NAVY, fontweight="bold")
    ax.text(0.049, 0.255, "stages are pipelined: throughput is set by the slowest stage (camera link ≈ 14 fps), not by the sum",
            fontsize=7.0, color=GREY)
    ax.text(0.951, 0.345, "track 4 · geometry 1 · FSM 2 ms", fontsize=7.0, color=GREY, ha="right")

    box(ax, 0.049, 0.03, 0.55, 0.16,
        "output: ground position (x, y), class, confidence, age\n"
        "every budget above is replaced by a measured number in the report",
        fc="white", fs=7.4, ec=TEAL)
    box(ax, 0.63, 0.03, 0.32, 0.16,
        "dropped or late frames are\nlogged, never silently skipped", fc="white",
        fs=7.4, ec=GREY)
    save(fig, "fig05_pipeline.png")


# --------------------------------------------------------------------------
# 6. Behaviour state machine
# --------------------------------------------------------------------------
def fig_fsm():
    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    nodes = {
        "BOOT": (0.07, 0.55), "IDLE": (0.25, 0.55),
        "SEARCH": (0.43, 0.83), "APPROACH": (0.66, 0.83),
        "ALIGN": (0.87, 0.63), "COLLECT": (0.87, 0.35),
        "DEPOSIT": (0.64, 0.20), "PET": (0.07, 0.20), "FAULT": (0.40, 0.22),
    }
    w, h = 0.12, 0.085
    for name, (x, y) in nodes.items():
        fc = {"FAULT": "#F6DADA", "PET": "#FDF3D8"}.get(name, "#E8EDF3")
        if name in ("SEARCH", "APPROACH", "ALIGN", "COLLECT", "DEPOSIT"):
            fc = "#E7F3F1"
        box(ax, x - w / 2, y - h / 2, w, h, name, fc=fc, fs=9.0, bold=True)

    def edge_point(c, toward):
        # where the ray from box centre c towards `toward` leaves the box (+ small gap)
        dx, dy = toward[0] - c[0], toward[1] - c[1]
        tx = (w / 2 + 0.008) / abs(dx) if dx else 1e9
        ty = (h / 2 + 0.012) / abs(dy) if dy else 1e9
        t = min(tx, ty)
        return (c[0] + dx * t, c[1] + dy * t)

    def link(a, b, text="", rad=0.0, color=INK, ls="-", tx=None, ty=None, ha="center"):
        p0, p1 = nodes[a], nodes[b]
        q0, q1 = edge_point(p0, p1), edge_point(p1, p0)
        ax.add_patch(FancyArrowPatch(q0, q1, arrowstyle="-|>", mutation_scale=14,
                                     linewidth=1.3, color=color, linestyle=ls,
                                     connectionstyle=f"arc3,rad={rad}", zorder=4,
                                     shrinkA=0, shrinkB=0))
        if text:
            x = tx if tx is not None else (q0[0] + q1[0]) / 2
            y = ty if ty is not None else (q0[1] + q1[1]) / 2
            ax.text(x, y, text, fontsize=8.4, ha=ha, va="center", color=color, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none"))

    link("BOOT", "IDLE", "self-test", ty=0.615)
    link("IDLE", "SEARCH", "litter mode", tx=0.31, ty=0.72, ha="right")
    link("SEARCH", "APPROACH", "3 hits, conf ≥ 0.45", ty=0.895)
    link("APPROACH", "SEARCH", "lost / timeout", rad=-0.5, color=GREY, ls=":", ty=0.715)
    link("APPROACH", "ALIGN", "≤ 0.35 m", tx=0.80, ty=0.78, ha="left")
    link("ALIGN", "COLLECT", "aligned", tx=0.895, ha="left")
    link("COLLECT", "DEPOSIT", "scooped", tx=0.78, ty=0.215, ha="left")
    link("DEPOSIT", "SEARCH", "bin beam +1", rad=-0.15, tx=0.585, ty=0.50)
    link("IDLE", "PET", "pet mode", rad=0.2, color="#9A7A25", tx=0.085, ty=0.40)
    link("PET", "IDLE", "button", rad=0.2, color="#9A7A25", tx=0.245, ty=0.33)
    link("IDLE", "FAULT", "stall · watchdog · tilt", color=RED, ls="--",
         tx=0.345, ty=0.45, ha="left")
    ax.text(0.40, 0.135, "manual reset → BOOT", fontsize=8.0, color=RED, ha="center")

    ax.text(0.5, 0.01,
            "Every state has a timeout; FAULT de-energises the motors and is reachable from every state.",
            ha="center", fontsize=8.0, color=GREY)
    save(fig, "fig06_fsm.png")


# --------------------------------------------------------------------------
# 7. Tripod gait
# --------------------------------------------------------------------------
def fig_gait():
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.4),
                                  gridspec_kw={"width_ratios": [1.3, 1]})

    legs = ["FL", "ML", "RL", "FR", "MR", "RR"]
    group = [0, 1, 0, 1, 0, 1]
    duty = 0.6
    for i, (leg, g) in enumerate(zip(legs, group)):
        y = len(legs) - 1 - i
        phase = 0.0 if g == 0 else 0.5
        color = TEAL if g == 0 else ORANGE
        for start, length, alpha in ((phase, duty, 0.95), ((phase + duty) % 1, 1 - duty, 0.30)):
            first = min(length, 1 - start)
            ax.barh(y, first, left=start, height=0.55, color=color, alpha=alpha,
                    edgecolor="none")
            if length > first:
                ax.barh(y, length - first, left=0, height=0.55, color=color,
                        alpha=alpha, edgecolor="none")
        ax.text(-0.03, y, leg, ha="right", va="center", fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.7, len(legs) - 0.3)
    ax.set_yticks([])
    ax.set_xlabel("gait cycle (fraction)")
    ax.set_title("Tripod gait (duty 0.6): ≥ 3 feet always down",
                 fontsize=9.4, loc="left", color=NAVY, fontweight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color=LIGHT, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, color=TEAL, alpha=0.95),
                       Rectangle((0, 0), 1, 1, color=TEAL, alpha=0.30)],
              labels=["stance (solid)", "swing (faded)"],
              fontsize=6.8, frameon=False, loc="upper right", ncol=2,
              bbox_to_anchor=(1.02, 1.26))

    t = np.linspace(0, 1, 400)
    stride = 0.05
    x = np.where(t < duty, stride * (0.5 - t / duty),
                 -stride * (t - duty) / (1 - duty) + stride * 0.5)
    lift = np.where(t < duty, 0.0, 0.018 * np.sin(np.pi * (t - duty) / (1 - duty)))
    ax2.plot(x * 1000, lift * 1000, color=TEAL, lw=1.8)
    ax2.scatter([x[0] * 1000], [0], color=ORANGE, zorder=4, s=26)
    ax2.annotate("plant", xy=(x[0] * 1000, 0), xytext=(14, 5), fontsize=7,
                 arrowprops=dict(arrowstyle="->", lw=0.7, color=GREY), color=GREY)
    ax2.annotate("swing", xy=(0, 18), xytext=(4, 11), fontsize=7, color=TEAL)
    ax2.set_xlabel("foot position in body frame (mm)")
    ax2.set_ylabel("lift (mm)")
    ax2.set_title("Foot path, one leg", fontsize=9.4, loc="left", color=NAVY,
                  fontweight="bold")
    ax2.grid(color=LIGHT, lw=0.8)
    ax2.set_axisbelow(True)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.set_ylim(-3, 24)
    ax2.set_xlim(-32, 32)

    fig.subplots_adjust(wspace=0.28)
    save(fig, "fig07_gait.png")


# --------------------------------------------------------------------------
# 8. Camera ground geometry
# --------------------------------------------------------------------------
def fig_geometry():
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0),
                                  gridspec_kw={"width_ratios": [1.15, 1]})

    h, pitch, f, cy = 0.22, math.radians(26), 554.0, 240.0
    v = np.linspace(-240, 240, 600)
    theta = np.arctan(v / f) + pitch
    theta = np.where(theta <= 0.02, np.nan, theta)
    d = h / np.tan(theta)

    ax.plot(v, d, color=NAVY, lw=1.8)
    ax.set_xlabel("image row relative to centre  (+ = below centre, nearer the robot)")
    ax.set_ylabel("ground distance from camera (m)")
    ax.set_title("Monocular range from one calibrated homography",
                 fontsize=9.2, loc="left", color=NAVY, fontweight="bold")
    ax.grid(color=LIGHT, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, 2.4)
    ax.set_xlim(-320, 240)
    ax.axhspan(0.25, 1.0, color=TEAL, alpha=0.10)
    ax.text(-305, 0.30, "pick-up band 0.25 – 1.0 m", fontsize=7.4, color=TEAL)
    ax.annotate("1 px ≈ 8 mm at 1 m\n(≈ 2.4 mm at 0.5 m)", xy=(-134, 1.0), xytext=(-60, 1.32), fontsize=7.4,
                arrowprops=dict(arrowstyle="->", lw=0.7, color=GREY), color=GREY)
    ax.annotate("beyond 1.5 m: ≥ 17 mm per px",
                xy=(-176, 1.5), xytext=(-150, 2.02), fontsize=7.4, color=RED,
                arrowprops=dict(arrowstyle="->", lw=0.7, color=RED))
    ax.text(232, 0.03, "toward the robot →", fontsize=7, color=GREY, ha="right")
    ax.text(-315, 2.25, "horizon", fontsize=7, color=GREY, ha="left")

    half = math.atan(240 / f)
    ax2.set_xlim(-0.12, 1.65)
    ax2.set_ylim(-0.07, 0.40)
    ax2.axis("off")
    ax2.plot([-0.12, 1.65], [0, 0], color=GREY, lw=1.0)
    ax2.add_patch(Rectangle((-0.06, h - 0.02), 0.06, 0.04, color=INK, zorder=3))
    near = h / math.tan(pitch + half)
    far_y = h - 1.6 * math.tan(pitch - half)
    ax2.fill([0, near, 1.6, 1.6], [h, 0, 0, far_y], color=TEAL, alpha=0.10)
    ax2.plot([0, near], [h, 0], color=TEAL, lw=0.9, ls=(0, (4, 3)))
    ax2.plot([0, 1.6], [h, far_y], color=TEAL, lw=0.9, ls=(0, (4, 3)))
    axis_x = h / math.tan(pitch)
    ax2.plot([0, axis_x], [h, 0], color=TEAL, lw=0.8, alpha=0.6)
    ax2.annotate("optical axis, 26° down", xy=(0.30, h - 0.30 * math.tan(pitch)),
                 xytext=(0.55, 0.30), fontsize=7.0, color=TEAL,
                 arrowprops=dict(arrowstyle="-", lw=0.6, color=TEAL))
    ax2.plot([0.25, 1.0], [-0.025, -0.025], color=TEAL, lw=4, solid_capstyle="butt")
    ax2.text(0.625, -0.06, "pick-up band 0.25–1.0 m", fontsize=7.0, color=TEAL, ha="center")
    ax2.annotate("", xy=(-0.09, 0), xytext=(-0.09, h),
                 arrowprops=dict(arrowstyle="<->", lw=0.8))
    ax2.text(-0.075, h / 2, "h = 0.22 m", fontsize=7.2, va="center")
    ax2.add_patch(Rectangle((0.78, 0), 0.05, 0.016, color=ORANGE, zorder=4))
    ax2.text(0.805, 0.03, "litter", fontsize=7.2, color=ORANGE, ha="center")
    ax2.text(near, -0.012, f"{near:.2f} m", fontsize=6.6, color=GREY, ha="center", va="top")
    ax2.set_title("Geometry (not to scale)", fontsize=9.2, loc="left", color=NAVY,
                  fontweight="bold")

    fig.subplots_adjust(wspace=0.25)
    save(fig, "fig08_geometry.png")


# --------------------------------------------------------------------------
# 9. Power budget
# --------------------------------------------------------------------------
def fig_power():
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.6),
                                  gridspec_kw={"width_ratios": [1.2, 1]})

    items = ["Pi 5, inference load", "12 joints, walking", "12 joints, hold (30%)",
             "ESP32-CAM + MCU", "display + servos", "sensors + losses"]
    vals = [9.0, 16.0, 4.0, 2.0, 2.5, 2.5]
    colors = [NAVY, ORANGE, "#E8A07E", TEAL, "#7FC4BB", GREY]
    left = 0
    for v, c in zip(vals, colors):
        ax.barh([0], [v], left=left, color=c, edgecolor="white", lw=1.0, height=0.55)
        if v >= 2.5:
            ax.text(left + v / 2, 0, f"{v:.1f}", ha="center", va="center",
                    color="white", fontsize=7.4, fontweight="bold")
        left += v
    ax.set_xlim(0, 40)
    ax.set_ylim(-0.8, 0.8)
    ax.set_yticks([])
    ax.set_xlabel("watts")
    ax.set_title(f"Continuous power budget ≈ {sum(vals):.0f} W",
                 fontsize=9.2, loc="left", color=NAVY, fontweight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color=LIGHT, lw=0.8)
    ax.set_axisbelow(True)
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in colors]
    ax.legend(handles, items, fontsize=6.6, frameon=False, ncol=2,
              loc="upper center", bbox_to_anchor=(0.5, -0.34))

    packs = ["4S 3.5 Ah\n(52 Wh)", "4S 5 Ah\n(74 Wh)", "4S 10 Ah\n(148 Wh)"]
    wh = [52, 74, 148]
    runtime = [w / sum(vals) for w in wh]
    real = [r * 0.85 * 0.80 / 1.2 for r in runtime]
    xs = np.arange(len(packs))
    ax2.bar(xs, runtime, color=[GREY, TEAL, NAVY], alpha=0.25, edgecolor=INK,
            lw=0.6, width=0.55, label="ideal (Wh ÷ W)")
    bars = ax2.bar(xs, real, color=[GREY, TEAL, NAVY], edgecolor=INK,
                   lw=0.6, width=0.55, label="realistic (×0.85 ×0.80 ÷1.2)")
    for b, r, ri in zip(bars, real, runtime):
        ax2.text(b.get_x() + b.get_width() / 2, ri + 0.08, f"{ri:.1f} h", ha="center",
                 fontsize=7.4, color=GREY)
        ax2.text(b.get_x() + b.get_width() / 2, r / 2, f"{r:.1f} h", ha="center",
                 va="center", fontsize=8, fontweight="bold", color="white")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(packs)
    ax2.axhline(1.0, color=RED, lw=1.0, ls="--")
    ax2.text(0.5, 1.07, "1 h target", fontsize=7.0, color=RED, ha="center")
    ax2.legend(fontsize=6.6, frameon=False, loc="upper left")
    ax2.set_ylabel("runtime (h)")
    ax2.set_ylim(0, 4.6)
    ax2.set_title("Pack size trade-off", fontsize=9.2, loc="left", color=NAVY,
                  fontweight="bold")
    ax2.grid(axis="y", color=LIGHT, lw=0.8)
    ax2.set_axisbelow(True)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.tick_params(labelsize=7.4)

    fig.subplots_adjust(wspace=0.35, bottom=0.30)
    save(fig, "fig09_power.png")


# --------------------------------------------------------------------------
# 10. Face expressions
# --------------------------------------------------------------------------
def _oled_pixel(ax, x, y, on=True, s=0.085):
    ax.add_patch(Rectangle((x - s / 2, y - s / 2), s * 0.92, s * 0.92,
                           facecolor="#C8F5C0" if on else "#0A1A12",
                           edgecolor="none", zorder=3))


def fig_face():
    """SSD1306 128×64 pixel-style faces — the team’s OLED choice."""
    fig, axes = plt.subplots(1, 6, figsize=(11.0, 2.55))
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
    for ax, mood in zip(axes, moods):
        ax.set_aspect("equal")
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-0.72, 0.78)
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((-1.08, -0.62), 2.16, 1.24,
                                    boxstyle="round,pad=0.01,rounding_size=0.06",
                                    facecolor="#07140D", edgecolor="#2A4A38", lw=1.6))
        rows = patterns[mood]
        s = 0.13
        ox, oy = -len(rows[0]) * s / 2 + s / 2, 0.28
        for r, line in enumerate(rows):
            for c, ch in enumerate(line):
                _oled_pixel(ax, ox + c * s, oy - r * s, on=(ch == "#"), s=s * 0.86)
        ax.set_title(mood, fontsize=8, color=NAVY, pad=2)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "fig10_face.png")


# --------------------------------------------------------------------------
# 11. Gantt
# --------------------------------------------------------------------------
def fig_gantt():
    tasks = [
        ("Literature, datasets, final BOM", 1, 2, NAVY),
        ("Print + assemble one leg", 2, 3, ORANGE),
        ("Bench-test one actuator, torque log", 3, 2, ORANGE),
        ("Dataset capture + labelling", 3, 4, TEAL),
        ("Baseline: HOG+SVM, colour threshold", 4, 2, GREY),
        ("YOLO training + export to NCNN", 5, 4, TEAL),
        ("Chassis, wiring, power, face display", 5, 4, ORANGE),
        ("Gait on the real robot", 6, 3, ORANGE),
        ("Full pipeline on board", 8, 3, NAVY),
        ("Integration + field trials", 10, 3, NAVY),
        ("Ablations, metrics, error analysis", 11, 3, TEAL),
        ("Report, demo video, defence", 12, 3, RED),
    ]
    fig, ax = plt.subplots(figsize=(10.8, 4.4))
    for i, (name, start, dur, c) in enumerate(tasks):
        y = len(tasks) - 1 - i
        ax.barh(y, dur, left=start - 0.5, height=0.55, color=c, alpha=0.9,
                edgecolor="white", lw=0.8)
        ax.text(0.6, y, name, ha="right", va="center", fontsize=8.6)
    milestones = [(6, "actuator gate"), (9, "first walk"), (13, "code freeze")]
    for wk, lab in milestones:
        ax.axvline(wk - 0.5, color=RED, lw=0.9, ls="--", alpha=0.7)
        ax.text(wk - 0.42, len(tasks) - 0.55, lab, rotation=90, fontsize=7.6,
                color=RED, va="top")
    ax.set_xlim(0.55, 14.5)
    ax.set_ylim(-0.8, len(tasks) - 0.2)
    ax.set_yticks([])
    ax.set_xticks(range(1, 15))
    ax.set_xlabel("week")
    ax.grid(axis="x", color=LIGHT, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(labelsize=8.2)
    save(fig, "fig11_gantt.png")


# --------------------------------------------------------------------------
# 12. Collection sequence storyboard
# --------------------------------------------------------------------------
def crab_icon(ax, cx, cy, s=1.0, face="idle"):
    body = Polygon([(cx - 1.4 * s, cy - 0.85 * s), (cx - 1.55 * s, cy),
                    (cx - 1.4 * s, cy + 0.85 * s), (cx - 0.35 * s, cy + 1.05 * s),
                    (cx + 0.55 * s, cy + 0.95 * s), (cx + 1.1 * s, cy + 0.55 * s),
                    (cx + 1.1 * s, cy - 0.55 * s), (cx + 0.55 * s, cy - 0.95 * s),
                    (cx - 0.35 * s, cy - 1.05 * s)],
                   closed=True, facecolor=ORANGE, edgecolor=INK, lw=1.0, zorder=3)
    ax.add_patch(body)
    for side in (1, -1):
        for dy in (0.62, 0.0, -0.62):
            hx, hy = cx + side * 1.4 * s, cy + dy * s
            kx, ky = cx + side * 1.9 * s, cy + (dy + 0.18) * s
            fx, fy = cx + side * 2.3 * s, cy + (dy + 0.26) * s
            ax.plot([hx, kx], [hy, ky], color=INK, lw=3.0, solid_capstyle="round", zorder=2)
            ax.plot([kx, fx], [ky, fy], color=INK, lw=2.4, solid_capstyle="round", zorder=2)
    ax.add_patch(Circle((cx - 0.45 * s, cy), 0.34 * s, facecolor=NAVY,
                        edgecolor="white", lw=0.8, zorder=4))
    if face == "happy":
        ax.add_patch(Arc((cx - 0.45 * s, cy - 0.05 * s), 0.26 * s, 0.18 * s,
                         theta1=200, theta2=340, color=TEAL, lw=1.4, zorder=5))


def fig_storyboard():
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 2.7))
    titles = ["1 · detect", "2 · approach", "3 · scoop", "4 · deposit"]
    for ax, t in zip(axes, titles):
        ax.set_xlim(0, 10)
        ax.set_ylim(-3.0, 3.6)
        ax.axis("off")
        ax.set_title(t, fontsize=8.8, color=NAVY, loc="left", fontweight="bold")
        ax.add_patch(Rectangle((0, -3.0), 10, 0.45, facecolor="#EEF2F0", edgecolor="none"))

    # 1 detect
    crab_icon(axes[0], 2.4, 0.3, 0.72)
    axes[0].add_patch(Rectangle((5.85, -0.55), 0.95, 0.85, fill=False, edgecolor=RED,
                                lw=1.2, ls="--"))
    axes[0].add_patch(Rectangle((6.0, -0.55), 0.6, 0.85, facecolor=TEAL, alpha=0.85,
                                edgecolor=INK, lw=0.8))
    axes[0].text(5.55, 1.15, "0.62 · bottle\n(x 0.71, y 0.04)", fontsize=6.4, color=RED)

    # 2 approach
    crab_icon(axes[1], 4.15, 0.3, 0.72)
    axes[1].add_patch(Rectangle((6.0, -0.55), 0.6, 0.85, facecolor=TEAL, alpha=0.85,
                                edgecolor=INK, lw=0.8))
    axes[1].annotate("", xy=(5.85, -0.9), xytext=(5.05, -0.9),
                     arrowprops=dict(arrowstyle="-|>", lw=1.3, color=ORANGE))
    axes[1].text(4.95, -1.35, "0.41 m", fontsize=6.8, color=ORANGE)

    # 3 scoop
    crab_icon(axes[2], 5.05, 0.3, 0.72)
    axes[2].add_patch(Polygon([(6.35, 0.25), (7.35, -0.10), (7.35, 0.55), (6.35, 0.75)],
                              closed=True, facecolor=GREY, edgecolor=INK, lw=0.8, zorder=2))
    axes[2].add_patch(Rectangle((6.45, 0.20), 0.55, 0.45, facecolor=TEAL, alpha=0.85,
                                edgecolor=TEAL, lw=0.8, zorder=3))
    axes[2].text(5.0, 1.65, "scoop lifts,\nlegs sweep in", fontsize=6.4, color=GREY)

    # 4 deposit
    crab_icon(axes[3], 4.5, 0.3, 0.72, face="happy")
    axes[3].add_patch(Rectangle((3.55, 0.05), 0.45, 0.55, facecolor=TEAL, alpha=0.85,
                                edgecolor=INK, lw=0.7, zorder=4))
    axes[3].text(3.0, 1.35, "in bin · sensor +1", fontsize=6.6, color=TEAL)

    fig.subplots_adjust(wspace=0.05)
    save(fig, "fig12_storyboard.png")


# --------------------------------------------------------------------------
# 13. Sweep Dynamics drive family (schematic)
# --------------------------------------------------------------------------
def fig_sweep_family():
    fig, axes = plt.subplots(1, 4, figsize=(11.4, 3.55))
    titles = [
        "Planetary  4:1",
        "Cycloidal  20:1",
        "Helical train  ~27:1",
        "Harmonic  26:1",
    ]
    notes = [
        "sun + planets + ring\nback-drives, 93 % η\nneeds 2–3 stages for legs",
        "eccentric disc in pins\nshock-tolerant, 91 % η\nchosen for the twelve hips",
        "printed helical teeth\nquiet, cheap, ±70′ backlash\nbench control, not a vendor file",
        "TPU flex spline\nbest backlash, 73.5 % η\nrejected: heat in a printed cup",
    ]

    # planetary
    ax = axes[0]
    ax.set_aspect("equal")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.35, 1.45)
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1.12, fill=False, edgecolor=INK, lw=1.6))
    ax.add_patch(Circle((0, 0), 0.32, facecolor=TEAL, edgecolor=INK, lw=0.8))
    for ang in (90, 210, 330):
        r = 0.62
        x, y = r * math.cos(math.radians(ang)), r * math.sin(math.radians(ang))
        ax.add_patch(Circle((x, y), 0.28, facecolor="#9BB8C9", edgecolor=INK, lw=0.8))
    ax.text(0, 0, "S", ha="center", va="center", fontsize=7, color="white", fontweight="bold")

    # cycloidal
    ax = axes[1]
    ax.set_aspect("equal")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.35, 1.45)
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1.12, fill=False, edgecolor=INK, lw=1.6))
    th = np.linspace(0, 2 * np.pi, 240)
    # simple cycloid-ish lobe
    x = 0.72 * np.cos(th) + 0.12 * np.cos(9 * th) + 0.08
    y = 0.72 * np.sin(th) + 0.12 * np.sin(9 * th)
    ax.plot(x, y, color=TEAL, lw=1.8)
    ax.add_patch(Circle((0.08, 0), 0.16, facecolor=ORANGE, edgecolor=INK, lw=0.7))
    for i in range(12):
        a = 2 * math.pi * i / 12
        ax.add_patch(Circle((1.0 * math.cos(a), 1.0 * math.sin(a)), 0.07,
                            facecolor=NAVY, edgecolor="none"))

    # helical
    ax = axes[2]
    ax.set_aspect("equal")
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.35, 1.45)
    ax.axis("off")
    for cx, r, n in ((-0.55, 0.38, 12), (0.55, 0.62, 18)):
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        xs = cx + r * np.cos(th)
        ys = r * np.sin(th)
        ax.plot(np.append(xs, xs[0]), np.append(ys, ys[0]), color=INK, lw=1.1)
        for x, y, a in zip(xs, ys, th):
            dx, dy = 0.10 * math.cos(a + 0.4), 0.10 * math.sin(a + 0.4)
            ax.plot([x, x + dx], [y, y + dy], color="#C9A96A", lw=1.5)
    ax.annotate("", xy=(0.12, 0), xytext=(-0.16, 0),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.2))

    # harmonic
    ax = axes[3]
    ax.set_aspect("equal")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.35, 1.45)
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1.12, fill=False, edgecolor=INK, lw=1.6))
    th = np.linspace(0, 2 * np.pi, 300)
    x = 0.78 * np.cos(th) * (1 + 0.08 * np.cos(2 * th))
    y = 0.62 * np.sin(th)
    ax.plot(x, y, color="#9BB8C9", lw=2.2)
    ax.add_patch(Circle((0.18, 0), 0.18, facecolor=ORANGE, edgecolor=INK, lw=0.7))
    ax.text(0, -0.05, "TPU", ha="center", va="center", fontsize=6.4, color=NAVY)

    for ax, t, n in zip(axes, titles, notes):
        ax.set_title(t, fontsize=8.6, color=NAVY, fontweight="bold", loc="left")
        ax.text(0, -1.28, n, ha="center", va="top", fontsize=6.6, color=GREY)
    fig.subplots_adjust(wspace=0.12)
    save(fig, "fig13_sweep.png")


# --------------------------------------------------------------------------
# 14. CAD reuse vs custom
# --------------------------------------------------------------------------
def fig_cad():
    fig, ax = plt.subplots(figsize=(11.2, 3.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.03, 0.18, 0.42, 0.72,
        "Jumper  (open crab we already have)\n\n"
        "22 DoF tactile servos, 1.8–2.8 kg\n"
        "RK3576 + 6 TOPS NPU, 5 MP camera\n"
        "two 0.9″ round TFTs, indoor only\n"
        "400 × 400 × 200 mm, 4 legs + 2 claws\n"
        "files: URDF + 35 collision STLs (not CAD)\n\n"
        "Keep: crab stance, pet behaviours,\n"
        "silhouette, gait vocabulary.",
        fc="#E8EDF3", fs=7.8)
    box(ax, 0.55, 0.18, 0.42, 0.72,
        "SCUTTLE  (what we print)\n\n"
        "12 custom Sweep joints, ~3.2 kg\n"
        "Pi 5 we already own + ESP32-CAM\n"
        "one 1.3″ OLED face, outdoor paving\n"
        "300 × 220 mm shell + scoop + 1 L bin\n\n"
        "Custom: actuator mounts, collector,\n"
        "camera height, electronics tray.",
        fc="#E7F3F1", fs=7.8)
    ax.annotate("", xy=(0.55, 0.54), xytext=(0.45, 0.54),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.6))
    ax.text(0.50, 0.60, "reuse\nproportions", ha="center", fontsize=7.2, color=TEAL)
    ax.text(0.03, 0.05, "Decision: remix the crab, do not clone the 22-servo commercial layout.",
            fontsize=8.0, color=NAVY, fontweight="bold")
    save(fig, "fig14_cad.png")


# --------------------------------------------------------------------------
# 15. Two software modes
# --------------------------------------------------------------------------
def fig_modes():
    fig, ax = plt.subplots(figsize=(11.2, 2.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.02, 0.13, 0.46, 0.82, "", fc="#E7F3F1", ec=TEAL, lw=1.4)
    box(ax, 0.52, 0.13, 0.46, 0.82, "", fc="#FDF3D8", ec="#C9A96A", lw=1.4)
    ax.text(0.25, 0.86, "MODE 1  ·  LITTER", ha="center", fontsize=10,
            color=TEAL, fontweight="bold")
    ax.text(0.75, 0.86, "MODE 2  ·  PET / CRAB", ha="center", fontsize=10,
            color="#9A7A25", fontweight="bold")
    ax.text(0.05, 0.74,
            "YOLO11n on the Pi 5\n"
            "homography → walk-to-target\n"
            "scoop, bin IR count, SEARCH loop\n"
            "OLED: working / happy / oops\n"
            "dashboard: live boxes + mAP log",
            fontsize=8.8, va="top", color=INK, linespacing=1.45)
    ax.text(0.55, 0.74,
            "HSV ball follow + Haar faces\n"
            "idle dance, curious tilt, sleep\n"
            "IMU pat → happy wiggle\n"
            "OLED: idle / curious / sleepy\n"
            "dashboard: pose + interaction log",
            fontsize=8.8, va="top", color=INK, linespacing=1.45)
    ax.text(0.50, 0.04, "One physical button and one toggle on the web dashboard. Same robot, two pipelines.",
            ha="center", fontsize=7.6, color=GREY)
    save(fig, "fig15_modes.png")


# --------------------------------------------------------------------------
# 16. Motor options (the only bought part of each joint)
# --------------------------------------------------------------------------
def fig_motors():
    fig, ax = plt.subplots(figsize=(11.2, 3.9))
    labels = ["N20 micro\nDC", "GB37 geared\nDC", "775 brushed\nDC", "2804 gimbal\nBLDC",
              "4008 gimbal\nBLDC", "NEMA 17\n42-34"]
    mass = [18, 120, 310, 52, 80, 220]
    usable = [0.15, 0.8, 1.2, 1.1, 2.0, 4.0]  # N·m after a 20:1 (or existing gear) — schematic
    colors = [GREY, GREY, ORANGE, "#9BB8C9", TEAL, RED]
    x = np.arange(len(labels))
    bars = ax.bar(x - 0.18, mass, width=0.36, color=colors, edgecolor=INK, lw=0.6,
                  label="motor mass (g)")
    ax2 = ax.twinx()
    ax2.plot(x + 0.18, usable, color=NAVY, marker="o", lw=1.6, label="est. joint torque after 20:1 (N·m)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.4)
    ax.set_ylabel("motor mass (g)")
    ax2.set_ylabel("estimated joint torque (N·m)")
    ax.set_ylim(0, 380)
    ax2.set_ylim(0, 5.2)
    ax2.axhline(2.0, color=NAVY, ls="--", lw=0.9, alpha=0.7)
    ax2.text(-0.4, 2.08, "joint needs ≈ 2 N·m continuous", fontsize=7.2, color=NAVY)
    ax.set_title("Motors we would actually buy — gears are printed", fontsize=9.4,
                 loc="left", color=NAVY, fontweight="bold")
    ax.spines[["top"]].set_visible(False)
    ax2.spines[["top"]].set_visible(False)
    ax.grid(axis="y", color=LIGHT, lw=0.8)
    ax.set_axisbelow(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.0, frameon=False, loc="upper left")
    ax.annotate("chosen", xy=(4, 80), xytext=(3.15, 250),
                fontsize=7.4, color=TEAL,
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9))
    save(fig, "fig16_motors.png")


if __name__ == "__main__":
    fig_robot()
    fig_arch()
    fig_gearbox()
    fig_torque()
    fig_pipeline()
    fig_fsm()
    fig_gait()
    fig_geometry()
    fig_power()
    fig_face()
    fig_gantt()
    fig_storyboard()
    fig_sweep_family()
    fig_cad()
    fig_modes()
    fig_motors()
