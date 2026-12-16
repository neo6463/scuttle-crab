"""Mass properties + gait / stability analysis -> analysis/*.png, *.csv, *.md, *.json"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon

import analysis_gait as AG
import assembly as A
import massprops as MP
import params
import parts_body as PB

OUT = os.path.join(os.path.dirname(HERE), "analysis")

# chart palette (validated: dataviz validate_palette.js, light mode, 4 adjacent slots)
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#9a9a9a", "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titleweight": "bold", "axes.titlesize": 11, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.dpi": 130, "savefig.bbox": "tight",
})


def configs(model, MM):
    P = model.P
    out_c, out_m = {}, {}
    m, c, _ = MM.totals(model.instances(A.stand_pose(P)))
    out_c["6"], out_m["6"] = c, m
    for leg in P.LEGS:
        m, c, _ = MM.totals(model.instances(A.stand_pose(P), removed=(leg,)))
        out_c[f"5-{leg}"], out_m[f"5-{leg}"] = c, m
    m, c, _ = MM.totals(model.instances(A.stand_pose(P), removed=("LM", "RM")))
    out_c["4"], out_m["4"] = c, m
    # disabled-but-attached variants (leg folded up to lift +70 deg)
    m, c, _ = MM.totals(model.instances(A.stand_pose(P), parked=("LM", "RM")))
    out_c["4p"], out_m["4p"] = c, m
    for leg in P.LEGS:
        m, c, _ = MM.totals(model.instances(A.stand_pose(P), parked=(leg,)))
        out_c[f"5p-{leg}"], out_m[f"5p-{leg}"] = c, m
    for leg, partner in (("LM", "RM"), ("RM", "LM")):
        m, c, _ = MM.totals(model.instances(A.stand_pose(P), removed=(leg,), parked=(partner,)))
        out_c[f"fb-{leg}"], out_m[f"fb-{leg}"] = c, m
    return out_c, out_m


def series(smp, key):
    ph = np.array([s["phase"] for s in smp])
    if key == "margin":
        y = np.array([s["margin"] for s in smp])
    elif key == "tau":
        y = np.array([max((r["tau"] for r in s["legs"].values()), default=0) for s in smp])
    elif key == "tau_dyn":
        y = np.array([max((r["tau_dyn"] for r in s["legs"].values()), default=0) for s in smp])
    o = np.argsort(ph)
    return ph[o], y[o]


def label_end(ax, x, y, text, color, dy=0.0):
    ax.annotate(text, (x[-1], y[-1]), xytext=(6, dy), textcoords="offset points", va="center", fontsize=9,
                color=INK)
    ax.plot([x[-1]], [y[-1]], "o", ms=4, color=color)


def plot_lines(best_sel, key, ylabel, title, fname, refs=()):
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    offs = [0, 0, 0, 0]
    ends = []
    for (lab, (g, smp, sm)), col in zip(best_sel, (C1, C2, C3, C4)):
        x, y = series(smp, key)
        ax.plot(x, y, color=col, lw=2.0, label=lab)
        ends.append((y[-1], lab, col, x, y))
    # de-collide end labels
    ends.sort(key=lambda e: e[0])
    last = -1e9
    rng = ax.get_ylim()[1] - ax.get_ylim()[0]
    for (yv, lab, col, x, y) in ends:
        pos = max(yv, last + 0.07 * rng)
        ax.annotate(lab.split(" (")[0], (x[-1], yv), xytext=(1.012, pos), textcoords=("axes fraction", "data"),
                    va="center", fontsize=8.5, color=INK, annotation_clip=False)
        ax.plot([x[-1]], [yv], "o", ms=4, color=col)
        last = pos
    for (yv, txt) in refs:
        ax.axhline(yv, color="#8c8c8c", lw=1.0, ls=(0, (4, 3)))
        ax.text(0.005, yv, " " + txt, va="bottom", ha="left", fontsize=8.5, color=INK2, transform=ax.get_yaxis_transform())
    ax.set_xlim(0, 1)
    ax.set_xlabel("gait cycle phase")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.5)
    fig.savefig(os.path.join(OUT, fname))
    plt.close(fig)


def body_outline(P):
    poly = PB.octagon(P)
    return np.array(poly.exterior.coords)


def plot_support(P, best_sel, fname):
    fig, axs = plt.subplots(2, 2, figsize=(9.2, 9.0))
    ob = body_outline(P)
    for ax, (lab, (g, smp, sm)), col in zip(axs.flat, best_sel, (C1, C2, C3, C4)):
        crit = min(smp, key=lambda s: s["margin"])
        x0 = crit["x"]
        Mb = AG.body_T(crit["x"], crit["state"])
        o = (Mb @ np.c_[ob, np.zeros(len(ob)), np.ones(len(ob))].T).T
        ax.fill(o[:, 0] - x0, o[:, 1], color="#f1f1f1", ec="#9a9a9a", lw=1.0, zorder=1)
        feet = np.array([crit["feet"][l][:2] for l in crit["stance"]])
        from shapely.geometry import MultiPoint
        hg = MultiPoint([tuple(p) for p in feet]).convex_hull
        hull = np.array(hg.exterior.coords if hg.geom_type == "Polygon" else hg.coords)
        ax.add_patch(MplPolygon(hull - [x0, 0], closed=True, fc=col, alpha=0.18, ec=col, lw=2.0, zorder=2))
        ax.plot(feet[:, 0] - x0, feet[:, 1], "o", ms=8, color=col, mec="white", mew=1.5, zorder=4)
        for l in crit["stance"]:
            f = crit["feet"][l]
            ax.annotate(l, (f[0] - x0, f[1]), xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK)
        # swing legs: hip position marker
        for l in crit["swing"]:
            hp = (Mb @ AG.Robot(P, [0, 0, 0], 1).M[l] @ np.array([0, 0, 0, 1.0]))[:2]
            ax.plot(hp[0] - x0, hp[1], "o", ms=7, mfc="white", mec=INK2, mew=1.3, zorder=4)
            ax.annotate(l + " (swing)", (hp[0] - x0, hp[1]), xytext=(6, 4), textcoords="offset points", fontsize=8,
                        color=INK2)
        com = np.array([s["com"][:2] - [s["x"] - x0 + x0, 0] for s in smp])
        path = np.array([[s["com"][0] - s["x"], s["com"][1]] for s in smp])
        ax.plot(path[:, 0] + (crit["com"][0] - x0) - (crit["com"][0] - crit["x"]), path[:, 1], color=INK2, lw=1.0,
                zorder=3)
        ax.plot(crit["com"][0] - x0, crit["com"][1], marker="X", ms=10, color=INK, zorder=5)
        ax.set_title(f"{lab}\nmin. margin {sm['min_margin']:.1f} mm (stroke {sm['stroke']:.0f} mm)", loc="left",
                     fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlim(-175, 175)
        ax.set_ylim(-175, 175)
        ax.set_xlabel("x (mm, forward)")
        ax.set_ylabel("y (mm, left)")
    fig.suptitle("Support polygon at the least-stable instant (X = COM, grey line = COM path in body frame)",
                 x=0.02, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname))
    plt.close(fig)


def plot_five(best, fname):
    legs = ("LF", "LM", "LR", "RF", "RM", "RR")
    sms = [best[f"5 legs - {l} lost"][0][2] for l in legs]
    gaits = [best[f"5 legs - {l} lost"][0][0] for l in legs]
    v_park = [sm["min_margin"] for sm in sms]
    v_rem = [sm.get("min_margin_alt", np.nan) for sm in sms]
    x = np.arange(len(legs))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    b1 = ax.bar(x - w / 2 - 0.01, v_park, w, color=C1, label="leg disabled, folded up (searched case)")
    b2 = ax.bar(x + w / 2 + 0.01, v_rem, w, color=C2, label="leg removed (or partner folded, fallback)")
    for bars, vals in ((b1, v_park), (b2, v_rem)):
        for bb_, v in zip(bars, vals):
            ax.text(bb_.get_x() + bb_.get_width() / 2, max(v, 0) + 0.5, f"{v:.1f}", ha="center", va="bottom",
                    fontsize=8.5, color=INK)
    ax.axhline(15.0, color="#8c8c8c", lw=1.0, ls=(0, (4, 3)))
    ax.text(len(legs) - 0.5, 15.0, "target 15 mm ", va="bottom", ha="right", fontsize=8.5, color=INK2)
    ax.axhline(0.0, color="#8c8c8c", lw=0.8)
    lab = [f"{l}\n{'4-leg fallback' if len(g.legs) == 4 else '5-leg crawl'}" for l, g in zip(legs, gaits)]
    ax.set_xticks(x, lab, fontsize=8.5)
    ax.set_ylabel("min. static stability margin (mm)")
    ax.set_title("Single-leg loss: worst static margin over the gait cycle", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8.5)
    ax.grid(axis="x", visible=False)
    fig.savefig(os.path.join(OUT, fname))
    plt.close(fig)


def plot_crawl_body(sel, fname):
    g, smp, sm = sel
    ph = np.array([s["phase"] for s in smp])
    st = np.array([s["state"] for s in smp])
    mg = np.array([s["margin"] for s in smp])
    fig, axs = plt.subplots(3, 1, figsize=(8.0, 6.6), sharex=True)
    axs[0].plot(ph, mg, color=C1, lw=2.0)
    axs[0].set_ylabel("margin (mm)")
    axs[1].plot(ph, st[:, 0], color=C1, lw=2.0)
    axs[1].set_ylabel("body sway y (mm)")
    axs[2].plot(ph, st[:, 1], color=C1, lw=2.0)
    axs[2].set_ylabel("body height\nchange (mm)")
    axs[2].set_xlabel("gait cycle phase")
    # swing bands
    for ax in axs:
        cur, start = None, 0
        for s in smp + [dict(phase=1.0, swing=[None])]:
            sw = s["swing"][0] if s["swing"] else None
            if sw != cur:
                if cur:
                    ax.axvspan(start, s["phase"], color="#eeeeee", zorder=0)
                    if ax is axs[0]:
                        ax.text((start + s["phase"]) / 2, 1.02, f"{cur} swing", transform=ax.get_xaxis_transform(),
                                ha="center", va="bottom", fontsize=8, color=INK2)
                cur, start = sw, s["phase"]
    axs[0].set_title("Four-leg intermittent crawl (middle legs removed): body motion\n", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname))
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    P = params.load()
    model = A.Model(P)
    MC = A.MeshCache(model.S)
    MM = MP.MassModel(P, MC)
    com, mass = configs(model, MM)
    cache = os.path.join(OUT, ".gait_cache.pkl")
    if "--cached" in sys.argv and os.path.exists(cache):
        import pickle
        with open(cache, "rb") as fh:
            best, allc = pickle.load(fh)
    else:
        best, allc = AG.run(P, com, mass)
        import pickle
        with open(cache, "wb") as fh:
            pickle.dump((best, allc), fh)
    # yaw-servo torque: horizontal traction allowance (10 % of the foot load) on the lever from the yaw axis
    # to the foot (c + r cos(psi0 + lift)); lift torque is already in the samples
    Rk = AG.Robot(P, np.zeros(3), 1.0)
    for n, ((g, smp, sm), ok) in best.items():
        ty = 0.0
        for smpl in smp:
            for l, r in smpl["legs"].items():
                if np.isfinite(r["F"]):
                    lever = Rk.c + Rk.r * math.cos(Rk.psi0 + math.radians(r["al"]))
                    ty = max(ty, 0.10 * r["F"] * lever * AG.NM_TO_KGFCM)
        sm["max_tau_yaw"] = ty
        sm["max_foot_N"] = max((r["F"] for smpl in smp for r in smpl["legs"].values() if np.isfinite(r["F"])),
                               default=0.0)
    AG.write_tables(best, OUT)
    names = list(best)
    sel = [("6 legs - tripod", best["6 legs - tripod"][0]), ("6 legs - tetrapod", best["6 legs - tetrapod"][0])]
    worst5 = min((n for n in names if n.startswith("5 legs")), key=lambda n: best[n][0][2]["min_margin"])
    sel.append((worst5 + " (worst case)", best[worst5][0]))
    sel.append(("4 legs - crawl (middle pair lost)", best["4 legs - crawl (middle pair lost)"][0]))
    plot_lines(sel, "margin", "static stability margin (mm)", "Static stability margin over one gait cycle",
               "gait_margin_vs_phase.png", refs=((0.0, "tip-over boundary"),))
    plot_lines(sel, "tau", "max. lift-servo torque (kgf·cm)", "Lift-servo torque (static, worst stance leg)",
               "gait_lift_torque_vs_phase.png",
               refs=((0.4 * AG.STALL_6V, "40 % of 6 V stall (continuous)"), (AG.STALL_6V, "MG90S stall @ 6 V")))
    plot_support(P, sel, "support_polygons.png")
    plot_five(best, "five_leg_margins.png")
    plot_crawl_body(best["4 legs - crawl (middle pair lost)"][0], "four_leg_crawl_body.png")
    res = {
        "mass_g": {k: round(float(v), 1) for k, v in mass.items()},
        "com_B_mm": {k: [round(float(c), 1) for c in v] for k, v in com.items()},
        "best": {n: dict(meets_target=bool(ok), neutral_yaw_offsets_deg=g.th0, schedule=g.schedule, phase=g.phase,
                         **{k: (list(map(float, v)) if isinstance(v, tuple) else
                                (float(v) if isinstance(v, (float, np.floating)) else v))
                            for k, v in sm.items()})
                 for n, ((g, smp, sm), ok) in best.items()},
        "assumptions": dict(t_swing_s=AG.T_SWING, t_shift_s=AG.T_SHIFT, stall_6v_kgfcm=AG.STALL_6V,
                            horizontal_allowance=0.10, swing_lift_deg=35.0),
    }
    with open(os.path.join(OUT, "gait_results.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    # candidate tables (all evaluated variants)
    with open(os.path.join(OUT, "gait_candidates.csv"), "w", newline="") as fh:
        import csv
        w = csv.writer(fh)
        w.writerow(["config", "stroke", "x_bias", "th0", "schedule", "min_margin", "max_slip", "td_err", "per_err",
                    "max_tau", "max_tau_dyn", "yaw_range", "lift_range", "limits_ok", "speed"])
        for n, cs in allc.items():
            for (g, smp, sm) in cs:
                sch = ";".join(f"{a[0]}:{a[1]}" + (f":{a[2]}" if len(a) > 2 else "") for a in g.schedule)
                w.writerow([n, g.stroke, getattr(g, "x_bias", 0.0), json.dumps(g.th0), sch, f"{sm['min_margin']:.2f}",
                            f"{sm['max_slip']:.2f}", f"{sm['td_err']:.2f}", f"{sm.get('per_err', 0.0):.2f}",
                            f"{sm['max_tau']:.2f}", f"{sm['max_tau_dyn']:.2f}", AG.fmt(sm['yaw_range']),
                            AG.fmt(sm['lift_range']), sm['limits_ok'], f"{sm['speed']:.1f}"])
    for n, ((g, smp, sm), ok) in best.items():
        print(f"{n:34s} ok={ok!s:5} stroke={sm['stroke']:.0f} th0={g.th0} m={sm['min_margin']:.1f} "
              f"alt={sm.get('min_margin_alt', float('nan')):.1f} slip={sm['max_slip']:.2f} td={sm['td_err']:.1f} "
              f"per={sm['per_err']:.2f} tau={sm['max_tau']:.2f}/{sm['max_tau_dyn']:.2f} "
              f"yaw={AG.fmt(sm['yaw_range'])} lift={AG.fmt(sm['lift_range'])} v={sm['speed']:.0f}mm/s")
    print("mass", {k: round(float(v)) for k, v in mass.items()})
    print("com", {k: np.round(v, 1).tolist() for k, v in com.items()})


if __name__ == "__main__":
    main()
