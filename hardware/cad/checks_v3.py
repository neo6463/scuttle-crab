"""SCUTTLE v3 verification: static interference, full joint sweeps, yaw limits,
adjacent legs, stair-climbing capability, mass, gait search, and printability.

Outputs written to analysis_v3/. Called from build_v3.py (check | gait).
"""
from __future__ import annotations

import json
import math
import os
import pickle
import time

import numpy as np

import analysis_gait as AG
import assembly_v3 as AV
import body_v2 as B
import checks as CK
import components as C
import massprops as MP
import parts_spider as PS
from geom import Rz, T

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis_v3")

C.MASS.update({
    "bat_holder": 10.0,
    "cell_18650": 47.0,
    "M3x8_socket": 0.85,
    "M3x8_csk": 0.7,
    "M3x45_socket": 2.8,
    "M2.5x8_socket": 0.5,
    "M2.5x6_socket": 0.4,
})
MP.HARNESS = (48.0, np.array([-5.0, 0.0, 118.0]))

DESIGNED = list(CK.DESIGNED) + [
    ("hip_mount", "tray"), ("hip_mount", "yaw_servo"), ("hip_mount", "M3_insert"), ("hip_mount", "M3x8"),
    ("hip_mount", "M2x8"), ("M3_insert", "M3x8"), ("M3_insert", "M3x10"),
    ("tray", "M3x8"), ("tray", "pi5"), ("tray", "M2.5x8"), ("pi5", "M2.5x8"),
    ("tray", "bat_holder"), ("bat_holder", "cell"), ("tray", "tof_"), ("tray", "shell"),
    ("tray", "face"), ("face", "oled"), ("face", "cam_"), ("tray", "oled"),
    ("shell", "face"), ("shell", "strip"), ("shell", "rear_bar"), ("shell", "vent_"), ("tof_frame", "tray"),
    ("coxa_cap", "yaw_horn"), ("coxa_cap", "coxa"), ("coxa_cap", "M2x6"), ("coxa_cap", "M3x8"),
    ("yaw_horn", "M2x6"), ("coxa", "M3x8"), ("coxa", "M3_insert"),
    ("coxa", "yaw_bearing"), ("coxa", "M2x8"), ("coxa", "lift_servo"),
    ("femur_horn", "spider_tibia"), ("femur_pivot", "spider_tibia"),
    ("femur_horn", "M3x45"), ("femur_pivot", "M3x45"), ("femur_pivot", "M3_nyloc"),
    ("spider_tibia", "M3x45"), ("M3x45", "M3_nyloc"),
    ("spider_tibia", "knee_accent"), ("spider_tibia", "foot_cap"),
    ("femur_horn", "lift_horn"), ("femur_horn", "M2x8"), ("lift_horn", "M2x8"),
    ("femur_pivot", "lift_bearing"),
]

DESIGNED_GAPS = list(CK.DESIGNED_GAPS) + [
    ("coxa", "hip_mount"), ("coxa_cap", "hip_mount"), ("coxa_cap", "tray"), ("coxa", "yaw_horn"),
    ("coxa_cap", "yaw_servo"), ("coxa", "yaw_servo"), ("coxa", "femur_pivot"),
    ("femur_horn", "lift_servo"), ("spider_tibia", "coxa"), ("spider_tibia", "coxa_cap"),
    ("shell", "pi5"), ("tray", "cam_"), ("cam_", "pi5"), ("cam_", "bat_holder"),
    ("oled", "cam_"), ("shell", "cam_"), ("shell", "oled"), ("tof_", "pi5"),
    ("tray", "cell"), ("shell", "tof_"), ("hip_mount", "oled"),
    ("vent_", "face"), ("vent_", "cam_"), ("vent_", "oled"), ("vent_", "pi5"),
    ("vent_", "bat_holder"), ("vent_", "cell"), ("shell", "face"), ("shell", "bat_holder"),
    ("shell", "cell"),
]

FASTENERS = ("M2x8_self_tap", "M2x6_self_tap", "M3_insert", "M3x8", "M2.5x8", "M2.5x6",
             "M3x10_button", "M3x45_socket", "M3_nyloc", "shim_", "spacer_")
ENGAGE = [
    ("M2x8_self_tap", "hip_mount"), ("M2x8_self_tap", "coxa"), ("M2x8_self_tap", "lift_horn"),
    ("M2x6_self_tap", "coxa_cap"), ("M2x6_self_tap", "yaw_horn"),
    ("M3_insert", "hip_mount"), ("M3_insert", "coxa"),
    ("M3x8", "tray"), ("M3x8", "coxa_cap"), ("M3x8", "M3_insert"),
    ("M3x45", "M3_nyloc"), ("M2.5x8", "tray"), ("M2.5x8", "pi5"),
]


def _designed(a, b):
    return any((x in a and y in b) or (x in b and y in a) for x, y in DESIGNED)


def _designed_gap(a, b):
    return any((x in a and y in b) or (x in b and y in a) for x, y in DESIGNED_GAPS)


def classify_row(r):
    a, b = r["a"], r["b"]
    fa, fb = any(f in a for f in FASTENERS), any(f in b for f in FASTENERS)
    if r["status"] == "INTERFERENCE":
        if fa or fb:
            hit = any((x in a and y in b) or (x in b and y in a) for x, y in ENGAGE)
            return "designed engagement" if hit else "INTERFERENCE"
        if _designed(a, b):
            return "designed contact"
        return "INTERFERENCE"
    if r["status"] == "close (<1 mm)":
        if fa or fb:
            return "fastener stack contact"
        if _designed(a, b):
            return "designed contact"
        if _designed_gap(a, b):
            return "designed clearance"
    return r["status"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def dump(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


# ------------------------------------------------------------------ 1. static


def static(m, MC):
    insts = m.instances(AV.stand_pose(m.P))
    rows = CK.static_check(m, MC, insts)
    for r in rows:
        r["status"] = classify_row(r)
    bad = [r for r in rows if r["status"] == "INTERFERENCE"]
    close = [r for r in rows if r["status"] == "close (<1 mm)"]
    log(f"static: {len(rows)} near pairs, {len(bad)} interferences, {len(close)} undesigned gaps < 1 mm")
    for r in bad + close:
        log("   ", r)
    return rows


# ------------------------------------------------------------------ 2. sweeps


def body_env(m, MC):
    env = None
    for it in m.instances(AV.stand_pose(m.P), fasteners=True):
        if it.group != "body":
            continue
        mm = MC.placed_manifold(it)
        env = mm if env is None else env + mm
    return env


def pod_groups_v3(m, MC):
    """Moving manifolds of one spider pod: static, coxa, leg (including dual knee accents)."""
    grp = {"static": [], "coxa": [], "leg": []}
    ka_shift = T(0.0, -(m.P.pod.tibia_t - 0.3), 0.0)
    for n, (s, g) in m.pod_parts.items():
        if n == "knee_accent":
            grp[g].append(MC.manifold(n))
            grp[g].append(MC.manifold(n).transform(ka_shift[:3, :4]))
        else:
            grp[g].append(MC.manifold(n))
    for n, (s, M, g, kind) in m.pod_comps.items():
        grp[g].append(MC.manifold(kind).transform(M[:3, :4]))
    out = {}
    for g, lst in grp.items():
        u = lst[0]
        for mm in lst[1:]:
            u = u + mm
        out[g] = u
    return out


YAW_LIMIT = {"LM": 45.0, "RM": 45.0}


def yaw_range(P, leg):
    lim = YAW_LIMIT.get(leg)
    lo, hi = P.pod.yaw_min, P.pod.yaw_max
    return (max(lo, -lim), min(hi, lim)) if lim else (lo, hi)


def _min_gap_list(mv, targets, search=10.0):
    """Fast AABB-filtered min_gap & overlap volume across a list of (manifold, bb) targets."""
    b = mv.bounding_box()
    lo, hi = np.array(b[:3]), np.array(b[3:])
    best_g, tot_v = search, 0.0
    for tgt, (t0, t1) in targets:
        sep = np.maximum(0.0, np.maximum(lo - t1, t0 - hi))
        d = float(np.linalg.norm(sep))
        if d >= min(search, best_g):
            continue
        v = (mv ^ tgt).volume()
        if v > 0.01:
            tot_v += v
            best_g = 0.0
        else:
            g = tgt.min_gap(mv, min(search, best_g))
            if g < best_g:
                best_g = g
    return best_g, tot_v


def sweep(m, MC, yaw_step=10):
    P = m.P
    G = pod_groups_v3(m, MC)
    own_static = MC.manifold("hip_mount") + MC.manifold("MG90S").transform(PS.yaw_servo_T(P)[:3, :4])
    hfast = None
    for (s, M, g, kind) in m.pod_fast:
        if g == "static":
            mm = MC.manifold(kind).transform(M[:3, :4])
            hfast = mm if hfast is None else hfast + mm
    stat = G["static"] + hfast
    body_list = []
    for it in m.instances(AV.stand_pose(P), fasteners=True):
        if it.group == "body":
            mm = MC.placed_manifold(it)
            b = mm.bounding_box()
            body_list.append((mm, (np.array(b[:3]), np.array(b[3:]))))
    statics = {}
    for leg in P.LEGS:
        mm = stat.transform(B.pod_M(P, leg)[:3, :4])
        b = mm.bounding_box()
        statics[leg] = (mm, (np.array(b[:3]), np.array(b[3:])))
    coxa_local = G["coxa"]

    worst = {}
    for leg in P.LEGS:
        env_list = body_list + [statics[o] for o in P.LEGS if o != leg]
        Mp = B.pod_M(P, leg)
        own = own_static.transform(Mp[:3, :4])
        ob = own.bounding_box()
        own_list = [(own, (np.array(ob[:3]), np.array(ob[3:])))]
        y0, y1 = yaw_range(P, leg)
        yaws = sorted(set(list(range(int(y0), int(y1) + 1, yaw_step)) + [int(y0), int(y1)]))
        for th in yaws:
            Mc = Mp @ Rz(th)
            cx = G["coxa"].transform(Mc[:3, :4])
            for tn, tgts in (("body + other pods", env_list), ("own hip_mount+servo", own_list)):
                gap, v = _min_gap_list(cx, tgts, 3.0)
                k = (leg, "coxa group", tn)
                cur = worst.get(k)
                if cur is None or gap < cur[0] or v > cur[2]:
                    worst[k] = (gap, (th, 0.0), max(v, cur[2] if cur else 0.0))
            for al in (P.pod.lift_min, -15.0, 0.0, 20.0, 45.0, P.pod.lift_max):
                Ml = Mc @ PS.lift_rot(P, al) @ T(P.pod.c, 0.0, P.pod.z_L)
                lg = G["leg"].transform(Ml[:3, :4])
                for tn, tgts in (("body + other pods", env_list), ("own hip_mount+servo", own_list)):
                    gap, v = _min_gap_list(lg, tgts, 3.0)
                    k = (leg, "leg group", tn)
                    cur = worst.get(k)
                    if cur is None or gap < cur[0] or v > cur[2]:
                        worst[k] = (gap, (th, al), max(v, cur[2] if cur else 0.0))
        # Also check leg group vs own coxa across all lift angles (at yaw=0)
        own_cx = coxa_local.transform(Mp[:3, :4])
        ob_cx = own_cx.bounding_box()
        own_cx_list = [(own_cx, (np.array(ob_cx[:3]), np.array(ob_cx[3:])))]
        for al in (P.pod.lift_min, -15.0, 0.0, 20.0, 45.0, P.pod.lift_max):
            Ml = Mp @ PS.lift_rot(P, al) @ T(P.pod.c, 0.0, P.pod.z_L)
            lg = G["leg"].transform(Ml[:3, :4])
            gap, v = _min_gap_list(lg, own_cx_list, 3.0)
            k = (leg, "leg group", "own coxa+servo")
            cur = worst.get(k)
            if cur is None or gap < cur[0] or v > cur[2]:
                worst[k] = (gap, (0, al), max(v, cur[2] if cur else 0.0))

    rows = [dict(leg=k[0], moving=k[1], against=k[2], yaw_range=yaw_range(P, k[0]),
                 min_gap_mm=round(v[0], 2), at_yaw_lift=v[1], overlap_mm3=round(v[2], 2))
            for k, v in worst.items()]
    for r in rows:
        if r["min_gap_mm"] < 0.8 or r["overlap_mm3"] > 0.01:
            log("    sweep", r)
    log("sweep: worst gap", min(r["min_gap_mm"] for r in rows), "max overlap", max(r["overlap_mm3"] for r in rows))
    return rows


def yaw_limits(m, MC, step=5):
    P = m.P
    G = pod_groups_v3(m, MC)
    body = [(it.name, MC.placed_manifold(it)) for it in m.instances(AV.stand_pose(P), fasteners=True)
            if it.group == "body"]
    stat = [(n, MC.manifold(n)) for n, (s, g) in m.pod_parts.items() if g == "static"]
    stat += [(kind, MC.manifold(kind).transform(M[:3, :4])) for (s, M, g, kind) in m.pod_fast if g == "static"]
    stat += [("yaw_servo", MC.manifold("MG90S").transform(PS.yaw_servo_T(P)[:3, :4]))]

    rows = []
    for leg in P.LEGS:
        tg = list(body)
        for o in P.LEGS:
            if o != leg:
                Mo = B.pod_M(P, o)
                tg += [(f"{o}/{n}", s.transform(Mo[:3, :4])) for n, s in stat]
        Mp = B.pod_M(P, leg)
        for al in (P.pod.lift_min, 0.0, 20.0, 45.0, P.pod.lift_max):
            free, hit = set(), {}
            for th in range(int(P.pod.yaw_min), int(P.pod.yaw_max) + 1, step):
                Mc = Mp @ Rz(th)
                Ml = Mc @ PS.lift_rot(P, al) @ T(P.pod.c, 0.0, P.pod.z_L)
                mv = G["coxa"].transform(Mc[:3, :4]) + G["leg"].transform(Ml[:3, :4])
                b = mv.bounding_box()
                lo, hi = np.array(b[:3]), np.array(b[3:])
                worst = (99.0, None)
                for n, s in tg:
                    sb = s.bounding_box()
                    if np.any(lo - 1.0 > np.array(sb[3:])) or np.any(np.array(sb[:3]) - 1.0 > hi):
                        continue
                    v = (mv ^ s).volume()
                    g = -v if v > 0.01 else mv.min_gap(s, 1.0)
                    if g < worst[0]:
                        worst = (g, n)
                if worst[0] >= 0.5:
                    free.add(th)
                else:
                    hit[th] = worst[1]
            a = b_ = 0
            while a - step in free:
                a -= step
            while b_ + step in free:
                b_ += step
            rows.append(dict(leg=leg, lift=al, free_yaw=(a, b_), first_hit=[hit.get(a - step), hit.get(b_ + step)]))
        lims = [r["free_yaw"] for r in rows if r["leg"] == leg]
        log(f"yaw limits {leg}: free {max(l[0] for l in lims)}..{min(l[1] for l in lims)} deg at every lift")
    return rows


# ------------------------------------------------------------------ 3. adjacent legs


def adjacent(m, MC, step=5, amax=45):
    P = m.P
    G = pod_groups_v3(m, MC)
    cache = {}

    def pose(leg, th, al):
        k = (leg, th, al)
        if k not in cache:
            Mp = B.pod_M(P, leg)
            Mc = Mp @ Rz(th)
            Ml = Mc @ PS.lift_rot(P, al) @ T(P.pod.c, 0.0, P.pod.z_L)
            cache[k] = G["coxa"].transform(Mc[:3, :4]) + G["leg"].transform(Ml[:3, :4])
        return cache[k]

    lifts = ((0.0, 0.0), (40.0, 0.0), (0.0, 40.0))
    out = {}
    for a, b in (("LF", "LM"), ("LM", "LR"), ("LF", "RF"), ("LR", "RR")):
        ok, worst = 0, None
        for A_ in range(step, amax + 1, step):
            ring = [(ta, tb) for ta in range(-A_, A_ + 1, step) for tb in range(-A_, A_ + 1, step)
                    if max(abs(ta), abs(tb)) == A_]
            bad = []
            for ta, tb in ring:
                for la, lb in lifts:
                    g, _ = CK.pair_gap(pose(a, ta, la), pose(b, tb, lb), 6.0)
                    if g < 2.0:
                        bad.append(dict(yaw_a=ta, yaw_b=tb, lift_a=la, lift_b=lb, gap=round(g, 2)))
                        break
            if bad:
                worst = bad[:4]
                break
            ok = A_
        out[f"{a}-{b}"] = dict(box_deg=ok, first_failures=worst)
        log(f"adjacent {a}-{b}: both legs free within +-{ok} deg yaw", worst[:1] if worst else "")
    return out


# ------------------------------------------------------------------ 4. stair climbing & clearances


def stair_analysis(m, MC):
    P = m.P
    insts = m.instances(AV.stand_pose(P), fasteners=True)
    # Lowest point on body + hip_mount + coxa in standing pose
    belly_z = 999.0
    for it in insts:
        if it.group != "body" and it.key in ("hip_mount", "coxa", "coxa_cap", "M3x10_button", "MG90S"):
            bb = MC.placed_manifold(it).bounding_box()
            belly_z = min(belly_z, float(bb[2]))
    tray_z = B.floor_z(P)

    # Foot height above ground across lift range
    R = AG.Robot(P, np.array([0.0, 0.0, 82.0]), 650.0)
    z_max = float(R.fk("LF", 0.0, P.pod.lift_max)[2])
    z_min = float(R.fk("LF", 0.0, P.pod.lift_min)[2])
    # Max reachable foot height at +80 deg, and torque when placing front foot on 45-60 mm step
    # (in climb_pose at lift=+54 deg, foot z_B ~ 50 mm; body can also pitch/raise via lift_min=-30 deg)
    z_at_crouch_drop = float(-R.fk("LF", 0.0, P.pod.lift_min)[2])   # how much extra body lift lift_min=-30 gives
    climb_max_step = z_max + z_at_crouch_drop
    # Foot reach radial distance at lift=0 and lift=54
    f0 = R.fk("LF", 0.0, 0.0)
    f58 = R.fk("LF", 0.0, 58.0)
    res = dict(
        belly_ground_clearance_mm=round(belly_z, 1),
        tray_underside_mm=round(tray_z, 1),
        max_foot_lift_mm=round(z_max, 1),
        min_foot_z_mm=round(z_min, 1),
        body_rise_capacity_mm=round(z_at_crouch_drop, 1),
        theoretical_max_step_mm=round(climb_max_step, 1),
        nominal_stance_radius_LF_mm=round(float(math.hypot(f0[0], f0[1])), 1),
        step50_foot_z_at_58deg_mm=round(float(f58[2]), 1),
        step50_foot_x_at_0yaw_mm=round(float(f58[0]), 1),
    )
    log("stair metrics:", res)
    return res


# ------------------------------------------------------------------ 5. mass & gait


def mass(m, MC):
    MM = MP.MassModel(m.P, MC)
    tot, com, rows = MM.totals(m.instances(AV.stand_pose(m.P)))
    by = {}
    for (name, key, cat, g, cB) in rows:
        grp = "pods (x6)" if "/" in name and name.split("/")[0] in m.P.LEGS else "body"
        by[grp] = by.get(grp, 0.0) + g
    log(f"mass {tot:.0f} g, COM {np.round(com, 1).tolist()}  ({ {k: round(v) for k, v in by.items()} })")
    return dict(
        total_g=round(tot, 1),
        com_B_mm=np.round(com, 1).tolist(),
        by_group={k: round(v, 1) for k, v in by.items()},
        parts=[dict(name=r[0], key=r[1], cat=r[2], g=round(r[3], 2)) for r in rows],
    )


def configs(m, MC):
    P = m.P
    MM = MP.MassModel(P, MC)
    st = AV.stand_pose(P)
    c_, m_ = {}, {}

    def put(k, **kw):
        mm, cc, _ = MM.totals(m.instances(st, fasteners=True, **kw))
        c_[k], m_[k] = cc, mm

    put("6")
    for leg in P.LEGS:
        put(f"5-{leg}", removed=(leg,))
        put(f"5p-{leg}", parked=(leg,))
    put("4", removed=("LM", "RM"))
    put("4p", parked=("LM", "RM"))
    for leg, partner in (("LM", "RM"), ("RM", "LM")):
        put(f"fb-{leg}", removed=(leg,), parked=(partner,))
    return c_, m_


ADJ_V3 = (("LF", "LM"), ("LM", "LR"), ("RF", "RM"), ("RM", "RR"), ("LF", "RF"), ("LR", "RR"))
TARGET = {"6": 25.0, "5": 15.0, "4": 12.0}
TAU_RELAXED = 0.58      # fallback static-torque ceiling (dynamic still < 70% of stall)


def eval_many(jobs, n=8):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(n, len(jobs)), initializer=os.nice, initargs=(10,)) as pool:
        return pool.map(AG._job, jobs, chunksize=1)


def search(P, c_, m_, log=log):
    import itertools
    rob = lambda k: AG.Robot(P, c_[k], m_[k])
    out = {}
    R6 = rob("6")
    for mk, name, strokes in (
        (AG.tripod, "6 legs - tripod", (18.0, 22.0, 26.0, 30.0)),
        (AG.tetrapod6, "6 legs - tetrapod", (16.0, 20.0, 22.0, 24.0)),
        (AG.wave6, "6 legs - wave (5 in stance)", (12.0, 14.0, 16.0, 18.0)),
    ):
        out[name] = (R6, eval_many([(R6, mk(st, sp)) for st in strokes for sp in (0.0, 10.0, -10.0)]))
        log(name, "searched")

    grid = dict(stroke=(12.0, 16.0, 20.0), comp=(10.0, 18.0, 25.0), lat=(0.0,),
                sway=(5.0, 8.0, 11.0), y_off=(0.0, 6.0), rear_bias=(0.0, 0.25), fwd=(0.0, 6.0))
    gridm = dict(stroke=(16.0, 22.0), comp=(15.0, 30.0, 45.0), lat=(0.0,),
                 sway=(5.0, 8.0, 11.0), y_off=(0.0, 5.0, 10.0), rear_bias=(0.0, 0.25), fwd=(0.0,))
    for miss in AG.SEQ:
        Rp = rob(f"5p-{miss}")
        g_ = gridm if miss[1] == "M" else grid
        jobs = [(Rp, AG.five_crawl(miss, *v)) for v in itertools.product(*g_.values())]
        if miss[1] == "M":
            partner = ("R" if miss[0] == "L" else "L") + "M"
            Rf = rob(f"fb-{miss}")
            yc = -float(c_[f"fb-{miss}"][1])
            jobs += [(Rf, AG.four_leg(st, lat, 0.25, sw, y0, f"5 legs - {miss} lost ({partner} parked, 4-leg crawl)"))
                     for st in (22.0, 30.0) for lat in (15.0, 30.0) for sw in (10.0, 14.0, 18.0) for y0 in (0.0, yc)]
        res = eval_many(jobs)
        out[f"5 legs - {miss} lost"] = ({"5": Rp, "4": rob(f"fb-{miss}") if miss[1] == "M" else None}, res)
        log(miss, "searched", len(res))

    R4 = rob("4p")
    out["4 legs - crawl (middle pair lost)"] = (R4, eval_many(
        [(R4, AG.four_leg(st, lat, a, sw)) for st in (18.0, 25.0, 32.0) for lat in (0.0, 15.0, 30.0)
         for a in (0.25, 0.5) for sw in (8.0, 12.0, 16.0, 20.0)]))
    log("4-leg searched")
    return out


def feasible(sm, tau_frac=0.4):
    S = AG.STALL_6V
    return (sm["limits_ok"] and sm["max_slip"] < 0.5 and sm["max_tau"] <= tau_frac * S
            and sm["max_tau_dyn"] < 0.7 * S and sm["td_err"] < 6.0 and sm["per_err"] < 0.5)


def leg_tracks(g, smp):
    n = len(smp)
    th = {l: np.full(n, np.nan) for l in g.legs}
    al = {l: np.full(n, np.nan) for l in g.legs}
    for i, s in enumerate(smp):
        for l, r in s["legs"].items():
            th[l][i], al[l][i] = r["th"], r["al"]
    for l in g.legs:
        t, a = th[l], al[l]
        idx = np.arange(n)
        good = ~np.isnan(t)
        if good.sum() < 2:
            continue
        t2 = np.interp(idx, idx[good], t[good], period=n)
        a2 = np.interp(idx, idx[good], a[good], period=n)
        bump = np.zeros(n)
        sw = np.where(~good)[0]
        if len(sw):
            runs, cur = [], [sw[0]]
            for k in sw[1:]:
                if k == cur[-1] + 1:
                    cur.append(k)
                else:
                    runs.append(cur)
                    cur = [k]
            runs.append(cur)
            for rr in runs:
                for j, k in enumerate(rr):
                    bump[k] = 35.0 * math.sin(math.pi * (j + 1) / (len(rr) + 1))
        th[l], al[l] = t2, a2 + bump
    return th, al


def clearance(m, G, g, smp):
    P = m.P
    th, al = leg_tracks(g, smp)
    n = len(smp)
    worst = (99.0, None)
    for i in range(0, n, max(1, n // 48)):
        posed = {}

        def pose(leg):
            if leg not in posed:
                Mp = B.pod_M(P, leg)
                Mc = Mp @ Rz(round(float(th[leg][i]), 1))
                Ml = Mc @ PS.lift_rot(P, round(float(al[leg][i]), 1)) @ T(P.pod.c, 0.0, P.pod.z_L)
                posed[leg] = G["coxa"].transform(Mc[:3, :4]) + G["leg"].transform(Ml[:3, :4])
            return posed[leg]

        for a, b in ADJ_V3:
            if a not in g.legs or b not in g.legs:
                continue
            gap, _ = CK.pair_gap(pose(a), pose(b), 6.0)
            if gap < worst[0]:
                worst = (gap, (a, b, round(float(th[a][i]), 1), round(float(th[b][i]), 1), round(smp[i]["phase"], 3)))
    return worst


def yaw_extremes(g, smp):
    th, _ = leg_tracks(g, smp)
    return {l: (round(float(np.nanmin(th[l])), 1), round(float(np.nanmax(th[l])), 1))
            for l in g.legs if not np.all(np.isnan(th[l]))}


def within_yaw_limits(P, g, smp):
    return all(yaw_range(P, l)[0] - 1e-6 <= lo and hi <= yaw_range(P, l)[1] + 1e-6
               for l, (lo, hi) in yaw_extremes(g, smp).items())


def choose(m, G, robots, cands, target, log=log, tau_frac=0.4):
    feas = [c for c in cands if feasible(c[2], tau_frac) and c[2]["min_margin"] > 0]
    good = sorted([c for c in feas if c[2]["min_margin"] >= target],
                  key=lambda c: (-round(c[2]["speed"], 1), -c[2]["min_margin"]))
    rest = sorted([c for c in feas if c[2]["min_margin"] < target], key=lambda c: -c[2]["min_margin"])
    tried = 0
    for c, meets in [(c, True) for c in good] + [(c, False) for c in rest]:
        g = c[0]
        R = robots if not isinstance(robots, dict) else (robots["4"] if len(g.legs) == 4 else robots["5"])
        gg, smp, sm = AG.evaluate(R, g)
        if not within_yaw_limits(m.P, gg, smp):
            continue
        gap, at = clearance(m, G, gg, smp)
        tried += 1
        if gap >= 1.0:
            return (gg, smp, sm), meets, gap, at, tried
        if tried >= 25:
            break
    return None, False, None, None, tried


def gait(model_fn):
    import subprocess
    import sys
    m, MC = model_fn()
    os.makedirs(OUT, exist_ok=True)
    c_, m_ = configs(m, MC)
    cfg = os.path.join(OUT, ".configs.pkl")
    with open(cfg, "wb") as fh:
        pickle.dump((c_, m_), fh)
    sp = os.path.join(OUT, ".gait_search.pkl")
    if "--reuse-search" in sys.argv and os.path.exists(sp):
        log("reusing the saved gait search", sp)
    else:
        log("configs saved; gait search in a light subprocess (8 niced workers) ...")
        r = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "search", cfg],
                           cwd=os.path.dirname(__file__))
        if r.returncode:
            raise SystemExit("gait search failed")
    with open(sp, "rb") as fh:
        found = pickle.load(fh)
    G = pod_groups_v3(m, MC)

    v2_map = {}
    v2_p = os.path.join(ROOT, "analysis_v2", "gait_results_v2.json")
    if os.path.exists(v2_p):
        for r in json.load(open(v2_p)).get("gaits", []):
            v2_map[r["name"]] = r.get("min_margin")

    rows = []
    for name, (robots, cands) in found.items():
        tgt = TARGET["6" if name.startswith("6") else "5" if name.startswith("5") else "4"]
        res, meets, gap, at, tried = choose(m, G, robots, cands, tgt)
        relaxed = False
        if res is None:
            res, meets, gap, at, tried2 = choose(m, G, robots, cands, tgt, tau_frac=TAU_RELAXED)
            tried += tried2
            relaxed = res is not None
        if res is None:
            log(f"  {name}: no collision-free feasible gait in the grid ({tried} tried)")
            rows.append(dict(name=name, found=False))
            continue
        g, smp, sm = res
        row = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in sm.items()
               if isinstance(v, (int, float, str, bool))}
        row.update(
            name=name, chosen=g.name, legs=len(g.legs), stroke=g.stroke, th0=g.th0,
            target=tgt, meets_target=meets, leg_clearance_mm=round(gap, 2), clearance_at=at,
            yaw_extremes=yaw_extremes(g, smp), relaxed_torque=relaxed,
            tau_pct_of_stall=round(100 * sm["max_tau"] / AG.STALL_6V),
            tau_dyn_pct_of_stall=round(100 * sm["max_tau_dyn"] / AG.STALL_6V),
            v2_min_margin=v2_map.get(name),
        )
        rows.append(row)
        log(f"  {name:44s} margin {sm['min_margin']:5.1f} mm (v2 {v2_map.get(name)}) "
            f"speed {sm['speed']:.0f} mm/s  tau {row['tau_pct_of_stall']}%  legs >= {gap:.1f} mm")
    dump("gait_results_v3.json", dict(
        com_B_mm={k: np.round(v, 1).tolist() for k, v in c_.items()},
        mass_g={k: round(v, 1) for k, v in m_.items()},
        gaits=rows,
    ))
    return rows


# ------------------------------------------------------------------ 6. printability


def printability(meshes, table, P):
    rows = []
    for n, mm in meshes.items():
        fn, ctr, area = mm.face_normals, mm.triangles_center, mm.area_faces
        above = ctr[:, 2] > 0.25
        steep = (fn[:, 2] < -math.sin(math.radians(50))) & above
        ext = mm.bounds[1] - mm.bounds[0]
        rows.append(dict(
            part=n, qty=table[n]["qty"], material=table[n]["mat"], how=table[n]["why"],
            print_bbox_mm=[round(float(e), 1) for e in ext],
            fits_bed=bool(np.all(ext <= [P.printer.bed_x, P.printer.bed_y, P.printer.bed_z])),
            overhang_gt50deg_mm2=round(float(area[steep].sum()), 1),
            volume_cm3=round(mm.volume / 1000, 2),
            watertight=bool(mm.is_watertight),
        ))
    return rows


def main(model_fn):
    import build_v3 as BV3
    m, MC = model_fn()
    out = {}
    out["static"] = static(m, MC)
    out["sweep"] = sweep(m, MC)
    out["yaw_limits"] = yaw_limits(m, MC)
    out["adjacent"] = adjacent(m, MC)
    out["stair"] = stair_analysis(m, MC)
    out["mass"] = mass(m, MC)
    meshes = BV3.print_meshes(m, MC)
    out["printability"] = printability(meshes, BV3.print_table(), m.P)
    for r in out["printability"]:
        log("   print", r["part"], r["print_bbox_mm"], "fits" if r["fits_bed"] else "TOO BIG",
            "watertight" if r["watertight"] else "NOT WATERTIGHT",
            f"overhang={r['overhang_gt50deg_mm2']}mm2", f"{r['volume_cm3']} cm3")
    dump("checks_v3.json", out)
    return out


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "search":
        P = PS.load()
        with open(sys.argv[2], "rb") as fh:
            c_, m_ = pickle.load(fh)
        found = search(P, c_, m_)
        with open(os.path.join(OUT, ".gait_search.pkl"), "wb") as fh:
            pickle.dump(found, fh)
