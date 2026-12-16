"""Quasi-static gait analysis of SCUTTLE (2 active DOF per leg).

Model
-----
* A stance foot is fixed on the ground.  A 2-DOF leg can only hold its foot on
  a torus around its yaw axis: in the pod frame the foot must satisfy
  (rho - c)^2 + (z - z_L)^2 = r^2  (rho = radial distance from the yaw axis).
* The body pose (x prescribed by the gait; y, height, roll, pitch, yaw free)
  is solved by least squares so that every stance foot satisfies its torus
  constraint (weight 50 per mm) while the body stays as close as possible to
  the nominal pose.  The constraint residual that remains is foot *slip*.
* Static stability margin = signed distance from the COM ground projection to
  the edge of the support polygon (convex hull of stance feet).
* Vertical foot loads: least-norm non-negative forces satisfying force and
  moment equilibrium.  Lift-servo torque = F * horizontal lever (foot to lift
  axis).  A 10 % horizontal (traction/acceleration) allowance acting on the
  64 mm vertical lever is reported separately.
"""
from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np
import shapely.geometry as sg
from scipy.optimize import least_squares, lsq_linear

import parts_body as PB
from geom import T, Rx, Ry, Rz

G_N_PER_G = 9.80665e-3
STALL_6V = 2.2                    # kgf.cm, MG90S at 6 V (datasheet)
NM_TO_KGFCM = 1.0 / 98.0665       # N.mm -> kgf.cm


# ----------------------------------------------------------------- robot


class Robot:
    def __init__(self, P, com_B, mass_g):
        self.P = P
        self.c, self.zL = P.pod.c, P.pod.z_L
        fx, fz = P.pod.foot
        self.r = math.hypot(fx, fz)
        self.psi0 = math.atan2(fz, fx)
        self.M = {leg: PB.pod_M(P, leg) for leg in P.LEGS}
        self.Mi = {leg: np.linalg.inv(M) for leg, M in self.M.items()}
        self.com_B = np.asarray(com_B, float)
        self.mass = mass_g

    def fk(self, leg, th, al):
        a = self.psi0 + math.radians(al)
        rho = self.c + self.r * math.cos(a)
        z = self.zL + self.r * math.sin(a)
        t = math.radians(th)
        return (self.M[leg] @ np.array([rho * math.cos(t), rho * math.sin(t), z, 1.0]))[:3]

    def ik(self, leg, fB):
        q = self.Mi[leg] @ np.append(fB, 1.0)
        th = math.degrees(math.atan2(q[1], q[0]))
        u = math.hypot(q[0], q[1]) - self.c
        v = q[2] - self.zL
        res = math.hypot(u, v) - self.r
        al = math.degrees(math.atan2(v, u) - self.psi0)
        return th, al, res, u, v

    def neutral(self, leg, th0):
        return self.fk(leg, th0, 0.0)


def body_T(x, s):
    y, dz, roll, pitch, yaw = s
    return T(x, y, dz) @ Rz(yaw) @ Ry(pitch) @ Rx(roll)


def solve_pose(R, x, feet, y_t, s0):
    """feet: {leg: world xyz}.  Returns state (y, dz, roll, pitch, yaw), residuals."""
    legs = list(feet)
    F = np.array([feet[l] for l in legs])

    def fun(s):
        Mi = np.linalg.inv(body_T(x, s))
        out = []
        for l, f in zip(legs, F):
            fB = (Mi @ np.append(f, 1.0))[:3]
            out.append(50.0 * R.ik(l, fB)[2])
        y, dz, roll, pitch, yaw = s
        out += [0.6 * (y - y_t), 1.0 * dz, 2.0 * roll, 2.0 * pitch, 2.0 * yaw]
        return np.array(out)

    sol = least_squares(fun, s0, method="lm", xtol=1e-10, ftol=1e-10)
    s = sol.x
    Mi = np.linalg.inv(body_T(x, s))
    info = {}
    for l, f in zip(legs, F):
        fB = (Mi @ np.append(f, 1.0))[:3]
        info[l] = R.ik(l, fB)
    return s, info


def support_margin(feet_xy, com_xy):
    if len(feet_xy) < 3:
        return -99.0, None
    hull = sg.MultiPoint([tuple(p) for p in feet_xy]).convex_hull
    if hull.geom_type != "Polygon":
        return -99.0, None
    pt = sg.Point(*com_xy)
    d = hull.exterior.distance(pt)
    return (d if hull.contains(pt) else -d), hull


def leg_loads(feet_xy, com_xy, W):
    n = len(feet_xy)
    A = np.vstack([np.ones(n), feet_xy[:, 0] - com_xy[0], feet_xy[:, 1] - com_xy[1]])
    b = np.array([W, 0.0, 0.0])
    big = 1e3
    AA = np.vstack([A * big / np.array([[W], [100.0], [100.0]]), np.eye(n) * 1e-3])
    bb = np.concatenate([b * big / np.array([W, 100.0, 100.0]), np.zeros(n)])
    sol = lsq_linear(AA, bb, bounds=(0, np.inf))
    return sol.x


# --------------------------------------------------------------- gaits


@dataclass
class Gait:
    name: str
    legs: tuple                    # legs present
    stroke: float                  # foot stroke relative to body (mm)
    th0: dict                      # neutral yaw offsets (deg)
    kind: str = "wave"             # wave (continuous) | crawl (intermittent)
    beta: float = 0.5
    phase: dict = field(default_factory=dict)   # lift-off phase per leg (wave)
    schedule: list = field(default_factory=list)  # crawl: ("shift", dx_frac, y_t[, hover_leg]) | ("swing", leg)
    lift_swing: float = 35.0
    x_bias: float = 0.0            # body carried this far ahead of its foothold pattern (mm)


def td_target(R, g, nb, l, x, y_cmd):
    """Touchdown point: front end of the leg's planned stance line, relative
    to the COMMANDED body position (x, y_cmd, heading 0), i.e. footholds are
    planned in the world along the nominal body path, as a real controller
    does.  (Placing them relative to the actual, momentary pose lets the body
    drift laterally from cycle to cycle - no periodic gait.)  A 2-DOF leg
    reaches the ground only on a ring around its yaw axis, so this point is
    generally a few mm off the ring at the pre-touchdown pose; that distance
    is reported as 'td_err' (the body pose re-settles on touchdown)."""
    p = T(x, y_cmd, 0.0) @ np.append(nb[l] + np.array([g.stroke / 2, 0.0, 0.0]), 1.0)
    return np.array([p[0], p[1], 0.0])


CYCLES = 3        # simulated cycles; the last one is recorded, the one before checks periodicity


def simulate(R, g: Gait, n=240):
    """Kinematic simulation; returns the samples of the last of CYCLES cycles
    (each sample also carries 'per_err': change of the body state against the
    same instant one cycle earlier - ~0 when the gait is periodic).
    Feet land exactly on their planned stance lines; the body pose follows
    from the stance constraints.  'td_err' = how far the landing point is from
    the leg's reachable set at the pre-touchdown pose (= slip or pose jump
    the controller has to absorb)."""
    nb = {l: R.neutral(l, g.th0.get(l, 0.0)) - np.array([g.x_bias, 0.0, 0.0]) for l in g.legs}
    s = np.zeros(5)
    samples = []
    if g.kind == "wave":
        v = g.stroke / g.beta
        # integer sample arithmetic so phase boundaries are exact
        n_sw = int(round((1 - g.beta) * n))
        off = {l: int(round(g.phase[l] * n)) for l in g.legs}
        feet = {}
        for l in g.legs:
            k_ph = (0 - off[l]) % n
            if k_ph >= n_sw:
                e = (k_ph - n_sw) / (n - n_sw)
                feet[l] = np.array([nb[l][0] + g.stroke / 2 - e * g.stroke, nb[l][1], 0.0])
            else:
                feet[l] = None
        prev = {}
        for k in range(CYCLES * n):
            t = k / n
            x = v * t
            stance, td_err, new = {}, 0.0, []
            for l in g.legs:
                if (k - off[l]) % n < n_sw:
                    feet[l] = None
                else:
                    if feet[l] is None:
                        feet[l] = td_target(R, g, nb, l, x, 0.0)
                        new.append(l)
                    stance[l] = feet[l]
            for l in new:   # landing error at the pre-touchdown pose
                Mi = np.linalg.inv(body_T(x, s))
                td_err = max(td_err, abs(R.ik(l, (Mi @ np.append(feet[l], 1.0))[:3])[2]))
            s_prev = s.copy()
            s, info = solve_pose(R, x, stance, 0.0, s)
            if k >= (CYCLES - 2) * n:
                kk = k % n
                if k >= (CYCLES - 1) * n:
                    sm = analyse(R, g, kk / n, x, s, stance, info, [l for l in g.legs if l not in stance])
                    sm["td_err"] = td_err
                    sm["jump"] = np.abs(s - s_prev)[1:4].max() if new else 0.0
                    sm["per_err"] = float(np.abs(s - prev[kk]).max())
                    samples.append(sm)
                else:
                    prev[kk] = s.copy()
    else:
        steps = crawl_steps(g)
        N = len(steps)
        feet = {l: nb[l].copy() for l in g.legs}
        x, yt0 = 0.0, 0.0
        prev = {}
        for cyc in range(CYCLES):
            for idx, (item, j, m) in enumerate(steps):
                td_err = 0.0
                if item[0] == "shift":
                    x += item[1] * g.stroke / m
                    yt = yt0 + (item[2] - yt0) * (j + 1) / m
                    if j == m - 1:
                        yt0 = item[2]
                    hover = item[3] if len(item) > 3 else None   # leg unloaded during the shift
                    stance = {l: feet[l] for l in g.legs if l != hover}
                    swing = [hover] if hover else []
                else:
                    yt, leg = yt0, item[1]
                    stance, swing = {l: feet[l] for l in g.legs if l != leg}, [leg]
                s, info = solve_pose(R, x, stance, yt, s)
                if item[0] == "swing" and j == m - 1:
                    feet[leg] = td_target(R, g, nb, leg, x, yt)
                    Mi = np.linalg.inv(body_T(x, s))
                    td_err = abs(R.ik(leg, (Mi @ np.append(feet[leg], 1.0))[:3])[2])
                if cyc == CYCLES - 2:
                    prev[idx] = s.copy()
                elif cyc == CYCLES - 1:
                    sm = analyse(R, g, idx / N, x, s, stance, info, swing)
                    sm["td_err"] = td_err
                    sm["jump"] = 0.0
                    sm["per_err"] = float(np.abs(s - prev[idx]).max())
                    samples.append(sm)
    return samples


def analyse(R, g, ph, x, s, stance, info, swing):
    W = R.mass * G_N_PER_G
    Mb = body_T(x, s)
    com = (Mb @ np.append(R.com_B, 1.0))[:3]
    legs = list(stance)
    fxy = np.array([[stance[l][0], stance[l][1]] for l in legs])
    margin, hull = support_margin(fxy, com[:2])
    F = leg_loads(fxy, com[:2], W) if margin > -50 else np.full(len(legs), np.nan)
    rows = {}
    for l, f in zip(legs, F):
        th, al, res, u, v = info[l]
        tau = f * abs(u) * NM_TO_KGFCM
        tau_dyn = (f * abs(u) + 0.10 * f * abs(v)) * NM_TO_KGFCM
        rows[l] = dict(th=th, al=al, slip=abs(res), F=f, tau=tau, tau_dyn=tau_dyn)
    return dict(phase=ph, x=x, state=s.copy(), com=com, margin=margin, stance=legs, swing=list(swing),
                feet={l: stance[l].copy() for l in legs}, legs=rows)


def summarise(g, samples, R):
    m = [sm["margin"] for sm in samples]
    slip = max((r["slip"] for sm in samples for r in sm["legs"].values()), default=0)
    tau = max((r["tau"] for sm in samples for r in sm["legs"].values()), default=0)
    tau_d = max((r["tau_dyn"] for sm in samples for r in sm["legs"].values()), default=0)
    th = [r["th"] for sm in samples for r in sm["legs"].values()]
    al = [r["al"] for sm in samples for r in sm["legs"].values()]
    st = np.array([sm["state"] for sm in samples])
    P = R.P
    lim_ok = (min(th) >= P.pod.yaw_min and max(th) <= P.pod.yaw_max and min(al) >= P.pod.lift_min
              and max(al) + g.lift_swing <= P.pod.lift_max + 1e-6)
    viol = (max(0.0, P.pod.yaw_min - min(th)) + max(0.0, max(th) - P.pod.yaw_max)
            + max(0.0, P.pod.lift_min - min(al)) + max(0.0, max(al) + g.lift_swing - P.pod.lift_max)
            + 20.0 * max(0.0, slip - 0.5) + max(0.0, max(sm["td_err"] for sm in samples) - 6.0)
            + 20.0 * max(0.0, tau - 0.4 * STALL_6V) + 20.0 * max(0.0, tau_d - 0.7 * STALL_6V)
            + 5.0 * max(0.0, max(sm.get("per_err", 0.0) for sm in samples) - 0.5))
    return dict(
        violation=viol,
        td_err=max(sm["td_err"] for sm in samples), jump=max(sm["jump"] for sm in samples),
        per_err=max(sm.get("per_err", 0.0) for sm in samples),
        name=g.name, legs=len(g.legs), stroke=g.stroke, kind=g.kind, x_bias=g.x_bias,
        th0=json.dumps({k: round(v, 1) for k, v in g.th0.items() if v}),
        min_margin=min(m), mean_margin=float(np.mean(m)), max_slip=slip,
        max_tau=tau, max_tau_dyn=tau_d, yaw_range=(min(th), max(th)), lift_range=(min(al), max(al)),
        dz_range=(st[:, 1].min(), st[:, 1].max()), roll=np.abs(st[:, 2]).max(), pitch=np.abs(st[:, 3]).max(),
        yaw_body=np.abs(st[:, 4]).max(), y_range=(st[:, 0].min(), st[:, 0].max()), limits_ok=lim_ok,
        travel_per_cycle=g.stroke / g.beta if g.kind == "wave" else g.stroke,
    )


# --------------------------------------------------------- configurations

SEQ = ("LR", "LM", "LF", "RR", "RM", "RF")


def tripod(stroke, spread=0.0):
    th0 = {"LF": -spread, "RF": spread, "LR": spread, "RR": -spread}
    ph = {l: (0.0 if l in ("LF", "RM", "LR") else 0.5) for l in SEQ}
    return Gait("6 legs - tripod", SEQ, stroke, th0, "wave", 0.5, ph)


def tetrapod6(stroke, spread=0.0):
    """Two legs swing at a time (diagonal pairs), four in stance (beta = 2/3)."""
    th0 = {"LF": -spread, "RF": spread, "LR": spread, "RR": -spread}
    ph = {"LR": 0.0, "RF": 0.0, "LM": 1 / 3, "RR": 1 / 3, "LF": 2 / 3, "RM": 2 / 3}
    return Gait("6 legs - tetrapod", SEQ, stroke, th0, "wave", 2 / 3, ph)


def wave6(stroke, spread=0.0):
    """One leg at a time, five in stance (beta = 5/6) - over-constrained for 2-DOF legs."""
    th0 = {"LF": -spread, "RF": spread, "LR": spread, "RR": -spread}
    ph = {l: i / 6 for i, l in enumerate(SEQ)}
    return Gait("6 legs - wave (5 in stance)", SEQ, stroke, th0, "wave", 5 / 6, ph)


NEIGH = {"LF": {"LM": -1}, "LR": {"LM": +1}, "RF": {"RM": +1}, "RR": {"RM": -1},
         "LM": {"LF": +1, "LR": -1}, "RM": {"RF": -1, "RR": +1}}


def five_leg(missing, stroke, comp):
    """Neighbours of the missing leg yaw `comp` deg towards the gap."""
    legs = tuple(l for l in SEQ if l != missing)
    th0 = {l: s * comp for l, s in NEIGH[missing].items()}
    ph = {l: i / 5 for i, l in enumerate(legs)}
    return Gait(f"5 legs - {missing} removed", legs, stroke, th0, "wave", 4 / 5, ph)


def five_crawl(missing, stroke, comp, sway, y_off=0.0, lat=0.0, rear_bias=0.0, fwd=0.0):
    """Five legs, intermittent crawl with FOUR feet down at every instant.
    With 2-DOF legs each planted foot removes one body DOF, so the body cannot
    shift sideways while five feet are down.  Therefore, for each leg (rear to
    front, left side then right side):
      shift: the body moves forward and sways to y_i while the leg that swings
             next is unloaded (hovering) -> 4 feet down = 2 body DOF;
      swing: that leg steps forward, the body stays still.
    y_i = y_off * (side away from the missing leg) + sway * (side away from the
    swinging leg).  Forward shift before a rear-leg swing is (1 + rear_bias)
    times, before a front-leg swing (1 - rear_bias) times the mean (COM moves
    ahead before a rear foot lifts).  Neighbours of the gap yaw `comp` deg
    towards it; the other corner legs yaw `lat` deg towards lateral.  `fwd`
    carries the body that far away from a missing front/rear corner, along
    x, over its foothold pattern (the footholds shift the other way)."""
    legs = tuple(l for l in SEQ if l != missing)
    th0 = {l: v for l, v in {"LF": lat, "RF": -lat, "LR": -lat, "RR": lat}.items() if l in legs}
    th0.update({l: sv * comp for l, sv in NEIGH[missing].items()})
    away_from_missing = +1.0 if missing[0] == "R" else -1.0
    w = {l: (1 + rear_bias if l[1] == "R" else 1 - rear_bias if l[1] == "F" else 1.0) for l in legs}
    wsum = sum(w.values())
    sched = []
    for l in legs:
        ys = away_from_missing * y_off + (-sway if l[0] == "L" else sway)
        sched.append(("shift", w[l] / wsum, ys, l))
        sched.append(("swing", l))
    xb = fwd if missing[1] == "R" else (-fwd if missing[1] == "F" else 0.0)
    return Gait(f"5 legs - {missing} lost", legs, stroke, th0, "crawl", 0.8, schedule=sched, x_bias=xb)


def crawl_steps(g):
    steps = []
    for item in g.schedule:
        m = 30 if item[0] == "shift" else 24
        steps += [(item, j, m) for j in range(m)]
    return steps


def four_leg(stroke, lat, a_frac, sway, y0=0.0, name="4 legs - crawl (middle pair lost)"):
    """Corner legs only (middle legs removed or parked); intermittent crawl
    LR, LF, RR, RF.  Corner legs yawed `lat` deg towards lateral.  Body
    shifts (fraction of the stroke) only while all four feet are down (4 feet
    = 2 body DOF, so x and y can both be commanded); `sway` = lateral COM
    shift away from the swinging side, `y0` = constant lateral offset that
    recentres an off-centre COM."""
    th0 = {"LF": lat, "RF": -lat, "LR": -lat, "RR": lat}
    b = 0.5 - a_frac
    sched = [("shift", a_frac, y0 - sway), ("swing", "LR"), ("shift", b, y0 - sway), ("swing", "LF"),
             ("shift", a_frac, y0 + sway), ("swing", "RR"), ("shift", b, y0 + sway), ("swing", "RF")]
    return Gait(name, ("LF", "LR", "RF", "RR"), stroke, th0, "crawl", 0.75, schedule=sched)


# ----------------------------------------------------------------- main


T_SWING = 0.30     # s per leg swing (MG90S 0.08 s/60 deg at 6 V, x2.5 for accel/settling)
T_SHIFT = 0.40     # s per body shift of the crawl


def cycle_time(g):
    if g.kind == "wave":
        return T_SWING / (1 - g.beta)
    n_sw = sum(1 for it in g.schedule if it[0] == "swing")
    n_sh = sum(1 for it in g.schedule if it[0] == "shift" and it[1] > 0)
    return n_sw * T_SWING + n_sh * T_SHIFT


def pick(cands, m_req):
    """Feasible (joint limits, slip < 0.5 mm, static torque <= 40 % and torque incl.
    allowance < 70 % stall, landing error < 6 mm, periodic: body state repeats
    within 0.5 mm / 0.5 deg) and margin >= m_req -> fastest; else best margin."""
    def feas(c):
        sm = c[2]
        return (sm["limits_ok"] and sm["max_slip"] < 0.5 and sm["max_tau"] <= 0.4 * STALL_6V
                and sm["max_tau_dyn"] < 0.7 * STALL_6V and sm["td_err"] < 6.0 and sm["per_err"] < 0.5)
    ok = [c for c in cands if feas(c)]
    good = [c for c in ok if c[2]["min_margin"] >= m_req]
    if good:
        return max(good, key=lambda c: (round(c[2]["speed"], 1), c[2]["min_margin"])), True
    if ok:
        return max(ok, key=lambda c: c[2]["min_margin"]), False
    return min(cands, key=lambda c: c[2]["violation"]), False


def evaluate(R, g, n=96):
    smp = simulate(R, g, n)
    sm = summarise(g, smp, R)
    sm["cycle_s"] = cycle_time(g)
    sm["speed"] = sm["travel_per_cycle"] / sm["cycle_s"]
    return (g, smp, sm)


def cross_check(R2, g, sm):
    """Re-run the chosen gait with the other COM variant (leg removed vs parked)."""
    smp2 = simulate(R2, g, 96)
    sm2 = summarise(g, smp2, R2)
    sm["min_margin_alt"] = sm2["min_margin"]
    sm["max_tau_alt"] = sm2["max_tau"]
    sm["max_slip_alt"] = sm2["max_slip"]
    sm["per_err_alt"] = sm2["per_err"]
    sm["td_err_alt"] = sm2["td_err"]


def _job(args):
    R, g = args
    g_, _, sm = evaluate(R, g)
    return (g_, None, sm)             # summaries only; the chosen gaits are re-simulated with samples


def eval_many(jobs):
    """Evaluate (robot, gait) jobs on all but two CPU cores, at low priority
    (workers raise their niceness by 10 so the desktop stays responsive)."""
    import multiprocessing as mp
    n = max(1, min(len(jobs), (os.cpu_count() or 2) - 2))
    with mp.get_context("fork").Pool(n, initializer=os.nice, initargs=(10,)) as pool:
        return pool.map(_job, jobs, chunksize=1)


def with_samples(R, choice):
    (g, _, _), ok = choice
    return evaluate(R, g), ok


# five-leg search grid (a coarser pre-search showed: lateral corner yaw never helps, sway > 16 mm and
# rear_bias 0.5 break the joint/torque limits, a forward offset of ~10 mm helps corner-leg loss)
FIVE_GRID = dict(stroke=(20.0, 30.0), comp=(15.0, 30.0, 45.0), lat=(0.0,), sway=(8.0, 12.0, 16.0),
                 y_off=(0.0, 10.0), rear_bias=(0.0, 0.25), fwd=(0.0, 7.0, 14.0))
FIVE_GRID_MIDDLE = dict(FIVE_GRID, y_off=(0.0, 8.0, 16.0), fwd=(0.0,))


def run(P, com_by_config, mass_by_config, log=print):
    """Grid search per configuration.  Five- and four-leg gaits are searched
    with the 'disabled + parked' COM (leg still attached, folded up: the
    less favourable case) and cross-checked with the 'removed' COM."""
    import itertools
    rob = lambda key: Robot(P, com_by_config[key], mass_by_config[key])
    best, allc = {}, {}
    R6 = rob("6")
    six = [(tripod, "6 legs - tripod"), (tetrapod6, "6 legs - tetrapod"), (wave6, "6 legs - wave (5 in stance)")]
    for mk, name in six:
        cs = eval_many([(R6, mk(st, sp)) for st in (30, 40, 50) for sp in (0.0, -15.0, -30.0)])
        best[name] = with_samples(R6, pick(cs, 25.0))
        allc[name] = cs
        log(name, "done")
    for miss in SEQ:
        Rp, Rr = rob(f"5p-{miss}"), rob(f"5-{miss}")
        grid = FIVE_GRID_MIDDLE if miss[1] == "M" else FIVE_GRID
        jobs = [(Rp, five_crawl(miss, st, comp, sw, yo, lat, rb, fw)) for st, comp, lat, sw, yo, rb, fw in
                itertools.product(*grid.values())]
        if miss[1] == "M":
            # fallback: park the partner middle leg -> corner-leg crawl, body recentred over the COM
            partner = ("R" if miss[0] == "L" else "L") + "M"
            Rf = rob(f"fb-{miss}")
            yc = -float(com_by_config[f"fb-{miss}"][1])
            jobs += [(Rf, four_leg(st, lat, 0.25, sw, y0, f"5 legs - {miss} lost ({partner} parked, 4-leg crawl)"))
                     for st in (30.0, 40.0) for lat in (15.0, 30.0) for sw in (15.0, 20.0, 25.0) for y0 in (0.0, yc)]
        cs = eval_many(jobs)
        name = f"5 legs - {miss} lost"
        ch = pick(cs, 15.0)
        is4 = len(ch[0][0].legs) == 4
        best[name] = with_samples(Rf if is4 else Rp, ch)
        # other COM variant: leg removed (vs parked); for the fallback: both middle legs parked
        cross_check(rob("4p") if is4 else Rr, best[name][0][0], best[name][0][2])
        allc[name] = cs
        log(miss, "done")
    R4 = rob("4p")
    cs = eval_many([(R4, four_leg(st, lat, a, sw)) for st in (20.0, 30.0, 40.0) for lat in (0.0, 15.0, 30.0)
                    for a in (0.25, 0.5) for sw in (10.0, 15.0, 20.0, 25.0)])
    name = "4 legs - crawl (middle pair lost)"
    best[name] = with_samples(R4, pick(cs, 12.0))
    cross_check(rob("4"), best[name][0][0], best[name][0][2])
    allc[name] = cs
    return best, allc


SUMMARY_COLS = ["name", "legs", "kind", "stroke", "x_bias", "travel_per_cycle", "cycle_s", "speed", "th0", "min_margin",
                "min_margin_alt", "mean_margin", "max_slip", "td_err", "jump", "per_err", "max_tau", "max_tau_dyn",
                "yaw_range", "lift_range", "dz_range", "roll", "pitch", "yaw_body", "y_range", "limits_ok",
                "violation"]


def write_tables(best, out_dir):
    with open(os.path.join(out_dir, "gait_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(SUMMARY_COLS + ["meets_target"])
        for name, ((g, smp, sm), ok) in best.items():
            w.writerow([fmt(sm.get(c, "")) for c in SUMMARY_COLS] + [ok])


def fmt(v):
    if isinstance(v, tuple):
        return f"{v[0]:.1f}..{v[1]:.1f}"
    if isinstance(v, float):
        return f"{v:.2f}"
    return v
