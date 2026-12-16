"""SCUTTLE v3 (compact beetle body + 6-leg agile spider legs) build driver.

    ~/venvs/scuttle-cad/bin/python build_v3.py parts            # validate all v3 parts
    ~/venvs/scuttle-cad/bin/python build_v3.py render [view..]  # renders_v3/*.png (Blender Cycles)
    ~/venvs/scuttle-cad/bin/python build_v3.py export           # stl_v3/, 3mf_v3/, step_v3/
    ~/venvs/scuttle-cad/bin/python build_v3.py step             # step_v3/ only
    ~/venvs/scuttle-cad/bin/python build_v3.py check            # static, sweeps, yaw, adjacent, stair, mass, print
    ~/venvs/scuttle-cad/bin/python build_v3.py gait             # 10-config gait search
    ~/venvs/scuttle-cad/bin/python build_v3.py showcase         # renders_v3/showcase_v3.png

v1 and v2 outputs are left completely untouched.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import assembly as A  # noqa: E402
import assembly_v2 as AV2  # noqa: E402
import assembly_v3 as AV3  # noqa: E402
import body_v2 as B  # noqa: E402
import build_v2 as BV2  # noqa: E402
import parts_spider as PS  # noqa: E402
from geom import Rx, Rz, T  # noqa: E402

BLENDER = os.environ.get("BLENDER", shutil.which("blender") or "blender")
OUT_R = os.path.join(ROOT, "renders_v3")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


_MODEL = {}


def model():
    if not _MODEL:
        P = PS.load()
        t = time.time()
        m = AV3.ModelV3(P)
        log(f"model v3 built in {time.time() - t:.0f} s")
        _MODEL["m"] = m
        _MODEL["MC"] = AV3.MeshCacheV3(m.S, P)
    return _MODEL["m"], _MODEL["MC"]


# ------------------------------------------------------------------ parts report


def parts():
    m, MC = model()
    rows = []
    check_names = list(m.body_parts) + list(m.pod_parts)
    for n in check_names:
        t = time.time()
        s = m.S[n]
        mesh = MC.mesh(n)
        bodies = len(mesh.split(only_watertight=False))
        if s is None:
            rows.append((n, "mesh", bodies, mesh.is_watertight, mesh.volume, mesh.bounds, time.time() - t))
        else:
            rows.append((n, s.isValid(), len(s.Solids()), mesh.is_watertight, s.Volume(), mesh.bounds, time.time() - t))
        r = rows[-1]
        log(f"{n:14s} valid={r[1]} solids={r[2]} watertight={r[3]} vol={r[4]:8.0f} mm3  "
            f"bb={np.round(r[5][0], 1).tolist()}..{np.round(r[5][1], 1).tolist()}  ({r[6]:.0f} s)")
    return rows


# ------------------------------------------------------------------ renders


def _step_prop(P):
    """50 mm tall stair step block in front of the robot for the climbing render."""
    import trimesh
    b = trimesh.creation.box((140.0, 260.0, 50.0))
    b.apply_translation((155.0, 0.0, 25.0))
    return [("stair_step", b, "v2_grey")]


def scenes(m, P):
    face = AV2.face_overlay(P) + AV2.lens_overlays(P)
    S = {}
    S["stand"] = (m.instances(AV3.stand_pose(P), fasteners=False), face)
    S["walk"] = (m.instances(AV3.walk_pose(P), fasteners=False), face)
    S["climb"] = (m.instances(AV3.climb_pose(P), fasteners=False), face + _step_prop(P))
    e = 30.0
    S["exploded"] = (
        m.instances(AV3.stand_pose(P), explode=e, fasteners=False),
        AV2.face_overlay(P, 1.3 * e) + AV2.lens_overlays(P, 0.9 * e),
    )
    # Single spider leg detail (RF leg with fasteners + servos) in Pod frame P
    leg_insts = [
        A.Inst(it.name.split("/", 1)[1], it.key, np.linalg.inv(B.pod_M(P, "RF")) @ it.M,
               it.colour, it.cat, "RF")
        for it in m.instances(AV3.stand_pose(P), fasteners=True, purchased=True)
        if it.group == "RF"
    ]
    S["leg_detail"] = (leg_insts, [])
    # Underside / hip-connection view: tray + hip_mounts + coxa_caps + yaw_servos (no legs hiding it)
    under = [
        it for it in m.instances(AV3.stand_pose(P), fasteners=True, purchased=True)
        if it.group == "body" or any(k in it.name for k in ("hip_mount", "coxa_cap", "coxa", "yaw_servo", "lift_servo"))
    ]
    S["underside"] = (under, face)
    return S


VIEWS = {
    "hero": ("stand", 35, 20, False, 1.15),
    "front": ("stand", 0, 7, False, 1.22),
    "side": ("stand", 90, 3, True, 1.12),
    "top": ("stand", 0, 90, True, 1.05),
    "rear": ("stand", 215, 22, False, 1.15),
    "walking": ("walk", 125, 18, False, 1.15),
    "climbing": ("climb", 55, 16, False, 1.08),
    "exploded": ("exploded", 145, 26, False, 0.95),
    "leg_detail": ("leg_detail", 130, 22, False, 1.05),
    "underside": ("underside", 140, -24, False, 1.12),
}


def render(which=None, res=(1600, 1100), samples=96):
    m, MC = model()
    P = m.P
    os.makedirs(OUT_R, exist_ok=True)
    S = scenes(m, P)
    which = which or list(VIEWS)
    by_scene = {}
    for v in which:
        by_scene.setdefault(VIEWS[v][0], []).append(v)
    tmp = tempfile.mkdtemp(prefix="scuttle_v3_")
    try:
        for sc, views in by_scene.items():
            insts, extra = S[sc]
            glb = os.path.join(tmp, f"{sc}.glb")
            A.export_glb(MC, insts, glb, extra)
            job = {"glb": glb, "views": []}
            for v in views:
                _, az, el, ortho, zoom = VIEWS[v]
                job["views"].append(dict(
                    out=os.path.join(OUT_R, f"{v}.png"), az=az, el=el, ortho=ortho, zoom=zoom,
                    engine="CYCLES", res=list(res), samples=samples, ground=(0 < el < 89 and sc != "underside"),
                ))
            jp = os.path.join(tmp, f"{sc}.json")
            json.dump(job, open(jp, "w"))
            t = time.time()
            r = subprocess.run(
                ["nice", "-n", "14", BLENDER, "-b", "--factory-startup", "-P",
                 os.path.join(HERE, "render_blender_v2.py"), "--", jp],
                capture_output=True, text=True,
            )
            ok = [ln for ln in r.stdout.splitlines() if ln.startswith("WROTE")]
            log(sc, "->", len(ok), "images", f"{time.time() - t:.0f} s",
                "" if ok else r.stdout[-1500:] + r.stderr[-1500:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def showcase():
    """Compose renders_v3/showcase_v3.png from hero, side, climbing, and leg_detail."""
    from PIL import Image, ImageDraw
    W, H = 2400, 1500
    bg = tuple(int(c) for c in np.median(
        np.asarray(Image.open(os.path.join(OUT_R, "hero.png")).convert("RGB"))[:12].reshape(-1, 3), axis=0
    ))
    sheet = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(sheet)

    def _font(sz, w="Regular"):
        from PIL import ImageFont
        try:
            return ImageFont.truetype(f"/usr/share/fonts/noto/NotoSans-{w}.ttf", sz)
        except OSError:
            return ImageFont.load_default(sz)

    d.text((70, 40), "Scuttle v3 — Spider", font=_font(88, "Bold"), fill=(28, 28, 32))
    d.text((74, 152), "Compact Beetle Body  \u2022  6 Agile 2-DOF Spider Legs  \u2022  12 \u00d7 TowerPro MG90S",
           font=_font(34), fill=(68, 70, 78))
    d.rectangle((74, 210, 210, 216), fill=(206, 32, 40))

    def paste_crop(name, box):
        img = Image.open(os.path.join(OUT_R, f"{name}.png")).convert("RGB")
        a = np.asarray(img).astype(int)
        bg_i = np.median(a[:10].reshape(-1, 3), axis=0)
        ys, xs = np.where(np.abs(a - bg_i).sum(axis=2) > 20)
        pad = 50
        crop = img.crop((max(0, xs.min() - pad), max(0, ys.min() - pad),
                         min(a.shape[1], xs.max() + pad), min(a.shape[0], ys.max() + pad)))
        bx, by, bw, bh = box
        s = min(bw / crop.width, bh / crop.height)
        im = crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s))), Image.LANCZOS)
        ox, oy = bx + (bw - im.width) // 2, by + (bh - im.height) // 2
        f = 45
        rx = np.clip(np.minimum(np.arange(im.width), np.arange(im.width)[::-1]) / f, 0, 1)
        ry = np.clip(np.minimum(np.arange(im.height), np.arange(im.height)[::-1]) / f, 0, 1)
        mask = Image.fromarray((255 * np.outer(ry, rx) ** 1.4).astype(np.uint8))
        sheet.paste(im, (ox, oy), mask)

    paste_crop("hero", (50, 240, 1280, 760))
    paste_crop("climbing", (1340, 200, 1000, 620))
    paste_crop("side", (60, 1020, 730, 430))
    paste_crop("walking", (830, 1020, 740, 430))
    paste_crop("leg_detail", (1600, 860, 740, 580))

    fc = _font(28, "Medium")
    for cap, pos in (("side profile", (90, 990)), ("tripod stride", (860, 990)),
                     ("50 mm step climb", (1370, 180)), ("spider leg assembly (MG90S + 623ZZ)", (1620, 840))):
        d.text(pos, cap, font=fc, fill=(105, 106, 112))

    out = os.path.join(OUT_R, "showcase_v3.png")
    sheet.save(out)
    log("wrote", out)
    return out


# ------------------------------------------------------------------ printing & exports


def print_table():
    tbl = BV2.print_table()
    tbl.pop("hanger")
    tbl.update({
        "hip_mount": dict(qty=6, mat="PETG dark grey", rot=BV2.rot_to_z((0, 1, 0)),
                          why="on its -Y side (arms & teardrop holes grow cleanly in layer plane, zero supports)"),
        "coxa": dict(qty=6, mat="PETG dark grey", rot=np.eye(4),
                     why="upright on lower bearing arm, 45 deg back-wall chamfer, zero supports"),
        "coxa_cap": dict(qty=6, mat="PETG dark grey", rot=Rx(180),
                         why="upside-down flat on top face z=35.3 (horn pocket faces up, zero supports)"),
        "femur_horn": dict(qty=6, mat="PETG light grey", rot=BV2.rot_to_z((0, -1, 0)),
                           why="flat on outer face (bosses grow upward, zero supports)"),
        "femur_pivot": dict(qty=6, mat="PETG light grey", rot=BV2.rot_to_z((0, 1, 0)),
                            why="flat on outer face (bearing pocket & bosses grow upward, zero supports)"),
        "spider_tibia": dict(qty=6, mat="PETG dark grey", rot=BV2.rot_to_z((0, 1, 0)),
                             why="flat on side face (9 mm profile extrusion, zero supports)"),
        "knee_accent": dict(qty=12, mat="PETG red", rot=BV2.rot_to_z((0, 1, 0)),
                            why="flat chevron trim (1.1 mm thick, zero supports)"),
        "foot_cap": dict(qty=6, mat="TPU 95A black", rot=Rx(-113.6),  # stand upright on flat sole!
                         why="upright on sole, hollow socket upward, zero supports"),
    })
    return tbl


def _foot_cap_rot():
    P = PS.load()
    _, _, u, _, _ = PS._ankle_axis(P)
    # In foot_cap placed in L, sole outward normal is u (2D in XZ).
    # Rotate -u (3D) to +Z so sole sits flat on the build plate (z=0).
    return BV2.rot_to_z((-float(u[0]), 0.0, -float(u[1])))


def print_table_resolved():
    tbl = print_table()
    tbl["foot_cap"]["rot"] = _foot_cap_rot()
    return tbl


PLATES = {
    "E_shell_white": ["shell"],
    "F_tray_grey": ["tray"],
    "G_face_black": ["face", "tof_frame_B"],
    "I_accents_red": ["strip", "rear_bar", "vent_L", "vent_R", "rvent_L", "rvent_R",
                      "tof_frame_L", "tof_frame_R"] + ["knee_accent"] * 12,
    "J_spider_hips_dark": ["hip_mount"] * 6 + ["coxa"] * 6 + ["coxa_cap"] * 6,
    "K_spider_tibiae_dark": ["spider_tibia"] * 6,
    "L_spider_femurs_grey": ["femur_horn"] * 6 + ["femur_pivot"] * 6,
    "M_spider_feet_TPU": ["foot_cap"] * 6,
}
PLATE_MATERIAL = {
    "E_shell_white": "PETG white (unchanged from v2)",
    "F_tray_grey": "PETG light grey (v3 spider floor holes)",
    "G_face_black": "PETG black (unchanged from v2)",
    "I_accents_red": "PETG red (+ 12x spider knee_accent)",
    "J_spider_hips_dark": "PETG dark grey",
    "K_spider_tibiae_dark": "PETG dark grey",
    "L_spider_femurs_grey": "PETG light grey",
    "M_spider_feet_TPU": "TPU 95A black",
}


def print_meshes(m, MC):
    from geom import place
    from meshing import shape_to_trimesh
    out = {}
    for n, row in print_table_resolved().items():
        if m.S[n] is None:
            mesh = MC.mesh(n).copy()
            mesh.apply_transform(row["rot"])
        else:
            mesh = shape_to_trimesh(place(m.S[n], row["rot"]), 0.015, 0.08, absolute=True)
        mesh.apply_translation(-mesh.bounds[0])
        out[n] = BV2.clean_for_print(mesh, n)
    return out


def export():
    import export_all as EA
    m, MC = model()
    P = m.P
    d_stl, d_3mf, d_step = (os.path.join(ROOT, k) for k in ("stl_v3", "3mf_v3", "step_v3"))
    for d in (d_stl, d_3mf, d_step):
        os.makedirs(d, exist_ok=True)
    meshes = print_meshes(m, MC)
    tbl = print_table_resolved()
    for n, mesh in meshes.items():
        mesh.export(os.path.join(d_stl, f"{n}.stl"))
    log("stl_v3:", len(meshes), "files")

    W, H = P.printer.bed_x, P.printer.bed_y
    layout = {}
    for pid, names in PLATES.items():
        sizes = [tuple(meshes[n].bounds[1][:2] - meshes[n].bounds[0][:2]) for n in names]
        pos = EA.pack(sizes, W, H)
        objs, rows = [], []
        for k, (n, (x, y, rot), sz) in enumerate(zip(names, pos, sizes)):
            M = T(x + sz[1], y, 0) @ Rz(90) if rot else T(x, y, 0)
            objs.append((f"{n}_{k + 1}", meshes[n], M))
            ext = (sz[1], sz[0]) if rot else sz
            rows.append(dict(part=n, x=round(x, 1), y=round(y, 1), w=round(ext[0], 1), h=round(ext[1], 1),
                             rot90=rot, height=round(float(meshes[n].bounds[1][2]), 1)))
        fn = f"plate_{pid}.3mf"
        EA.write_3mf(os.path.join(d_3mf, fn), objs, f"SCUTTLE v3 plate {pid} ({PLATE_MATERIAL[pid]})")
        layout[pid] = dict(file=fn, material=PLATE_MATERIAL[pid], parts=rows,
                           max_height=max(r["height"] for r in rows))
        log("3mf_v3:", fn, len(rows), "parts")
    json.dump(dict(layout=layout, print={n: dict(qty=r["qty"], mat=r["mat"], why=r["why"]) for n, r in tbl.items()}),
              open(os.path.join(d_3mf, "plates_v3.json"), "w"), indent=1)

    flags = [a for a in sys.argv[2:] if a.startswith("--")]
    r = subprocess.run([sys.executable, "-X", "faulthandler", "-u", os.path.abspath(__file__), "step", *flags],
                       cwd=HERE)
    log(f"step_v3: subprocess exit {r.returncode}")
    return layout, meshes


def export_step():
    import cadquery as cq
    m, MC = model()
    P = m.P
    d_step = os.path.join(ROOT, "step_v3")
    os.makedirs(d_step, exist_ok=True)
    for n in list(m.body_parts) + list(m.pod_parts):
        if m.S[n] is not None:
            m.S[n] = BV2.step_safe(m.S[n])
            cq.exporters.export(m.S[n], os.path.join(d_step, f"{n}.step"))

    # Single spider leg module in Pod frame P
    Mi = np.linalg.inv(B.pod_M(P, "RF"))
    leg_insts = [
        A.Inst(it.name.split("/", 1)[1], it.key, Mi @ it.M, it.colour, it.cat, "RF")
        for it in m.instances(AV3.stand_pose(P), fasteners=True, purchased=True)
        if it.group == "RF" and m.S.get(it.key) is not None
    ]
    A.export_step(m, leg_insts, os.path.join(d_step, "spider_leg_module.step"))

    path = os.path.join(d_step, "scuttle_v3_assembly.step")
    insts = [it for it in m.instances(AV3.stand_pose(P), fasteners=False) if m.S.get(it.key) is not None]
    A.export_step(m, insts, path)
    log("step_v3: parts + spider_leg_module + assembly exported")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "parts"
    if cmd == "parts":
        parts()
    elif cmd == "render":
        render(sys.argv[2:] or None)
    elif cmd == "export":
        export()
    elif cmd == "step":
        export_step()
    elif cmd == "showcase":
        showcase()
    elif cmd == "check":
        import checks_v3
        checks_v3.main(model)
    elif cmd == "gait":
        import checks_v3
        checks_v3.gait(model)
    else:
        raise SystemExit(__doc__)
