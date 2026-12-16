"""Exports for SCUTTLE.

step/  scuttle_assembly.step        6-leg build, standing pose, every part + hardware
       scuttle_assembly_4leg.step   middle pods removed, socket covers fitted
       leg_module.step              one hot-swap pod (pod frame P)
       parts/<part>.step            each printed part, modelling frame (editable B-rep)
stl/   <part>_x<qty>.stl            print orientation, on the bed (z = 0)
3mf/   plate_<id>.3mf               parts arranged on the 270 x 270 mm U1 bed
       plates.json                  layout + part list per plate
"""
from __future__ import annotations

import json
import os
import sys
import zipfile
from xml.sax.saxutils import escape

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import assembly as A
import params
import parts_body as PB
from geom import T, Rz, loc, place
from meshing import shape_to_trimesh
from printing import PLATES, PLATE_MATERIAL, PRINT, print_shape

ROOT = os.path.dirname(HERE)
STL_TOL, STL_ANG = 0.01, 0.08     # chord tolerance (mm) / angular (rad) for print meshes
GAP = 6.0                          # mm between parts on a plate
MARGIN = 5.0                       # mm from the bed edge


# ----------------------------------------------------------------- STEP


def export_steps(model, log=print):
    P = model.P
    d = os.path.join(ROOT, "step")
    os.makedirs(os.path.join(d, "parts"), exist_ok=True)
    insts = model.instances(A.stand_pose(P))
    A.export_step(model, insts, os.path.join(d, "scuttle_assembly.step"))
    log("step: assembly", len(insts), "instances")
    insts4 = model.instances(A.four_leg_pose(P), removed=("LM", "RM"))
    A.export_step(model, insts4, os.path.join(d, "scuttle_assembly_4leg.step"))
    # leg module in the pod frame: same instances, filtered to one leg, moved back to P
    Mi = np.linalg.inv(PB.pod_M(P, "LM"))
    pod = [A.Inst(it.name.split("/", 1)[1], it.key, Mi @ it.M, it.colour, it.cat) for it in insts if it.group == "LM"]
    pod.append(A.Inst("body_side_connector", "dupont_2x3_female",
                      Mi @ model.body_comps["conn_LM"][1], "pcb_black", "purchased"))
    A.export_step(model, pod, os.path.join(d, "leg_module.step"))
    import cadquery as cq
    for n in PRINT:
        shape = model.S[n] if n != "foot_cap" else print_shape(model, n)
        cq.exporters.export(cq.Workplane().add(shape), os.path.join(d, "parts", f"{n}.step"))
    log("step: parts", len(PRINT))


# ------------------------------------------------------------------ STL


def print_meshes(model):
    out = {}
    for n in PRINT:
        m = shape_to_trimesh(print_shape(model, n), STL_TOL, STL_ANG)
        m.apply_translation(-m.bounds[0])
        out[n] = m
    return out


def export_stls(meshes, log=print):
    d = os.path.join(ROOT, "stl")
    os.makedirs(d, exist_ok=True)
    rows = []
    for n, m in meshes.items():
        q = PRINT[n]["qty"]
        fn = f"{n}_x{q}.stl"
        m.export(os.path.join(d, fn))
        ext = m.bounds[1] - m.bounds[0]
        rows.append(dict(file=fn, part=n, qty=q, material=PRINT[n]["mat"], watertight=bool(m.is_watertight),
                         triangles=len(m.faces), bbox_mm=[round(float(e), 1) for e in ext],
                         volume_cm3=round(float(m.volume) / 1000, 2), orientation=PRINT[n]["why"]))
    with open(os.path.join(d, "stl_index.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    log("stl:", len(rows), "files, all watertight:", all(r["watertight"] for r in rows))
    return rows


# ------------------------------------------------------------- packing


def pack(sizes, W, H, gap=GAP, margin=MARGIN):
    """Bottom-left rectangle packing with 0/90 deg rotation.
    sizes: list of (w, h). Returns list of (x, y, rotated) or raises."""
    placed = []   # (x0, y0, x1, y1)
    out = [None] * len(sizes)
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i][0] * sizes[i][1])
    for i in order:
        w0, h0 = sizes[i]
        best = None
        for rot in (False, True):
            w, h = (h0, w0) if rot else (w0, h0)
            cands = [(margin, margin)]
            for (a0, b0, a1, b1) in placed:
                cands += [(a1 + gap, b0), (a0, b1 + gap), (a1 + gap, margin), (margin, b1 + gap)]
            for (x, y) in cands:
                if x + w > W - margin + 1e-6 or y + h > H - margin + 1e-6:
                    continue
                if any(not (x + w + gap <= a0 + 1e-6 or a1 + gap <= x + 1e-6 or y + h + gap <= b0 + 1e-6 or
                            b1 + gap <= y + 1e-6) for (a0, b0, a1, b1) in placed):
                    continue
                key = (y + h, x + w)    # keep the layout compact
                if best is None or key < best[0]:
                    best = (key, x, y, w, h, rot)
        if best is None:
            raise RuntimeError(f"part {i} ({w0:.0f} x {h0:.0f}) does not fit")
        _, x, y, w, h, rot = best
        placed.append((x, y, x + w, y + h))
        out[i] = (x, y, rot)
    return out


def write_3mf(path, objects, title):
    """objects: list of (name, trimesh, 4x4 transform). Core-spec 3MF."""
    res, build = [], []
    for k, (name, m, M) in enumerate(objects, start=1):
        v = "".join(f'<vertex x="{a:.4f}" y="{b:.4f}" z="{c:.4f}"/>' for a, b, c in m.vertices)
        t = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in m.faces)
        res.append(f'<object id="{k}" type="model" name="{escape(name)}"><mesh><vertices>{v}</vertices>'
                   f'<triangles>{t}</triangles></mesh></object>')
        tr = " ".join(f"{x:.4f}" for x in (M[0, 0], M[1, 0], M[2, 0], M[0, 1], M[1, 1], M[2, 1], M[0, 2], M[1, 2],
                                           M[2, 2], M[0, 3], M[1, 3], M[2, 3]))
        build.append(f'<item objectid="{k}" transform="{tr}"/>')
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n'
             '<model unit="millimeter" xml:lang="en-US" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             f'<metadata name="Title">{escape(title)}</metadata>'
             '<metadata name="Application">SCUTTLE export_all.py (CadQuery)</metadata>'
             f'<resources>{"".join(res)}</resources><build>{"".join(build)}</build></model>')
    ct = ('<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/'
          'content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
          'relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.'
          '3dmanufacturing-3dmodel+xml"/></Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/'
            '2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" '
            'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ct)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", model)


def export_plates(model, meshes, log=print):
    P = model.P
    d = os.path.join(ROOT, "3mf")
    os.makedirs(d, exist_ok=True)
    W, H = P.printer.bed_x, P.printer.bed_y
    layout = {}
    for pid, names in PLATES.items():
        sizes = [tuple(meshes[n].bounds[1][:2] - meshes[n].bounds[0][:2]) for n in names]
        pos = pack(sizes, W, H)
        objs, rows = [], []
        for k, (n, (x, y, rot), sz) in enumerate(zip(names, pos, sizes)):
            m = meshes[n]
            if rot:   # rotate 90 deg about z, keep min corner at the origin
                M = T(x + sz[1], y, 0) @ Rz(90)
            else:
                M = T(x, y, 0)
            objs.append((f"{n}_{k + 1}", m, M))
            ext = (sz[1], sz[0]) if rot else sz
            rows.append(dict(part=n, x=round(x, 1), y=round(y, 1), w=round(ext[0], 1), h=round(ext[1], 1),
                             rot90=rot, height=round(float(m.bounds[1][2]), 1)))
        fn = f"plate_{pid}.3mf"
        write_3mf(os.path.join(d, fn), objs, f"SCUTTLE plate {pid} ({PLATE_MATERIAL[pid]})")
        layout[pid] = dict(file=fn, material=PLATE_MATERIAL[pid], parts=rows,
                           used_xy=[round(max(r["x"] + r["w"] for r in rows), 1),
                                    round(max(r["y"] + r["h"] for r in rows), 1)],
                           max_height=max(r["height"] for r in rows))
        log("3mf:", fn, len(rows), "parts, extent", layout[pid]["used_xy"])
    with open(os.path.join(d, "plates.json"), "w") as fh:
        json.dump(layout, fh, indent=1)
    return layout


_FP = {}


def footprint(m):
    """XY footprint (shapely) of a mesh lying on the bed, in its own frame."""
    k = id(m)
    if k not in _FP:
        from trimesh.path.polygons import projected
        fp = projected(m, normal=[0, 0, 1], origin=[0, 0, 0], precise=True)
        _FP[k] = fp
    return _FP[k]


def plate_preview(layout, meshes, path):
    """Top-view preview of the plates (matplotlib, footprint outlines)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from shapely.geometry import MultiPolygon, Polygon
    from shapely.ops import unary_union
    fig, axs = plt.subplots(1, len(layout), figsize=(4.2 * len(layout), 4.6))
    for ax, (pid, L) in zip(axs, layout.items()):
        ax.add_patch(plt.Rectangle((0, 0), 270, 270, fc="#f4f4f4", ec="#9a9a9a", lw=1.0))
        for r in L["parts"]:
            m = meshes[r["part"]]
            fp = footprint(m)
            Mxy = np.array([[0, -1], [1, 0]]) if r["rot90"] else np.eye(2)
            off = np.array([r["x"] + (r["w"] if r["rot90"] else 0), r["y"]])
            geoms = fp.geoms if isinstance(fp, MultiPolygon) else [fp]
            for g in geoms:
                xy = (Mxy @ np.array(g.exterior.coords).T).T + off
                ax.fill(xy[:, 0], xy[:, 1], fc="#257de0" if L["material"] == "PETG" else "#00b894", alpha=0.55,
                        ec="#191919", lw=0.5)
            ax.text(r["x"] + r["w"] / 2, r["y"] + r["h"] / 2, r["part"].replace("_", "\n"), ha="center",
                    va="center", fontsize=6, color="#191919")
        ax.set_xlim(-5, 275)
        ax.set_ylim(-5, 275)
        ax.set_aspect("equal")
        ax.set_title(f"plate {pid} - {L['material']}\n{len(L['parts'])} parts, max. height {L['max_height']:.0f} mm",
                     loc="left", fontsize=9)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(what=("step", "stl", "3mf")):
    P = params.load()
    model = A.Model(P)
    if "step" in what:
        export_steps(model)
    if "stl" in what or "3mf" in what:
        meshes = print_meshes(model)
        if "stl" in what:
            export_stls(meshes)
        if "3mf" in what:
            layout = export_plates(model, meshes)
            plate_preview(layout, meshes, os.path.join(ROOT, "3mf", "plates_preview.png"))


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("step", "stl", "3mf"))
