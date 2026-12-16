"""Small, robust B-rep helpers on top of CadQuery/OCP.

Plate-like parts are drawn as 2-D shapely outlines and extruded; holes are
exact cylinders.  This keeps OpenCascade booleans simple and reliable.
"""
from __future__ import annotations

import math

import cadquery as cq
import numpy as np
import shapely.geometry as sg
import shapely.ops as so
from cadquery import Vector as V
from OCP.gp import gp_Trsf

RES = 24  # shapely buffer resolution (segments per quarter circle)

# ----------------------------------------------------------------- 2-D


def circle2(c, r):
    return sg.Point(c).buffer(r, resolution=RES)


def rect2(x0, x1, y0, y1):
    return sg.box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def hull2(*geoms):
    return so.unary_union(geoms).convex_hull


def union2(*geoms):
    return so.unary_union(geoms)


def slot2(c, r, half_len, ang_deg=0.0):
    a = math.radians(ang_deg)
    d = np.array([math.cos(a), math.sin(a)]) * half_len
    c = np.asarray(c, float)
    return hull2(circle2(c - d, r), circle2(c + d, r))


def teardrop2(c, r, up=(0.0, 1.0)):
    """Circle + 45 deg roof pointing along `up` (self-supporting hole)."""
    up = np.asarray(up, float)
    up /= np.linalg.norm(up)
    tip = np.asarray(c, float) + up * r * math.sqrt(2)
    return hull2(circle2(c, r), sg.Point(tip))


# ----------------------------------------------------------------- 3-D


def _wire(pts3):
    return cq.Wire.makePolygon([V(*p) for p in pts3], close=True)


def _lift(plane, a):
    if plane == "xy":
        return lambda u, v: (u, v, a)
    if plane == "xz":
        return lambda u, v: (u, a, v)
    if plane == "yz":
        return lambda u, v: (a, u, v)
    raise ValueError(plane)


_N = {"xy": (0, 0, 1), "xz": (0, 1, 0), "yz": (1, 0, 0)}


def extrude(poly, plane: str, a0: float, a1: float):
    """Extrude a shapely (Multi)Polygon drawn in `plane` from a0 to a1 along
    the plane normal (xy->z, xz->y, yz->x).  Holes of the polygon are kept."""
    if a1 < a0:
        a0, a1 = a1, a0
    polys = [poly] if poly.geom_type == "Polygon" else list(poly.geoms)
    out = None
    for pg in polys:
        pg = sg.polygon.orient(pg.simplify(0.002), 1.0)
        f = _lift(plane, a0)
        outer = _wire([f(*p) for p in list(pg.exterior.coords)[:-1]])
        inners = [_wire([f(*p) for p in list(r.coords)[:-1]]) for r in pg.interiors]
        face = cq.Face.makeFromWires(outer, inners)
        s = cq.Solid.extrudeLinear(face, V(*_N[plane]) * (a1 - a0))
        out = s if out is None else out.fuse(s)
    return out


def box(x0, x1, y0, y1, z0, z1):
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    z0, z1 = sorted((z0, z1))
    return cq.Solid.makeBox(x1 - x0, y1 - y0, z1 - z0, V(x0, y0, z0))


def cyl(r, p0, p1):
    """Cylinder of radius r from point p0 to point p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    h = float(np.linalg.norm(d))
    return cq.Solid.makeCylinder(r, h, V(*p0), V(*(d / h)))


def cone(r0, r1, p0, p1):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    h = float(np.linalg.norm(d))
    return cq.Solid.makeCone(r0, r1, h, V(*p0), V(*(d / h)))


def hexprism(af, p0, p1, rot=0.0):
    """Hexagonal prism (nut pocket), across-flats `af`, axis p0->p1."""
    r = af / math.sqrt(3)
    pts = [(r * math.cos(math.radians(rot + 60 * k)), r * math.sin(math.radians(rot + 60 * k))) for k in range(6)]
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    h = float(np.linalg.norm(p1 - p0))
    s = extrude(sg.Polygon(pts), "xy", 0, h)
    return place(s, frame_z_to(p0, p1 - p0))


def fuse(*shapes):
    shapes = [s for s in shapes if s is not None]
    out = shapes[0]
    if len(shapes) > 1:
        out = out.fuse(*shapes[1:])
    return out.clean()


def cut(a, *tools):
    tools = [t for t in tools if t is not None]
    if not tools:
        return a
    return a.cut(*tools).clean()


def try_fillet(shape, r, edge_filter):
    try:
        edges = [e for e in shape.Edges() if edge_filter(e)]
        if edges:
            return shape.fillet(r, edges)
    except Exception:
        pass
    return shape


# ----------------------------------------------------------- transforms


def T(x=0.0, y=0.0, z=0.0):
    M = np.eye(4)
    M[:3, 3] = (x, y, z)
    return M


def Rx(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4)
    M[1:3, 1:3] = [[c, -s], [s, c]]
    return M


def Ry(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4)
    M[0, 0], M[0, 2], M[2, 0], M[2, 2] = c, s, -s, c
    return M


def Rz(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4)
    M[:2, :2] = [[c, -s], [s, c]]
    return M


def rot_about(axis_p, axis_d, deg):
    """Rotation by `deg` about the line through axis_p with direction axis_d."""
    d = np.asarray(axis_d, float)
    d /= np.linalg.norm(d)
    a = math.radians(deg)
    K = np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]])
    R = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
    M = np.eye(4)
    M[:3, :3] = R
    p = np.asarray(axis_p, float)
    M[:3, 3] = p - R @ p
    return M


def frame_z_to(p0, zdir):
    """Rigid transform mapping local +Z to `zdir` and origin to p0."""
    z = np.asarray(zdir, float)
    z /= np.linalg.norm(z)
    ref = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = ref - z * (ref @ z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2] = x, y, z
    M[:3, 3] = p0
    return M


def loc(M):
    t = gp_Trsf()
    t.SetValues(*[float(v) for v in M[0, :4]], *[float(v) for v in M[1, :4]], *[float(v) for v in M[2, :4]])
    return cq.Location(t)


def place(shape, M):
    return shape.moved(loc(M))


def apply(M, pts):
    pts = np.atleast_2d(np.asarray(pts, float))
    return (M[:3, :3] @ pts.T).T + M[:3, 3]


# --------------------------------------------------------------- meshing


def to_mesh(shape, tol=0.05, ang=0.2, absolute=False):
    """Tessellate a CadQuery shape -> (vertices Nx3, faces Mx3).
    When absolute=True, clears any prior triangulation and meshes with absolute
    linear deflection (mm) rather than CadQuery's default relative deflection."""
    if not absolute:
        vs, fs = shape.tessellate(tol, ang)
        v = np.array([(p.x, p.y, p.z) for p in vs], dtype=float)
        f = np.array(fs, dtype=np.int64).reshape(-1, 3)
        return v, f
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_Orientation
    from OCP.TopLoc import TopLoc_Location
    BRepTools.Clean_s(shape.wrapped)
    BRepMesh_IncrementalMesh(shape.wrapped, tol, False, ang, True)
    verts, tris = [], []
    offset = 0
    for face in shape.Faces():
        loc = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(face.wrapped, loc)
        if poly is None:
            continue
        trsf = loc.Transformation()
        rev = face.wrapped.Orientation() == TopAbs_Orientation.TopAbs_REVERSED
        for i in range(1, poly.NbNodes() + 1):
            p = poly.Node(i).Transformed(trsf)
            verts.append((p.X(), p.Y(), p.Z()))
        for t in poly.Triangles():
            a, b, c = t.Value(1) + offset - 1, t.Value(2) + offset - 1, t.Value(3) + offset - 1
            tris.append((a, c, b) if rev else (a, b, c))
        offset += poly.NbNodes()
    return np.array(verts, dtype=float), np.array(tris, dtype=np.int64).reshape(-1, 3)
