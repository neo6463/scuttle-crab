"""Tessellation + exact mesh booleans (manifold3d) for fit checks."""
from __future__ import annotations

import numpy as np
import trimesh
import manifold3d as mf

from geom import to_mesh


def shape_to_trimesh(shape, tol=0.04, ang=0.15, absolute=False):
    v, f = to_mesh(shape, tol, ang, absolute=absolute)
    m = trimesh.Trimesh(v, f, process=True)
    m.merge_vertices(digits_vertex=5)
    trimesh.repair.fix_normals(m)
    return m


def to_manifold(m: trimesh.Trimesh):
    mesh = mf.Mesh(vert_properties=np.asarray(m.vertices, np.float32), tri_verts=np.asarray(m.faces, np.uint32))
    mesh.merge()
    man = mf.Manifold(mesh)
    if man.status() != mf.Error.NoError:
        raise ValueError(f"not manifold: {man.status()}")
    return man


def transform_trimesh(m, M):
    c = m.copy()
    c.apply_transform(M)
    return c


def interference(a: mf.Manifold, b: mf.Manifold) -> float:
    return (a ^ b).volume()


def min_gap(a: mf.Manifold, b: mf.Manifold, search=10.0) -> float:
    """Minimum distance between two solids (0 if touching/overlapping)."""
    return a.min_gap(b, search)


def bbox_overlap(b1, b2, pad=0.0):
    return np.all(b1[0] - pad <= b2[1]) and np.all(b2[0] - pad <= b1[1])
