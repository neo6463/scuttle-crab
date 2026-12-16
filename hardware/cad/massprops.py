"""Mass budget and centre of mass from the assembly.

Printed parts: mass = density * (shell + infill * core), shell = surface
area x mean skin thickness (3 perimeters x 0.42 mm walls, 0.8 mm top/bottom
-> ~1.1 mm on average).  Validated against the slicer estimate in
docs/engineering_report.md.  Purchased parts: datasheet / vendor masses
(params.py, components.MASS).
"""
from __future__ import annotations

import numpy as np

import components as C

HARNESS = (55.0, np.array([-10.0, 0.0, 72.0]))   # g, wiring/XT30/fuse/FFC/velcro, lumped


def purchased_mass(P, key):
    table = {
        "MG90S": P.servo.mass, "horn": C.MASS["horn"], "623ZZ": P.bearing.mass,
        "pi5": P.pi.mass + P.pi.cooler_mass, "pca9685": P.pca.mass, "battery": P.batt.mass,
        "ubec": P.ubec.mass, "pi_buck": P.buck.mass, "switch": C.MASS["toggle_switch"], "oled": P.oled.mass,
        "tof": P.tof.mass, "cam": P.cam.mass,
    }
    if key in table:
        return table[key]
    return C.MASS[key]


def printed_mass(P, mesh, tpu=False):
    rho = (P.mat.tpu_density if tpu else P.mat.density) / 1000.0   # g/mm3
    infill = 1.0 if tpu else P.mat.infill    # TPU caps: thin walls, effectively solid
    V, A = mesh.volume, mesh.area
    shell = min(V, A * 1.1)
    return rho * (shell + infill * (V - shell))


class MassModel:
    def __init__(self, P, MC):
        self.P, self.MC = P, MC
        self._m, self._c = {}, {}

    def part(self, key, cat):
        if key not in self._m:
            mesh = self.MC.mesh(key)
            if cat in ("printed", "tpu"):
                self._m[key] = printed_mass(self.P, mesh, cat == "tpu")
            else:
                self._m[key] = purchased_mass(self.P, key)
            self._c[key] = np.asarray(mesh.center_mass if mesh.is_watertight else mesh.centroid)
        return self._m[key], self._c[key]

    def totals(self, insts, harness=True):
        m_tot, mc = 0.0, np.zeros(3)
        rows = []
        for it in insts:
            m, c = self.part(it.key, it.cat)
            cB = it.M[:3, :3] @ c + it.M[:3, 3]
            m_tot += m
            mc += m * cB
            rows.append((it.name, it.key, it.cat, m, cB))
        if harness:
            m_tot += HARNESS[0]
            mc += HARNESS[0] * HARNESS[1]
            rows.append(("body/harness", "harness", "purchased", HARNESS[0], HARNESS[1]))
        return m_tot, mc / m_tot, rows
