"""Rebuild every SCUTTLE deliverable from the parametric source.

    ~/venvs/scuttle-cad/bin/python build_all.py            # everything (~35-45 min, renders ~15 min)
    ~/venvs/scuttle-cad/bin/python build_all.py --fast     # CAD exports + BOM only (~1 min)
    options: --no-analysis --no-checks --no-render

Parameters: edit params.py or put overrides in params_overrides.yaml
({section: {name: value}}), then rebuild.  Order matters: the analysis
writes analysis/gait_results.json + .gait_cache.pkl, which the checks
(gait clearance), the ToF layout comparison and the renders (walking /
4-leg poses) read. The engineering report is regenerated last.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def step(name, args):
    t = time.time()
    print(f"==> {name}", flush=True)
    r = subprocess.run([PY, os.path.join(HERE, args[0])] + args[1:], cwd=HERE)
    if r.returncode:
        sys.exit(f"{name} failed (exit {r.returncode})")
    print(f"    {name}: {time.time() - t:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--no-analysis", action="store_true")
    ap.add_argument("--no-checks", action="store_true")
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()
    step("CAD exports (STEP, STL, 3MF)", ["export_all.py", "step", "stl", "3mf"])
    step("BOM + mass breakdown", ["bom.py"])
    if a.fast:
        return
    if not a.no_analysis:
        step("mass properties + gait / stability analysis", ["run_analysis.py"])
    if not a.no_checks:
        step("interference, sweep, clearance, printability checks", ["checks.py"])
    if os.path.exists(os.path.join(HERE, "..", "analysis", ".gait_cache.pkl")):
        step("ToF sensor layout comparison", ["tof_layouts.py"])
    if not a.no_render:
        step("Cycles renders", ["render_all.py"])
    step("engineering report", ["make_report.py"])


if __name__ == "__main__":
    main()
