"""Physics throughput on this workstation: C MuJoCo (CPU) vs MJX (JAX) vs MuJoCo Warp (GPU).

Same scene (`paving_mjx`, primitive colliders) and the same open-loop tripod gait for
every engine. Reported as env-steps/s (one env-step = one 2 ms physics step of one
robot). Compile/JIT time is excluded and reported separately.

* cpu_mj_step_loop     - raw `mujoco.mj_step` loop, precomputed controls, 1 thread
* cpu_env_step_python  - `ScuttleSimEnv.step` (Python env: clamps, drag, state readout)
* cpu_rollout_threads  - `mujoco.rollout` over B worlds with one MjData per thread
* mjx_<jax backend>    - `batched_gait_rollout` (jit+vmap); CPU-only on native Windows
* warp_cuda            - `batched_gait_rollout_warp` incl. gait/drag/metric kernels, CUDA graph

Workstation simulation benchmark only - not a Raspberry Pi 5 or hardware number.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time

import numpy as np

from scuttle.config import REPO_ROOT, SIM_SCENES_DIR
from scuttle.simulation.build_model import build_all_models
from scuttle.simulation.env import ScuttleSimEnv
from scuttle.simulation.gaits import GaitGenerator
from scuttle.simulation.scenes import build_all_scenes

OUT = REPO_ROOT / "experiments" / "results" / "throughput"


def gait_ctrl_sequence(n_steps: int, dt: float = 0.002) -> np.ndarray:
    g = GaitGenerator(initial_preset="tripod")
    return np.stack([g.targets_to_array(g.step(dt)) for _ in range(n_steps)])


def bench_cpu_raw(scene: str, n_steps: int) -> dict:
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(SIM_SCENES_DIR / f"{scene}.xml"))
    d = mujoco.MjData(m)
    ctrl = gait_ctrl_sequence(n_steps)
    t0 = time.perf_counter()
    for k in range(n_steps):
        d.ctrl[:] = ctrl[k]
        mujoco.mj_step(m, d)
    dt = time.perf_counter() - t0
    return {"engine": "cpu_mj_step_loop", "batch_size": 1, "threads": 1, "env_steps_per_s": round(n_steps / dt, 1)}


def bench_cpu_env(scene: str, n_steps: int) -> dict:
    env = ScuttleSimEnv(scene=scene)
    env.reset()
    ctrl = gait_ctrl_sequence(n_steps)
    t0 = time.perf_counter()
    for k in range(n_steps):
        env.step(ctrl[k])
    dt = time.perf_counter() - t0
    env.close()
    return {"engine": "cpu_env_step_python", "batch_size": 1, "threads": 1, "env_steps_per_s": round(n_steps / dt, 1)}


def bench_cpu_rollout(scene: str, batch: int, n_steps: int, threads: int) -> dict:
    import mujoco
    from mujoco import rollout

    m = mujoco.MjModel.from_xml_path(str(SIM_SCENES_DIR / f"{scene}.xml"))
    d = mujoco.MjData(m)
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    state0 = np.zeros(mujoco.mj_stateSize(m, spec))
    mujoco.mj_getState(m, d, state0, spec)
    init = np.tile(state0, (batch, 1))
    control = np.tile(gait_ctrl_sequence(n_steps)[None], (batch, 1, 1))
    datas = [mujoco.MjData(m) for _ in range(threads)]
    rollout.rollout(m, datas, init[:threads], control[:threads, :10])  # warm-up / pool start
    t0 = time.perf_counter()
    rollout.rollout(m, datas, init, control)
    dt = time.perf_counter() - t0
    return {"engine": "cpu_rollout_threads", "batch_size": batch, "threads": threads, "env_steps_per_s": round(batch * n_steps / dt, 1)}


def bench_mjx(scene: str, batch: int, n_steps: int) -> dict:
    from scuttle.simulation.mjx_rollout import batched_gait_rollout

    f = np.full(batch, 1.4, np.float32)
    _, info = batched_gait_rollout(SIM_SCENES_DIR / f"{scene}.xml", f, np.full(batch, 11.0), np.full(batch, 24.0),
                                   n_steps=n_steps, warmup_steps=min(100, n_steps // 4))
    return {"engine": f"mjx_{info['jax_backend']}", "batch_size": batch, "env_steps_per_s": float(info["env_steps_per_s"]),
            "compile_s": info["compile_s"], "devices": info["devices"]}


def bench_warp(scene: str, batch: int, n_steps: int) -> dict:
    from scuttle.simulation.warp_rollout import batched_gait_rollout_warp

    f = np.full(batch, 1.4, np.float32)
    _, info = batched_gait_rollout_warp(SIM_SCENES_DIR / f"{scene}.xml", f, np.full(batch, 11.0), np.full(batch, 24.0),
                                        n_steps=n_steps, warmup_steps=min(100, n_steps // 4))
    return {"engine": "warp_cuda", "batch_size": batch, "env_steps_per_s": info["env_steps_per_s"],
            "setup_compile_s": info["setup_compile_s"], "cuda_graph": info["cuda_graph"], "device_name": info["device_name"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="paving_mjx")
    ap.add_argument("--cpu-steps", type=int, default=4000)
    ap.add_argument("--rollout-batch", type=int, default=64)
    ap.add_argument("--mjx-batches", type=int, nargs="*", default=[1, 16, 64])
    ap.add_argument("--mjx-steps", type=int, default=200)
    ap.add_argument("--warp-batches", type=int, nargs="*", default=[1, 64, 256, 1024, 4096])
    ap.add_argument("--warp-steps", type=int, default=1000)
    ap.add_argument("--skip-mjx", action="store_true")
    ap.add_argument("--skip-warp", action="store_true")
    args = ap.parse_args()

    build_all_models()
    build_all_scenes()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [bench_cpu_raw(args.scene, args.cpu_steps), bench_cpu_env(args.scene, args.cpu_steps)]
    threads = os.cpu_count() or 1
    try:
        rows.append(bench_cpu_rollout(args.scene, args.rollout_batch, 1000, threads))
    except Exception as exc:
        rows.append({"engine": "cpu_rollout_threads", "error": f"{type(exc).__name__}: {exc}"})
    if not args.skip_mjx:
        for b in args.mjx_batches:
            try:
                rows.append(bench_mjx(args.scene, b, args.mjx_steps))
            except Exception as exc:
                rows.append({"engine": "mjx", "batch_size": b, "error": f"{type(exc).__name__}: {exc}"})
    if not args.skip_warp:
        for b in args.warp_batches:
            try:
                rows.append(bench_warp(args.scene, b, args.warp_steps))
            except Exception as exc:
                rows.append({"engine": "warp_cuda", "batch_size": b, "error": f"{type(exc).__name__}: {exc}"})
    for r in rows:
        print(r)

    gpu = None
    try:
        import torch

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    payload = {"benchmark": "SCUTTLE physics throughput - MuJoCo simulation on a GPU workstation (not hardware)",
               "scene": args.scene, "host": {"platform": platform.platform(), "cpu": platform.processor(), "logical_cpus": threads, "gpu": gpu},
               "results": rows}
    (OUT / "sim_throughput.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = [r for r in rows if "env_steps_per_s" in r]
    labels = [f"{r['engine']}\nB={r.get('batch_size', 1)}" for r in ok]
    vals = [r["env_steps_per_s"] for r in ok]
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(ok)), 4.2))
    colors = ["#4C72B0" if r["engine"].startswith("cpu") else "#55A868" if r["engine"].startswith("mjx") else "#C44E52" for r in ok]
    ax.bar(range(len(ok)), vals, color=colors)
    ax.set_yscale("log")
    ax.set_xticks(range(len(ok)), labels, fontsize=7)
    ax.set_ylabel("env-steps / s (log)")
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=7)
    ax.set_title(f"SCUTTLE physics throughput on {args.scene} (simulation, this workstation)")
    plt.tight_layout()
    fig.savefig(OUT / "sim_throughput.png", dpi=130)
    print("saved", OUT / "sim_throughput.json")


if __name__ == "__main__":
    main()
