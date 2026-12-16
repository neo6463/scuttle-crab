"""Riddle Mode (RQa) YOLO11n pipeline: scene-level split, fine-tune, ONNX / INT8 / NCNN export, latency.

Dataset layout (robot captures, YOLO txt labels using RIDDLE_CLASSES indices)::

    data/riddle_raw/<scene_id>/images/*.jpg
    data/riddle_raw/<scene_id>/labels/*.txt

`split` assigns whole scenes to train/val/test (60/20/20 of frames), so frames of one
capture session never leak across splits. `prepare-coco128` builds a tiny DEMO dataset
from COCO128 (each image is its own "scene") only to exercise the pipeline end to end;
its mAP is not a Riddle Mode accuracy claim.

Subcommands: prepare-coco128 | split | train | export | bench | pipeline | all

Latency numbers are measured on this GPU workstation (CUDA / x86 CPU), NOT on a
Raspberry Pi 5. INT8 ONNX uses onnxruntime static QDQ quantization calibrated on
the validation split.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import time
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # never pip-install behind the user's back
os.environ.setdefault("YOLO_OFFLINE", "true")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from scuttle.config import REPO_ROOT  # noqa: E402
from scuttle.vision.riddle import ATTRIBUTE_CARDS  # noqa: E402

RIDDLE_CLASSES: List[str] = list(ATTRIBUTE_CARDS)  # 12 classes, index = YOLO class id
COCO80_ID = {"person": 0, "bicycle": 1, "bench": 13, "bird": 14, "cat": 15, "dog": 16, "backpack": 24,
             "sports ball": 32, "bottle": 39, "cup": 41, "chair": 56, "potted plant": 58}
DATA = REPO_ROOT / "data"
RAW = DATA / "riddle_raw"
SPLIT_DIR = DATA / "riddle_yolo"
RUNS = REPO_ROOT / "runs" / "riddle"
OUT = REPO_ROOT / "experiments" / "results" / "riddle_yolo11n"
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def _disable_telemetry():
    from ultralytics import settings

    settings.update({"sync": False})


def prepare_coco128(zip_path: Path, raw: Path = RAW) -> Dict:
    """DEMO ONLY: remap COCO128 labels to the 12 Riddle classes; one image = one scene."""
    remap = {COCO80_ID[c]: i for i, c in enumerate(RIDDLE_CLASSES)}
    tmp = DATA / "downloads" / "coco128_extract"
    if not tmp.exists():
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(tmp)
    img_dir = next(tmp.rglob("images/train2017"))
    lab_dir = img_dir.parent.parent / "labels" / "train2017"
    kept = 0
    for img in sorted(img_dir.glob("*.jpg")):
        lab = lab_dir / f"{img.stem}.txt"
        if not lab.exists():
            continue
        rows = []
        for line in lab.read_text().splitlines():
            parts = line.split()
            if parts and int(parts[0]) in remap:
                rows.append(" ".join([str(remap[int(parts[0])])] + parts[1:5]))
        if not rows:
            continue
        scene = raw / f"coco128_{img.stem}"
        (scene / "images").mkdir(parents=True, exist_ok=True)
        (scene / "labels").mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, scene / "images" / img.name)
        (scene / "labels" / f"{img.stem}.txt").write_text("\n".join(rows) + "\n")
        kept += 1
    return {"source": "COCO128 (demo)", "images_with_riddle_classes": kept}


def scene_split(raw: Path = RAW, out: Path = SPLIT_DIR, fractions=(0.6, 0.2, 0.2), seed: int = 0) -> Dict:
    """Assign whole scenes to splits, greedily matching the target frame fractions."""
    scenes = {}
    for sdir in sorted(p for p in raw.iterdir() if p.is_dir()):
        imgs = sorted(p for p in (sdir / "images").glob("*") if p.suffix.lower() in IMG_EXT)
        if imgs:
            scenes[sdir.name] = imgs
    if len(scenes) < 3:
        raise SystemExit(f"Need >= 3 scenes under {raw}, found {len(scenes)}")
    order = list(scenes)
    np.random.default_rng(seed).shuffle(order)
    names = ("train", "val", "test")
    total = sum(len(v) for v in scenes.values())
    assigned = {n: [] for n in names}
    counts = dict.fromkeys(names, 0)
    for i, sc in enumerate(order):
        if i < 3:  # guarantee every split gets at least one scene
            n = names[i]
        else:
            n = max(names, key=lambda k: fractions[names.index(k)] * total - counts[k])
        assigned[n].append(sc)
        counts[n] += len(scenes[sc])
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for n in names:
        paths = [str(p.resolve()) for sc in assigned[n] for p in scenes[sc]]
        (out / f"{n}.txt").write_text("\n".join(paths) + "\n")
        inst = np.zeros(len(RIDDLE_CLASSES), dtype=int)
        for p in paths:
            lab = Path(p).parent.parent / "labels" / f"{Path(p).stem}.txt"
            if lab.exists():
                for line in lab.read_text().splitlines():
                    if line.strip():
                        inst[int(line.split()[0])] += 1
        stats[n] = {"scenes": len(assigned[n]), "images": len(paths), "instances": dict(zip(RIDDLE_CLASSES, inst.tolist()))}
    assert not (set(assigned["train"]) & set(assigned["val"]) or set(assigned["train"]) & set(assigned["test"]) or set(assigned["val"]) & set(assigned["test"]))
    yaml = out / "riddle12.yaml"
    yaml.write_text(
        f"path: {out.resolve().as_posix()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
        + "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(RIDDLE_CLASSES))
    )
    return {"yaml": str(yaml.relative_to(REPO_ROOT)), "seed": seed, "fractions": fractions, "frames_total": total, "splits": stats}


def _device():
    import torch

    return 0 if torch.cuda.is_available() else "cpu"


def train(yaml: Path, weights: Path, epochs: int, batch: int, seed: int) -> Dict:
    from ultralytics import YOLO

    _disable_telemetry()
    model = YOLO(str(weights))
    t0 = time.perf_counter()
    model.train(data=str(yaml), imgsz=320, epochs=epochs, batch=batch, seed=seed, deterministic=True, workers=0,
                device=_device(), project=str(RUNS), name="riddle12", exist_ok=True, plots=False, verbose=False)
    best = Path(model.trainer.best)
    res = {"epochs": epochs, "batch": batch, "seed": seed, "train_s": round(time.perf_counter() - t0, 1), "best": str(best.relative_to(REPO_ROOT))}
    for split in ("val", "test"):
        m = YOLO(str(best)).val(data=str(yaml), split=split, imgsz=320, batch=batch, device=_device(), plots=False, verbose=False)
        res[f"{split}_mAP50"] = round(float(m.box.map50), 4)
        res[f"{split}_mAP50_95"] = round(float(m.box.map), 4)
    return res


class _CalibReader:
    def __init__(self, paths: List[str], input_name: str, imgsz: int):
        self.paths, self.input_name, self.imgsz, self.i = paths, input_name, imgsz, 0

    def get_next(self):
        if self.i >= len(self.paths):
            return None
        img = cv2.imread(self.paths[self.i])
        self.i += 1
        return {self.input_name: letterbox_chw(img[:, :, ::-1], self.imgsz)}

    def rewind(self):
        self.i = 0


def letterbox_chw(rgb: np.ndarray, imgsz: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    r = min(imgsz / h, imgsz / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    canvas = np.full((imgsz, imgsz, 3), 114, np.uint8)
    top, left = (imgsz - nh) // 2, (imgsz - nw) // 2
    canvas[top : top + nh, left : left + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return (canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0).copy()


def export(weights: Path, calib_list: Path | None, ncnn: bool = True) -> Dict:
    from ultralytics import YOLO

    _disable_telemetry()
    out = {}
    onnx_path = Path(YOLO(str(weights)).export(format="onnx", imgsz=320, simplify=True, dynamic=False))
    out["onnx_fp32"] = {"path": str(onnx_path), "size_mb": round(onnx_path.stat().st_size / 1e6, 2)}
    try:
        import onnxruntime as ort
        from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

        import onnx

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        paths = []
        for lst in (calib_list, calib_list.with_name("train.txt") if calib_list else None):
            if lst and lst.exists():
                paths += lst.read_text().split()
        if not paths:
            from ultralytics.utils import ASSETS

            paths = [str(p) for p in Path(ASSETS).glob("*.jpg")]
        # The Detect head concatenates pixel-scale boxes (0..320) with 0..1 class scores in one
        # tensor; quantizing that tail with a shared scale wipes out every class score (the first
        # INT8 export returned zero detections). Keep the decode tail (DFL, box maths, concat,
        # sigmoid) in float and quantize the backbone/neck/head convolutions only.
        graph = onnx.load(str(onnx_path)).graph
        head = [n for n in graph.node if n.name.startswith("/model.23/")]
        exclude = [n.name for n in head if n.op_type != "Conv" or "/dfl/" in n.name]
        int8 = onnx_path.with_name(onnx_path.stem + "_int8.onnx")
        quantize_static(str(onnx_path), str(int8), _CalibReader(paths[:64], sess.get_inputs()[0].name, 320),
                        quant_format=QuantFormat.QDQ, per_channel=True, weight_type=QuantType.QInt8,
                        activation_type=QuantType.QUInt8, calibrate_method=CalibrationMethod.MinMax,
                        nodes_to_exclude=exclude)
        out["onnx_int8"] = {"path": str(int8), "size_mb": round(int8.stat().st_size / 1e6, 2), "calibration_images": len(paths[:64]),
                            "float_nodes_in_detect_tail": len(exclude),
                            "method": "onnxruntime quantize_static QDQ, per-channel QInt8 weights / QUInt8 activations, MinMax; "
                                      "Detect-head decode tail (DFL/box maths/concat/sigmoid) kept in float"}
    except Exception as exc:
        out["onnx_int8"] = {"error": f"{type(exc).__name__}: {exc}"}
    if ncnn:
        try:
            p = YOLO(str(weights)).export(format="ncnn", imgsz=320)
            out["ncnn"] = {"path": str(p)}
        except Exception as exc:
            out["ncnn"] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def _bench_model(model_path: str, img: np.ndarray, device, half: bool = False, n: int = 60) -> Dict:
    from ultralytics import YOLO

    m = YOLO(model_path, task="detect")
    for _ in range(10):
        m.predict(img, imgsz=320, device=device, half=half, verbose=False)
    wall, pre, inf, post = [], [], [], []
    for _ in range(n):
        t0 = time.perf_counter()
        r = m.predict(img, imgsz=320, device=device, half=half, verbose=False)[0]
        wall.append((time.perf_counter() - t0) * 1000.0)
        pre.append(r.speed["preprocess"])
        inf.append(r.speed["inference"])
        post.append(r.speed["postprocess"])
    names = r.names
    dets = [(names[int(c)], round(float(s), 3)) for c, s in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist())]
    return {"end_to_end_median_ms": round(float(np.median(wall)), 2), "inference_median_ms": round(float(np.median(inf)), 2),
            "preprocess_median_ms": round(float(np.median(pre)), 2), "postprocess_median_ms": round(float(np.median(post)), 2),
            "detections_on_bus_jpg": dets}


def bench(weights: Path, exports: Dict) -> Dict:
    import torch
    from ultralytics.utils import ASSETS

    img = cv2.imread(str(Path(ASSETS) / "bus.jpg"))
    res = {"image": "ultralytics ASSETS/bus.jpg (810x1080)", "imgsz": 320}
    if torch.cuda.is_available():
        res["torch_cuda_fp32"] = _bench_model(str(weights), img, 0)
        res["torch_cuda_fp16"] = _bench_model(str(weights), img, 0, half=True)
    res["torch_cpu_fp32"] = _bench_model(str(weights), img, "cpu", n=30)
    for key in ("onnx_fp32", "onnx_int8", "ncnn"):
        if key in exports and "path" in exports[key]:
            try:
                res[f"{key}_cpu"] = _bench_model(exports[key]["path"], img, "cpu", n=30)
            except Exception as exc:
                res[f"{key}_cpu"] = {"error": f"{type(exc).__name__}: {exc}"}
    return res


def pipeline_check(weights: Path) -> Dict:
    """Run YOLO11Detector inside ScuttlePerceptionPipeline on MuJoCo stereo and a real photo."""
    from ultralytics.utils import ASSETS

    from scuttle.simulation.build_model import build_all_models
    from scuttle.simulation.env import ScuttleSimEnv
    from scuttle.simulation.scenes import build_all_scenes
    from scuttle.vision.perception import ScuttlePerceptionPipeline
    from scuttle.vision.riddle import YOLO11Detector

    _disable_telemetry()
    build_all_models()
    build_all_scenes()
    det = YOLO11Detector(weights_path=str(weights), imgsz=320, conf=0.35)
    pipe = ScuttlePerceptionPipeline(detector=det)
    out = {}
    env = ScuttleSimEnv(scene="stereo_objects")
    try:
        left, right, _, _ = env.render_stereo(640, 480, depth=False)
        st = env.get_state()
    finally:
        env.close()
    photo = cv2.resize(cv2.imread(str(Path(ASSETS) / "bus.jpg"))[:, :, ::-1], (640, 480))
    for name, (l_img, r_img) in {"mujoco_stereo_objects": (left, right), "bus_jpg_mono_as_stereo": (photo, photo)}.items():
        pipe.reset()
        times = []
        for _ in range(15):
            t0 = time.perf_counter()
            state = pipe.process(l_img, r_img, st.imu_accel_m_s2, st.imu_gyro_rad_s, dt=0.1)
            times.append((time.perf_counter() - t0) * 1000.0)
        out[name] = {
            "pipeline_median_ms": round(float(np.median(times)), 2),
            "detections": [(d.class_name, round(d.confidence, 3)) for d in state.detections],
            "riddles": [asdict(r) for r in state.riddles][:3],
            "oled_expression": state.oled_expression,
        }
    return out


def _relpaths(obj):
    """Store paths inside the repo as repo-relative POSIX strings (no local user/home paths in reports)."""
    if isinstance(obj, dict):
        return {k: _relpaths(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_relpaths(v) for v in obj]
    if isinstance(obj, str):
        for root in (str(REPO_ROOT), str(REPO_ROOT).replace("\\", "/")):
            if obj.startswith(root):
                return obj[len(root):].lstrip("\\/").replace("\\", "/")
    return obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prepare-coco128", "split", "train", "export", "bench", "pipeline", "all"))
    ap.add_argument("--weights", type=Path, default=DATA / "weights" / "yolo11n.pt")
    ap.add_argument("--coco128-zip", type=Path, default=DATA / "downloads" / "coco128.zip")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-ncnn", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    report_path = OUT / "riddle_yolo11n_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    report["note"] = ("Workstation benchmark (CUDA GPU / x86 CPU), not Raspberry Pi 5. Training/eval on the COCO128-derived "
                      "demo split only validates the pipeline; it is not a Riddle Mode accuracy result.")
    report["host"] = {"platform": platform.platform(), "cpu": platform.processor()}
    report["classes"] = RIDDLE_CLASSES
    cmds = ["prepare-coco128", "split", "train", "export", "bench", "pipeline"] if args.cmd == "all" else [args.cmd]
    for cmd in cmds:
        print(f"== {cmd}")
        if cmd == "prepare-coco128":
            if not RAW.exists() or not any(RAW.iterdir()):
                report["dataset"] = prepare_coco128(args.coco128_zip)
        elif cmd == "split":
            report["split"] = scene_split(seed=args.seed)
        elif cmd == "train":
            report["train_demo"] = train(SPLIT_DIR / "riddle12.yaml", args.weights, args.epochs, args.batch, args.seed)
        elif cmd == "export":
            best = REPO_ROOT / report.get("train_demo", {}).get("best", str(args.weights))
            report["export_demo_model"] = export(best if best.exists() else args.weights, SPLIT_DIR / "val.txt", ncnn=not args.no_ncnn)
            report["export_pretrained"] = export(args.weights, SPLIT_DIR / "val.txt", ncnn=not args.no_ncnn)
        elif cmd == "bench":
            report["latency_pretrained_yolo11n"] = bench(args.weights, report.get("export_pretrained", {}))
        elif cmd == "pipeline":
            report["perception_pipeline_integration"] = pipeline_check(args.weights)
        report_path.write_text(json.dumps(_relpaths(report), indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("classes",)}, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
