"""RQc *simulation* benchmark: MobileNetV3-Small (GPU) vs HSV+LBP Ground Sense.

1. Renders (or loads) the domain-randomized MuJoCo terrain dataset
   (`scuttle.vision.terrain_dataset`), split 60/20/20 by episode.
2. Fits the classical HSV+LBP ridge baseline on the train split.
3. Fine-tunes an ImageNet-initialised MobileNetV3-Small on the GPU with per-sample
   photometric/geometric augmentation; the best epoch is chosen on val macro-F1.
4. Reports closed-set test accuracy / macro-F1 / per-class F1 / confusion matrices,
   open-set behaviour on the held-out unseen surfaces (rubber, carpet): normalized-
   entropy AUROC, rejection rate and open-set macro-F1 ("unseen-surface drop"),
   plus inference latency on this workstation (GPU and CPU).

All numbers are MuJoCo-render / GPU-workstation benchmarks, NOT real-world or
Raspberry Pi 5 results.

Usage:
    python experiments/train_ground_sense.py            # render dataset if missing
    python experiments/train_ground_sense.py --regen    # force re-render
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from scuttle.config import REPO_ROOT
from scuttle.simulation.build_model import build_all_models
from scuttle.simulation.scenes import build_all_scenes
from scuttle.vision.cls_metrics import auroc, classification_report, normalized_entropy
from scuttle.vision.terrain import (
    SEEN_TERRAINS,
    HSVLBPTerrainClassifier,
    MobileNetV3TerrainClassifier,
    extract_hsv_lbp_features,
)
from scuttle.vision.terrain_dataset import (
    GroundSenseDatasetSpec,
    generate_ground_sense_dataset,
    load_ground_sense_dataset,
)

RESULTS_DIR = REPO_ROOT / "experiments" / "results" / "ground_sense"
DATASET_PATH = REPO_ROOT / "data" / "ground_sense_v1.npz"
UNKNOWN = "unknown"


def _augment(x, torch, generator):
    """Per-sample photometric + affine augmentation on a normalized NCHW batch."""
    import torch.nn.functional as F

    n = x.shape[0]
    dev = x.device
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    img = x * std + mean  # back to [0, 1]

    def u(lo, hi, shape=(n, 1, 1, 1)):
        return lo + (hi - lo) * torch.rand(shape, device=dev, generator=generator)

    img = img * u(0.7, 1.3)  # brightness
    m = img.mean(dim=(1, 2, 3), keepdim=True)
    img = (img - m) * u(0.75, 1.25) + m  # contrast
    gray = img.mean(dim=1, keepdim=True)
    img = (img - gray) * u(0.75, 1.25) + gray  # saturation
    img = img * u(0.94, 1.06, (n, 3, 1, 1))  # white-balance jitter
    img = img + 0.02 * torch.randn(img.shape, device=dev, generator=generator)  # sensor noise

    # Random scale/translation/small rotation + horizontal flip via one affine grid
    s = u(0.75, 1.0, (n,))
    ang = u(-0.08, 0.08, (n,))
    tx, ty = u(-0.15, 0.15, (n,)), u(-0.15, 0.15, (n,))
    flip = torch.where(torch.rand(n, device=dev, generator=generator) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(ang) * s, torch.sin(ang) * s
    theta = torch.stack(
        [torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1
    )
    grid = F.affine_grid(theta, img.shape, align_corners=False)
    img = F.grid_sample(img, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    # Occasional defocus blur (3x3 box) to mimic motion/focus blur
    blur = torch.rand(n, device=dev, generator=generator) < 0.3
    if blur.any():
        k = torch.ones(3, 1, 3, 3, device=dev) / 9.0
        img[blur] = F.conv2d(F.pad(img[blur], (1, 1, 1, 1), mode="reflect"), k, groups=3)
    img = img.clamp(0.0, 1.0)
    return (img - mean) / std


def _macro_f1(y_true, y_pred, classes):
    return classification_report(y_true, y_pred, classes)["macro_f1"]


def train_mobilenet(clf, X_train, y_train, X_val, y_val, epochs, batch, lr, seed, log):
    torch = clf._torch
    import torch.nn as nn

    torch.manual_seed(seed)
    gen = torch.Generator(device=clf.device).manual_seed(seed)
    classes = clf.classes
    cidx = {c: i for i, c in enumerate(classes)}
    xt = clf.to_tensor(X_train)
    yt = torch.tensor([cidx[c] for c in y_train], device=clf.device)
    model = clf.model
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = int(np.ceil(len(X_train) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_epoch, pct_start=0.15)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=clf.device.startswith("cuda"))
    best = {"val_macro_f1": -1.0, "epoch": -1, "state": None}
    history = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X_train), device=clf.device, generator=gen)
        t0 = time.perf_counter()
        tot = 0.0
        for b in range(steps_per_epoch):
            idx = perm[b * batch : (b + 1) * batch]
            xb = _augment(xt[idx], torch, gen)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=clf.device.startswith("cuda")):
                loss = loss_fn(model(xb), yt[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss) * len(idx)
        probs = clf.predict_proba_batch(X_val)
        pred = [classes[i] for i in probs.argmax(1)]
        f1 = _macro_f1(y_val, pred, classes)
        history.append({"epoch": ep + 1, "train_loss": tot / len(X_train), "val_macro_f1": f1, "epoch_s": time.perf_counter() - t0})
        log(f"  epoch {ep + 1:2d}/{epochs}  loss {tot / len(X_train):.4f}  val macro-F1 {f1:.4f}  ({history[-1]['epoch_s']:.1f} s)")
        if f1 > best["val_macro_f1"]:
            best = {"val_macro_f1": f1, "epoch": ep + 1, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
    model.load_state_dict(best["state"])
    return history, best["epoch"], best["val_macro_f1"]


def open_set_eval(name, probs_test, y_test, probs_val, probs_unseen, classes):
    """Closed-set + open-set metrics; threshold calibrated on seen *val* (95% retained)."""
    pred_test = [classes[i] for i in probs_test.argmax(1)]
    closed = classification_report(y_test, pred_test, classes)
    h_val = normalized_entropy(probs_val)
    h_test = normalized_entropy(probs_test)
    h_unseen = normalized_entropy(probs_unseen)
    tau = float(np.quantile(h_val, 0.95))
    open_classes = list(classes) + [UNKNOWN]
    y_open = list(y_test) + [UNKNOWN] * len(probs_unseen)
    pred_open = [UNKNOWN if h > tau else classes[i] for h, i in zip(h_test, probs_test.argmax(1))]
    pred_open += [UNKNOWN if h > tau else classes[i] for h, i in zip(h_unseen, probs_unseen.argmax(1))]
    opened = classification_report(y_open, pred_open, open_classes)
    unseen_pred = [classes[i] for i in probs_unseen.argmax(1)]
    return {
        "model": name,
        "closed_set_test": closed,
        "open_set": {
            "entropy_threshold_val95": round(tau, 4),
            "auroc_entropy_seen_test_vs_unseen": round(auroc(h_test, h_unseen), 4),
            "seen_test_rejected_frac": round(float(np.mean(h_test > tau)), 4),
            "unseen_rejected_frac": round(float(np.mean(h_unseen > tau)), 4),
            "unseen_rejected_frac_at_monitor_0.85": round(float(np.mean(h_unseen > 0.85)), 4),
            "mean_norm_entropy_seen_test": round(float(h_test.mean()), 4),
            "mean_norm_entropy_unseen": round(float(h_unseen.mean()), 4),
            "mean_max_prob_seen_test": round(float(probs_test.max(1).mean()), 4),
            "mean_max_prob_unseen": round(float(probs_unseen.max(1).mean()), 4),
            "unseen_forced_label_histogram": {c: int(sum(p == c for p in unseen_pred)) for c in classes},
            "open_set_macro_f1": round(opened["macro_f1"], 4),
            "open_set_report": opened,
            "unseen_surface_macro_f1_drop": round(closed["macro_f1"] - opened["macro_f1"], 4),
        },
    }


def latency_ms(fn, n_warm=20, n_iter=200):
    for _ in range(n_warm):
        fn()
    ts = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return {"median_ms": round(float(np.median(ts)), 3), "p90_ms": round(float(np.percentile(ts, 90)), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regen", action="store_true")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    build_all_models()
    build_all_scenes()
    spec = GroundSenseDatasetSpec()
    t0 = time.perf_counter()
    if args.regen or not DATASET_PATH.exists():
        print(f"Rendering domain-randomized dataset -> {DATASET_PATH}")
        data = generate_ground_sense_dataset(spec, DATASET_PATH)
    else:
        data = load_ground_sense_dataset(DATASET_PATH)
    render_s = time.perf_counter() - t0
    X, y, split = data["patches"], data["labels"], data["splits"]
    sel = {s: np.where(split == s)[0] for s in ("train", "val", "test", "unseen")}
    print({k: len(v) for k, v in sel.items()})

    classes = SEEN_TERRAINS
    # --- Classical baseline -------------------------------------------------
    t1 = time.perf_counter()
    hsv = HSVLBPTerrainClassifier().fit(list(X[sel["train"]]), list(y[sel["train"]]))
    hsv_fit_s = time.perf_counter() - t1

    def hsv_probs(idx):
        return np.array([[pr[c] for c in classes] for _, _, pr in (hsv.predict(X[i]) for i in idx)])

    hsv_eval = open_set_eval("HSV+LBP ridge", hsv_probs(sel["test"]), list(y[sel["test"]]),
                             hsv_probs(sel["val"]), hsv_probs(sel["unseen"]), classes)

    # --- MobileNetV3-Small on GPU --------------------------------------------
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    mnet = MobileNetV3TerrainClassifier(classes=classes, device=device, pretrained=True)
    t2 = time.perf_counter()
    history, best_epoch, best_val = train_mobilenet(
        mnet, X[sel["train"]], list(y[sel["train"]]), X[sel["val"]], list(y[sel["val"]]),
        args.epochs, args.batch, args.lr, args.seed, print,
    )
    train_s = time.perf_counter() - t2
    mnet_eval = open_set_eval("MobileNetV3-Small", mnet.predict_proba_batch(X[sel["test"]]), list(y[sel["test"]]),
                              mnet.predict_proba_batch(X[sel["val"]]), mnet.predict_proba_batch(X[sel["unseen"]]), classes)

    # --- Latency on this workstation ------------------------------------------
    sample = X[sel["test"][0]]
    lat = {"hsv_lbp_cpu_feature_plus_predict": latency_ms(lambda: hsv.predict(sample)),
           "hsv_lbp_cpu_feature_only": latency_ms(lambda: extract_hsv_lbp_features(sample))}
    if device.startswith("cuda"):
        lat["mobilenetv3_gpu_fp32_batch1"] = latency_ms(lambda: (mnet.predict_proba_batch([sample]), torch.cuda.synchronize()))
        half = MobileNetV3TerrainClassifier(classes=classes, device=device)
        half.model.load_state_dict(mnet.model.state_dict())
        half.model = half.model.half().eval()
        half.half = True
        lat["mobilenetv3_gpu_fp16_batch1"] = latency_ms(lambda: (half.predict_proba_batch([sample]), torch.cuda.synchronize()))
        batch32 = X[sel["test"][:32]]
        b = latency_ms(lambda: (mnet.predict_proba_batch(batch32), torch.cuda.synchronize()), n_iter=50)
        lat["mobilenetv3_gpu_fp32_batch32_ms_per_image"] = round(b["median_ms"] / 32.0, 3)
    cpu_clf = MobileNetV3TerrainClassifier(classes=classes, device="cpu")
    cpu_clf.model.load_state_dict({k: v.cpu() for k, v in mnet.model.state_dict().items()})
    lat["mobilenetv3_cpu_fp32_batch1"] = latency_ms(lambda: cpu_clf.predict_proba_batch([sample]), n_iter=100)

    # --- Persist weights & figures -------------------------------------------
    ckpt = RESULTS_DIR / "mobilenetv3_small_terrain_fp16.pt"
    mnet.save(ckpt, half=True, metadata={"best_epoch": best_epoch, "val_macro_f1": best_val, "dataset": spec.to_dict()})
    hsv.save(RESULTS_DIR / "hsv_lbp_terrain.npz")
    payload = {
        "benchmark": "RQc Ground Sense - MuJoCo domain-randomized SIMULATION benchmark (not real-world)",
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cpu": platform.processor(),
            "torch": torch.__version__,
        },
        "dataset": {**spec.to_dict(), "n_frames": int(len(X)), "split_counts": {k: int(len(v)) for k, v in sel.items()},
                    "render_or_load_s": round(render_s, 1), "path_not_committed": str(DATASET_PATH.relative_to(REPO_ROOT))},
        "mobilenetv3_training": {"epochs": args.epochs, "batch": args.batch, "lr": args.lr, "init": "ImageNet-1K (torchvision IMAGENET1K_V1)",
                                 "best_epoch": best_epoch, "best_val_macro_f1": round(best_val, 4), "train_s": round(train_s, 1), "history": history},
        "hsv_lbp_fit_s": round(hsv_fit_s, 2),
        "results": {"hsv_lbp": hsv_eval, "mobilenetv3_small": mnet_eval},
        "latency_workstation": lat,
        "weights": {"mobilenetv3_fp16": ckpt.name, "size_kb": round(ckpt.stat().st_size / 1024, 1), "hsv_lbp": "hsv_lbp_terrain.npz"},
    }
    (RESULTS_DIR / "ground_sense_benchmark.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _plots(payload, X, y, sel, classes)
    for key in ("hsv_lbp", "mobilenetv3_small"):
        r = payload["results"][key]
        print(f"{r['model']:18s} test acc {r['closed_set_test']['accuracy']:.4f} macro-F1 {r['closed_set_test']['macro_f1']:.4f} | "
              f"unseen AUROC {r['open_set']['auroc_entropy_seen_test_vs_unseen']:.3f} rejected {r['open_set']['unseen_rejected_frac']:.2f} "
              f"open-set F1 {r['open_set']['open_set_macro_f1']:.4f}")
    print(json.dumps(lat, indent=1))


def _plots(payload, X, y, sel, classes):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, key in zip(axes, ("hsv_lbp", "mobilenetv3_small")):
        rep = payload["results"][key]["closed_set_test"]
        cm = np.asarray(rep["confusion_matrix"], dtype=float)
        cmn = cm / np.maximum(1, cm.sum(1, keepdims=True))
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
        ax.set_xticks(range(len(classes)), classes, rotation=30)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{payload['results'][key]['model']}\nacc {rep['accuracy']:.3f} | macro-F1 {rep['macro_f1']:.3f}")
    fig.suptitle("Ground Sense confusion matrices (MuJoCo test episodes, simulation)")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "ground_sense_confusion.png", dpi=140)
    plt.close(fig)

    rng = np.random.default_rng(0)
    terr = list(classes) + ["rubber", "carpet"]
    fig, axes = plt.subplots(len(terr), 4, figsize=(9, 1.25 * len(terr)))
    for r, t in enumerate(terr):
        idx = np.where(y == t)[0]
        for c, i in enumerate(rng.choice(idx, 4, replace=False)):
            axes[r, c].imshow(X[i])
            axes[r, c].axis("off")
        axes[r, 0].set_title(t + (" (unseen)" if t not in classes else ""), fontsize=8, loc="left")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "ground_sense_dataset_samples.png", dpi=110)
    plt.close(fig)

    hist = payload["mobilenetv3_training"]["history"]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot([h["epoch"] for h in hist], [h["train_loss"] for h in hist], "o-", label="train loss")
    ax2 = ax.twinx()
    ax2.plot([h["epoch"] for h in hist], [h["val_macro_f1"] for h in hist], "s-", color="#C85A32", label="val macro-F1")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax2.set_ylabel("val macro-F1")
    ax.set_title("MobileNetV3-Small fine-tuning (GPU, simulation data)")
    fig.legend(loc="center right")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "ground_sense_training_curve.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
