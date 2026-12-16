"""Ground Sense: look-ahead terrain classification (HSV+LBP baseline & MobileNetV3-Small)."""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from scuttle.simulation.adaptive_controller import TERRAIN_TO_GAIT

SEEN_TERRAINS: Tuple[str, ...] = ("paving", "tile", "grass", "gravel", "sand")


def extract_ground_patch(rgb: np.ndarray) -> np.ndarray:
    """Crop the look-ahead lower image band (1-2 steps ahead of front tarsi)."""
    h, w = rgb.shape[:2]
    y0, y1 = int(0.65 * h), int(0.98 * h)
    x0, x1 = int(0.15 * w), int(0.85 * w)
    return rgb[y0:y1, x0:x1]


def compute_lbp_histogram(gray: np.ndarray, bins: int = 32) -> np.ndarray:
    """Compute 8-neighbor Local Binary Pattern (Ojala et al. 2002) texture histogram."""
    g = cv2.resize(gray, (128, 64), interpolation=cv2.INTER_AREA).astype(np.int16)
    center = g[1:-1, 1:-1]
    offsets = [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (1, 0),
        (1, -1),
        (0, -1),
    ]
    h, w = center.shape
    codes = np.zeros((h, w), dtype=np.uint8)
    for bit, (dy, dx) in enumerate(offsets):
        nbr = g[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        codes |= ((nbr >= center).astype(np.uint8) << bit)

    hist, _ = np.histogram(codes, bins=bins, range=(0, 256))
    hist = hist.astype(np.float32)
    return hist / (hist.sum() + 1e-6)


def extract_hsv_lbp_features(patch_rgb: np.ndarray) -> np.ndarray:
    """Extract concatenated normalized HSV color + LBP texture feature vector (72 dims)."""
    resized = cv2.resize(patch_rgb, (128, 64), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)

    h_hist = cv2.calcHist([hsv], [0], None, [18], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [10], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [12], [0, 256]).flatten()
    for arr in (h_hist, s_hist, v_hist):
        arr /= arr.sum() + 1e-6

    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    lbp_hist = compute_lbp_histogram(gray, bins=32)

    # Add mean/std summary statistics for illumination/contrast stability
    stats = np.array(
        [
            float(np.mean(hsv[:, :, 0])) / 180.0,
            float(np.mean(hsv[:, :, 1])) / 255.0,
            float(np.mean(hsv[:, :, 2])) / 255.0,
            float(np.std(gray)) / 128.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([h_hist, s_hist, v_hist, lbp_hist, stats]).astype(np.float32)


class HSVLBPTerrainClassifier:
    """Classical HSV + LBP linear ridge classifier baseline (Paper §II-B & §IV-B)."""

    def __init__(self, classes: Sequence[str] = SEEN_TERRAINS, reg_lambda: float = 1.0) -> None:
        self.classes = tuple(classes)
        self.reg_lambda = reg_lambda
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None
        self._weights: Optional[np.ndarray] = None  # (D+1, C)

    def fit(self, patches: Sequence[np.ndarray], labels: Sequence[str]) -> "HSVLBPTerrainClassifier":
        X = np.stack([extract_hsv_lbp_features(p) for p in patches], axis=0)
        self._mean = X.mean(axis=0)
        self._std = np.maximum(X.std(axis=0), 1e-4)
        Xn = (X - self._mean) / self._std
        Xb = np.hstack([Xn, np.ones((Xn.shape[0], 1), dtype=np.float32)])

        class_to_idx = {c: i for i, c in enumerate(self.classes)}
        Y = np.zeros((len(labels), len(self.classes)), dtype=np.float32)
        for row, lbl in enumerate(labels):
            Y[row, class_to_idx[lbl]] = 1.0

        d = Xb.shape[1]
        reg = self.reg_lambda * np.eye(d, dtype=np.float32)
        reg[-1, -1] = 1e-6  # unregularized bias
        self._weights = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ Y)
        return self

    def predict(self, patch_rgb: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        if self._weights is None or self._mean is None or self._std is None:
            raise RuntimeError("HSVLBPTerrainClassifier must be fitted or loaded before predict().")
        feat = extract_hsv_lbp_features(patch_rgb)
        xn = (feat - self._mean) / self._std
        xb = np.append(xn, 1.0)
        logits = xb @ self._weights
        # Temperature-scaled softmax for calibrated probability/entropy thresholding
        scaled = (logits - np.max(logits)) * 1.5
        exp_l = np.exp(scaled)
        probs = exp_l / (np.sum(exp_l) + 1e-9)
        best_idx = int(np.argmax(probs))
        probs_dict = {cls: float(probs[i]) for i, cls in enumerate(self.classes)}
        return self.classes[best_idx], float(probs[best_idx]), probs_dict

    def save(self, path: Path | str) -> None:
        if self._weights is None:
            raise RuntimeError("Cannot save unfitted classifier.")
        np.savez(
            Path(path),
            classes=np.array(self.classes),
            mean=self._mean,
            std=self._std,
            weights=self._weights,
        )

    @classmethod
    def load(cls, path: Path | str) -> "HSVLBPTerrainClassifier":
        data = np.load(Path(path), allow_pickle=False)
        obj = cls(classes=[str(c) for c in data["classes"]])
        obj._mean = data["mean"]
        obj._std = data["std"]
        obj._weights = data["weights"]
        return obj


class MobileNetV3TerrainClassifier:
    """Optional PyTorch MobileNetV3-Small classifier for Colab T4 GPU & Pi 5 inference."""

    def __init__(self, classes: Sequence[str] = SEEN_TERRAINS, device: str = "cpu") -> None:
        try:
            import torch
            import torch.nn as nn
            from torchvision import models
        except ImportError as exc:
            raise ImportError(
                "MobileNetV3TerrainClassifier requires `torch` and `torchvision`. "
                "Install with `pip install -e .[ml]` or run in Google Colab."
            ) from exc

        self._torch = torch
        self.classes = tuple(classes)
        self.device = device
        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, len(self.classes))
        self.model = model.to(device)

    def predict(self, patch_rgb: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        torch = self._torch
        self.model.eval()
        resized = cv2.resize(patch_rgb, (224, 112), interpolation=cv2.INTER_AREA)
        arr = resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)[0]
            probs = torch.softmax(logits, dim=0).cpu().numpy()
        best_idx = int(np.argmax(probs))
        return self.classes[best_idx], float(probs[best_idx]), {
            c: float(probs[i]) for i, c in enumerate(self.classes)
        }


@dataclass(frozen=True)
class TerrainPrediction:
    """Ground Sense output including entropy check and temporal smoothing."""

    raw_label: str
    smoothed_label: str
    confidence: float
    entropy: float
    recommended_gait: str
    uncertain: bool


class GroundSenseMonitor:
    """Stateful look-ahead terrain monitor with entropy rejection & 1 s voting."""

    def __init__(
        self,
        classifier: HSVLBPTerrainClassifier | MobileNetV3TerrainClassifier,
        window_frames: int = 10,
        max_normalized_entropy: float = 0.85,
    ) -> None:
        self.classifier = classifier
        self.max_normalized_entropy = max_normalized_entropy
        self._history: Deque[str] = deque(maxlen=window_frames)

    def reset(self) -> None:
        self._history.clear()

    def process_frame(self, full_rgb: np.ndarray) -> TerrainPrediction:
        patch = extract_ground_patch(full_rgb)
        label, conf, probs = self.classifier.predict(patch)
        n_cls = max(2, len(probs))
        entropy = -sum(p * math.log(max(p, 1e-9)) for p in probs.values())
        norm_entropy = entropy / math.log(n_cls)

        uncertain = norm_entropy > self.max_normalized_entropy
        voted_input = "unsure" if uncertain else label
        self._history.append(voted_input)
        smoothed = Counter(self._history).most_common(1)[0][0]
        gait = TERRAIN_TO_GAIT.get(smoothed, "wave")
        return TerrainPrediction(
            raw_label=label,
            smoothed_label=smoothed,
            confidence=conf,
            entropy=float(norm_entropy),
            recommended_gait=gait,
            uncertain=uncertain or smoothed == "unsure",
        )
