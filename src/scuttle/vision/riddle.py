"""Riddle Mode: IoU tracking, 12-class attribute cards, live HSV cues, and non-naming riddle generation."""

from __future__ import annotations

import re
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from scuttle.vision.homography import project_pixel_to_ground


@dataclass(frozen=True)
class Detection:
    """Single 2D object detection in image pixel coordinates."""

    class_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]  # (x1, y1, x2, y2)


@dataclass(frozen=True)
class AttributeCard:
    """Per-class semantic attribute card and forbidden lexical blocklist."""

    class_name: str
    noun_phrase: str
    clue1_trait: str
    clue2_trait: str
    forbidden_terms: Tuple[str, ...]


ATTRIBUTE_CARDS: Dict[str, AttributeCard] = {
    "person": AttributeCard(
        class_name="person",
        noun_phrase="someone standing upright",
        clue1_trait="walks on two legs and often carries things in their hands",
        clue2_trait="can talk back and guess the clues I am speaking right now",
        forbidden_terms=("person", "people", "human", "man", "woman", "boy", "girl", "child"),
    ),
    "cat": AttributeCard(
        class_name="cat",
        noun_phrase="creature with four legs",
        clue1_trait="has soft fur, whiskers, and sleeps a lot during the day",
        clue2_trait="purrs softly when you stroke behind its ears",
        forbidden_terms=("cat", "cats", "kitten", "feline", "kitty"),
    ),
    "dog": AttributeCard(
        class_name="dog",
        noun_phrase="loyal four-legged companion",
        clue1_trait="wags its tail excitedly and loves going for walks",
        clue2_trait="barks at strangers and fetches thrown toys",
        forbidden_terms=("dog", "dogs", "puppy", "pup", "canine", "hound"),
    ),
    "bird": AttributeCard(
        class_name="bird",
        noun_phrase="feathered animal with two wings",
        clue1_trait="hops lightly on two thin feet and has a small beak",
        clue2_trait="can flutter up into trees and sing early in the morning",
        forbidden_terms=("bird", "birds", "avian", "sparrow", "pigeon"),
    ),
    "chair": AttributeCard(
        class_name="chair",
        noun_phrase="piece of furniture with four legs and a backrest",
        clue1_trait="stays still in a room so tired people can rest upon it",
        clue2_trait="usually tucks neatly underneath a table or desk",
        forbidden_terms=("chair", "chairs", "seat", "armchair", "stool"),
    ),
    "bench": AttributeCard(
        class_name="bench",
        noun_phrase="wide resting structure built for more than one",
        clue1_trait="stretches horizontally outdoors along parks or paths",
        clue2_trait="lets several people sit side by side while watching the street",
        forbidden_terms=("bench", "benches", "pew", "seat"),
    ),
    "bottle": AttributeCard(
        class_name="bottle",
        noun_phrase="tall narrow container with a small cap",
        clue1_trait="holds water or juice inside and stands upright on flat surfaces",
        clue2_trait="has a twist-off top that you unscrew before taking a sip",
        forbidden_terms=("bottle", "bottles", "flask", "jug"),
    ),
    "cup": AttributeCard(
        class_name="cup",
        noun_phrase="small open-topped vessel",
        clue1_trait="sits beside a saucer or desk holding something warm or cold to drink",
        clue2_trait="often has a curved handle on one side for your fingers",
        forbidden_terms=("cup", "cups", "mug", "mugs", "glass", "tumbler"),
    ),
    "sports ball": AttributeCard(
        class_name="sports ball",
        noun_phrase="round bouncy object",
        clue1_trait="rolls easily across the floor when nudged",
        clue2_trait="is kicked, bounced, or thrown during outdoor games",
        forbidden_terms=("ball", "balls", "sports ball", "soccer", "football", "basketball"),
    ),
    "backpack": AttributeCard(
        class_name="backpack",
        noun_phrase="soft zippered carrier with two straps",
        clue1_trait="rests on the ground with pockets full of notebooks or gear",
        clue2_trait="hangs over both shoulders when students carry it to class",
        forbidden_terms=("backpack", "backpacks", "bag", "rucksack", "knapsack"),
    ),
    "potted plant": AttributeCard(
        class_name="potted plant",
        noun_phrase="living green decoration in a container",
        clue1_trait="grows leaves upward from soil inside a small tub",
        clue2_trait="needs sunlight and occasional watering to stay fresh",
        forbidden_terms=("plant", "plants", "potted plant", "pot", "flower", "flowerpot"),
    ),
    "bicycle": AttributeCard(
        class_name="bicycle",
        noun_phrase="two-wheeled frame with handlebars",
        clue1_trait="leans on a kickstand and rolls smoothly on thin rubber tires",
        clue2_trait="moves forward when a rider pushes two pedals with their feet",
        forbidden_terms=("bicycle", "bicycles", "bike", "bikes", "cycle"),
    ),
}


def compute_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-9)


@dataclass
class Track:
    track_id: int
    bbox_xyxy: Tuple[float, float, float, float]
    class_history: Deque[str] = field(default_factory=lambda: deque(maxlen=5))
    confidence_history: Deque[float] = field(default_factory=lambda: deque(maxlen=5))
    missed_frames: int = 0

    @property
    def confirmed_class(self) -> Optional[str]:
        if len(self.class_history) < 5:
            return None
        cls, count = Counter(self.class_history).most_common(1)[0]
        return cls if count >= 3 else None

    @property
    def mean_confidence(self) -> float:
        if not self.confidence_history:
            return 0.0
        return float(sum(self.confidence_history) / len(self.confidence_history))


class GreedyIoUTracker:
    """Multi-frame IoU tracker (IoU >= 0.3, max age 5, 5-frame majority vote)."""

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 5) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self._next_id = 1
        self.tracks: List[Track] = []

    def reset(self) -> None:
        self._next_id = 1
        self.tracks.clear()

    def update(self, detections: Sequence[Detection]) -> List[Track]:
        unmatched_tracks = set(range(len(self.tracks)))
        matched_dets = set()

        # Greedy matching by highest confidence detections first
        det_order = sorted(range(len(detections)), key=lambda i: detections[i].confidence, reverse=True)
        for di in det_order:
            det = detections[di]
            best_ti = None
            best_iou = self.iou_threshold
            for ti in unmatched_tracks:
                iou = compute_iou(self.tracks[ti].bbox_xyxy, det.bbox_xyxy)
                if iou >= best_iou:
                    best_iou = iou
                    best_ti = ti
            if best_ti is not None:
                tr = self.tracks[best_ti]
                tr.bbox_xyxy = det.bbox_xyxy
                tr.class_history.append(det.class_name)
                tr.confidence_history.append(det.confidence)
                tr.missed_frames = 0
                unmatched_tracks.remove(best_ti)
                matched_dets.add(di)

        for ti in unmatched_tracks:
            self.tracks[ti].missed_frames += 1

        self.tracks = [tr for tr in self.tracks if tr.missed_frames <= self.max_age]

        for di, det in enumerate(detections):
            if di not in matched_dets:
                tr = Track(track_id=self._next_id, bbox_xyxy=det.bbox_xyxy)
                self._next_id += 1
                tr.class_history.append(det.class_name)
                tr.confidence_history.append(det.confidence)
                self.tracks.append(tr)

        return list(self.tracks)


def dominant_hsv_color_name(rgb: np.ndarray, bbox_xyxy: Tuple[float, float, float, float]) -> str:
    """Extract a human-friendly dominant color cue inside the bounding box."""
    h, w = rgb.shape[:2]
    x1 = max(0, min(w - 1, int(bbox_xyxy[0])))
    y1 = max(0, min(h - 1, int(bbox_xyxy[1])))
    x2 = max(x1 + 1, min(w, int(bbox_xyxy[2])))
    y2 = max(y1 + 1, min(h, int(bbox_xyxy[3])))

    crop = rgb[y1:y2, x1:x2]
    # Use central 60% of bbox to avoid background border pixels
    ch, cw = crop.shape[:2]
    cy0, cy1 = int(0.2 * ch), max(int(0.2 * ch) + 1, int(0.8 * ch))
    cx0, cx1 = int(0.2 * cw), max(int(0.2 * cw) + 1, int(0.8 * cw))
    center = crop[cy0:cy1, cx0:cx1]

    hsv = cv2.cvtColor(center, cv2.COLOR_RGB2HSV)
    med_h = float(np.median(hsv[:, :, 0]))
    med_s = float(np.median(hsv[:, :, 1]))
    med_v = float(np.median(hsv[:, :, 2]))

    if med_s < 40:
        if med_v < 65:
            return "dark"
        if med_v > 185:
            return "white"
        return "grey"
    if med_h < 10 or med_h >= 165:
        return "red"
    if med_h < 22:
        return "orange"
    if med_h < 35:
        return "yellow"
    if med_h < 82:
        return "green"
    if med_h < 130:
        return "blue"
    return "purple"


def format_distance_phrase(distance_m: float) -> str:
    if not np.isfinite(distance_m) or distance_m <= 0.0:
        return "nearby"
    if distance_m < 0.45:
        return "less than half a metre away"
    if distance_m < 0.75:
        return "about half a metre away"
    if distance_m < 1.25:
        return "about a metre away"
    rounded = round(distance_m * 2.0) / 2.0
    return f"about {rounded:.1f} metres away"


def format_bearing_phrase(bearing: str) -> str:
    return {
        "left": "On my left",
        "right": "On my right",
        "center": "Right ahead of me",
    }.get(bearing, "Ahead of me")


@dataclass(frozen=True)
class RiddleOutput:
    """Two-clue non-naming riddle output with active-vision fallback flag."""

    target_class: str
    clue1: str
    clue2: str
    color_cue: str
    bearing: str
    distance_m: float
    needs_closer_look: bool = False
    leaked_forbidden_term: bool = False


class RiddleGenerator:
    """Deterministic attribute-card + live-cue riddle synthesizer with strict lexical guard."""

    ACTIVE_VISION_FALLBACK = "Not sure yet, let me look closer."

    def __init__(self, cards: Dict[str, AttributeCard] = ATTRIBUTE_CARDS) -> None:
        self.cards = cards

    @staticmethod
    def contains_forbidden_term(text: str, forbidden_terms: Sequence[str]) -> bool:
        low = text.lower()
        for term in forbidden_terms:
            pattern = r"\b" + re.escape(term.lower()) + r"\b"
            if re.search(pattern, low):
                return True
        return False

    def generate(
        self,
        class_name: Optional[str],
        color_cue: str = "coloured",
        bearing: str = "center",
        distance_m: float = 1.0,
        confidence: float = 1.0,
        min_confidence: float = 0.45,
    ) -> RiddleOutput:
        if class_name is None or class_name not in self.cards or confidence < min_confidence:
            return RiddleOutput(
                target_class=class_name or "unknown",
                clue1=self.ACTIVE_VISION_FALLBACK,
                clue2="",
                color_cue=color_cue,
                bearing=bearing,
                distance_m=distance_m,
                needs_closer_look=True,
                leaked_forbidden_term=False,
            )

        card = self.cards[class_name]
        bearing_str = format_bearing_phrase(bearing)
        dist_str = format_distance_phrase(distance_m)
        clue1 = f"{bearing_str}, {dist_str}: a {color_cue} {card.noun_phrase} that {card.clue1_trait}."
        clue2 = f"Second clue: it {card.clue2_trait}."

        leaked = self.contains_forbidden_term(clue1 + " " + clue2, card.forbidden_terms)
        return RiddleOutput(
            target_class=class_name,
            clue1=clue1,
            clue2=clue2,
            color_cue=color_cue,
            bearing=bearing,
            distance_m=distance_m,
            needs_closer_look=False,
            leaked_forbidden_term=leaked,
        )


class ColorBlobDetector:
    """Deterministic simulation detector mapping MuJoCo colored test targets to COCO classes.

    Used strictly for reproducible offline MuJoCo validation without downloading
    external neural weights; physical deployment uses `YOLO11Detector`.
    """

    DEFAULT_COLOR_MAP: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int], str]] = {
        "red_box": ((0, 110, 70), (10, 255, 255), "chair"),
        "green_cyl": ((38, 90, 60), (82, 255, 255), "bottle"),
        "blue_box": ((98, 90, 60), (132, 255, 255), "backpack"),
    }

    def detect(self, rgb: np.ndarray, min_area_px: int = 350) -> List[Detection]:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        dets: List[Detection] = []
        # Focus above floor horizon band slightly or full image excluding extreme bottom edge
        for name, (lo, hi, cls_name) in self.DEFAULT_COLOR_MAP.items():
            mask = cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
            if name == "red_box":
                mask2 = cv2.inRange(hsv, np.array((168, 110, 70)), np.array((180, 255, 255)))
                mask = cv2.bitwise_or(mask, mask2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < min_area_px:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                dets.append(
                    Detection(
                        class_name=cls_name,
                        confidence=min(0.98, 0.70 + float(area) / 20000.0),
                        bbox_xyxy=(float(x), float(y), float(x + w), float(y + h)),
                    )
                )
        return dets


class YOLO11Detector:
    """Ultralytics YOLO11n detector adapter for Colab T4 training and Pi 5 NCNN INT8."""

    COCO_12_CLASSES = tuple(ATTRIBUTE_CARDS.keys())

    def __init__(self, weights_path: str = "yolo11n.pt", imgsz: int = 320, conf: float = 0.35) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "YOLO11Detector requires `ultralytics`. Install with `pip install -e .[ml]`."
            ) from exc
        self.model = YOLO(weights_path)
        self.imgsz = imgsz
        self.conf = conf

    def detect(self, rgb: np.ndarray) -> List[Detection]:
        results = self.model.predict(rgb, imgsz=self.imgsz, conf=self.conf, verbose=False)
        out: List[Detection] = []
        for res in results:
            names = res.names
            for box in res.boxes:
                cls_id = int(box.cls[0])
                cls_name = names[cls_id]
                if cls_name not in ATTRIBUTE_CARDS:
                    continue
                x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                out.append(Detection(class_name=cls_name, confidence=float(box.conf[0]), bbox_xyxy=(x1, y1, x2, y2)))
        return out


def localize_detection(
    det_bbox_xyxy: Tuple[float, float, float, float],
    K: np.ndarray,
    depth_m: Optional[np.ndarray] = None,
    camera_height_m: float = 0.113,
    roll_rad: float = 0.0,
    pitch_rad: float = 0.0,
) -> Tuple[float, str]:
    """Estimate metric distance and bearing from stereo depth median or Eq. (1) homography."""
    x1, y1, x2, y2 = det_bbox_xyxy
    u_c = 0.5 * (x1 + x2)
    v_bot = y2
    proj = project_pixel_to_ground(
        u_px=u_c,
        v_px=v_bot,
        K=K,
        camera_height_m=camera_height_m,
        roll_rad=roll_rad,
        pitch_rad=pitch_rad,
    )
    bearing = proj.bearing_label

    if depth_m is not None:
        h, w = depth_m.shape
        ix1 = max(0, min(w - 1, int(x1 + 0.2 * (x2 - x1))))
        ix2 = max(ix1 + 1, min(w, int(x2 - 0.2 * (x2 - x1))))
        iy1 = max(0, min(h - 1, int(y1 + 0.2 * (y2 - y1))))
        iy2 = max(iy1 + 1, min(h, int(y2 - 0.2 * (y2 - y1))))
        patch = depth_m[iy1:iy2, ix1:ix2]
        vals = patch[np.isfinite(patch)]
        if vals.size >= 20:
            return float(np.median(vals)), bearing

    return proj.distance_m, bearing
