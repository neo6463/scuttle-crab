"""Tests for Riddle Mode (12-class zero-leakage & tracker) and Ground Sense terrain CV."""

import numpy as np

from scuttle.simulation.env import ScuttleSimEnv
from scuttle.vision.riddle import (
    ATTRIBUTE_CARDS,
    Detection,
    GreedyIoUTracker,
    RiddleGenerator,
)
from scuttle.vision.terrain import (
    GroundSenseMonitor,
    HSVLBPTerrainClassifier,
    SEEN_TERRAINS,
    extract_ground_patch,
)


def test_all_12_riddle_classes_zero_name_leakage():
    gen = RiddleGenerator()
    assert len(ATTRIBUTE_CARDS) == 12
    for cls_name in ATTRIBUTE_CARDS:
        out = gen.generate(cls_name, color_cue="brown", bearing="left", distance_m=0.95, confidence=0.90)
        assert not out.needs_closer_look
        assert not out.leaked_forbidden_term, f"Forbidden term leaked for {cls_name}: {out.clue1} {out.clue2}"
        assert out.clue1 and out.clue2

    # Low-confidence active-vision fallback
    fb = gen.generate("cat", confidence=0.20)
    assert fb.needs_closer_look
    assert fb.clue1 == RiddleGenerator.ACTIVE_VISION_FALLBACK


def test_greedy_iou_tracker_suppresses_flicker():
    trk = GreedyIoUTracker(iou_threshold=0.3, max_age=5)
    # 1-frame false alarm should NOT confirm
    tracks = trk.update([Detection("cat", 0.85, (100, 100, 200, 200))])
    assert tracks[0].confirmed_class is None

    # 4 more frames with majority class "chair" (1 misread "bench") -> confirmed "chair"
    for cls in ("chair", "chair", "chair", "bench"):
        tracks = trk.update([Detection(cls, 0.85, (102, 101, 202, 201))])
    assert tracks[0].confirmed_class == "chair"


def test_hsv_lbp_ground_sense_on_mujoco_patches():
    train_p, train_y = [], []
    test_p, test_y = [], []
    rng = np.random.default_rng(7)
    for terr in SEEN_TERRAINS:
        env = ScuttleSimEnv(scene=terr)
        try:
            # 10 train frames per class, as in experiments/run_perception_pipeline.py. With only 4,
            # the ridge-softmax baseline sits at normalized entropy ~0.85 on correct sand frames,
            # so the GroundSenseMonitor gate below flipped with GL-backend rounding (EGL vs WGL).
            for i in range(12):
                env.data.qpos[0] = rng.uniform(-0.6, 0.6)
                env.data.qpos[1] = rng.uniform(-0.6, 0.6)
                env._mj.mj_forward(env.model, env.data)
                rgb = env.render_camera("cam_left", width=320, height=240, depth=False)
                patch = extract_ground_patch(rgb)
                if i < 10:
                    train_p.append(patch)
                    train_y.append(terr)
                else:
                    test_p.append(patch)
                    test_y.append(terr)
        finally:
            env.close()

    clf = HSVLBPTerrainClassifier().fit(train_p, train_y)
    acc = np.mean([clf.predict(p)[0] == y for p, y in zip(test_p, test_y)])
    assert acc >= 0.80, f"Expected >= 80% terrain accuracy on simulated patches, got {acc:.2f}"

    mon = GroundSenseMonitor(clf, window_frames=3)
    env = ScuttleSimEnv(scene="sand")
    try:
        rgb = env.render_camera("cam_left", width=320, height=240, depth=False)
        for _ in range(3):
            pred = mon.process_frame(rgb)
        assert pred.smoothed_label == "sand"
        assert pred.recommended_gait == "wave"
    finally:
        env.close()
