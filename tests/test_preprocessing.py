"""Unit tests for preprocessing.py (runs with or without dlib installed)."""

import numpy as np

from face_auth import config
from face_auth.preprocessing import _nms, normalize_face, preprocess_image


def test_normalize_face_outputs():
    face = np.random.default_rng(0).integers(0, 256, (90, 70, 3), dtype=np.uint8)
    out = normalize_face(face)
    w, h = config.IMAGE_SIZE
    assert out["gray"].shape == (h, w)
    assert out["color"].shape == (h, w, 3)
    assert out["gray_norm"].dtype == np.float32
    assert 0.0 <= out["gray_norm"].min() <= out["gray_norm"].max() <= 1.0


def test_normalize_face_accepts_grayscale():
    out = normalize_face(np.full((50, 50), 128, dtype=np.uint8))
    assert out["color"].ndim == 3


def test_nms_merges_overlapping_boxes():
    boxes = [(10, 10, 100, 100), (12, 12, 98, 98), (300, 300, 50, 50)]
    kept = _nms(boxes, iou_threshold=0.5)
    assert len(kept) == 2
    assert (300, 300, 50, 50) in kept


def test_nms_empty():
    assert _nms([]) == []


def test_blank_image_has_no_face():
    assert preprocess_image(np.zeros((200, 200, 3), dtype=np.uint8)) == []
