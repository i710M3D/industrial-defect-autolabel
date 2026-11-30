import numpy as np
import pytest

from defect_autolabel import metrics as M


def test_iou_dice_basic():
    a = np.zeros((10, 10), bool)
    b = np.zeros((10, 10), bool)
    a[:, :5] = True  # 50 px
    b[:, :] = True  # 100 px
    assert M.iou(a, b) == pytest.approx(0.5)
    assert M.dice(a, b) == pytest.approx(2 * 50 / 150)
    assert M.iou(a, a) == 1.0 and M.dice(a, a) == 1.0
    empty = np.zeros((10, 10), bool)
    assert M.iou(empty, empty) == 1.0  # both empty = perfect
    assert M.dice(a, empty) == 0.0


def test_image_auroc_and_f1_threshold():
    labels = [0, 0, 0, 1, 1, 1]
    scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    assert M.image_auroc(labels, scores) == 1.0
    t, f1 = M.best_f1_threshold(labels, scores)
    assert 0.3 < t <= 0.7 and f1 == 1.0


def test_dice_threshold_finds_separating_value():
    heat = np.zeros((20, 20), np.float32)
    heat[5:10, 5:10] = 1.0
    gt = heat > 0.5
    t, d = M.best_dice_threshold([heat], [gt])
    assert d == pytest.approx(1.0) and 0 < t <= 1.0


def test_pixel_auroc_and_pro_perfect_map():
    gts = np.zeros((2, 32, 32), bool)
    gts[0, 8:16, 8:16] = True
    heat = gts.astype(np.float32) + 0.01 * np.random.default_rng(0).random(gts.shape)
    assert M.pixel_auroc(gts, heat) == pytest.approx(1.0)
    assert M.pro_score(gts, heat) == pytest.approx(1.0, abs=0.02)


def test_binary_stats():
    s = M.binary_stats([1, 1, 0, 0], [1, 0, 0, 1])
    assert (s["tp"], s["fn"], s["tn"], s["fp"]) == (1, 1, 1, 1)
    assert s["f1"] == pytest.approx(0.5)
