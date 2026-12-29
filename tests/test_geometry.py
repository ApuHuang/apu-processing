import itertools

import numpy as np

from apu_processing import geometry
from apu_processing.geometry import Geometry


def test_flips_and_rotation():
    img = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    assert geometry.rotate(img, 1).shape == (2, 4, 3)
    assert np.array_equal(geometry.rotate(geometry.rotate(img, 1), 3), img)
    assert np.array_equal(geometry.flip_horizontal(geometry.flip_horizontal(img)), img)
    assert np.array_equal(geometry.flip_vertical(img)[:, 0], img[:, -1])


def test_displayed_box_maps_back_to_source():
    rng = np.random.default_rng(1)
    src = rng.random((3, 40, 60)).astype(np.float32)
    for crop, turns, fh, fv in itertools.product((None, (5, 3, 50, 37)), range(4), (False, True), (False, True)):
        g = Geometry(crop, turns, fh, fv)
        shown = geometry.apply(src, g)
        h, w = shown.shape[1:]
        box = (2, 3, w - 4, h - 5)
        expected = shown[:, box[1]:box[3], box[0]:box[2]]
        back = geometry.displayed_box_to_source(box, g, (60, 40))
        again = geometry.apply(src, Geometry(back, turns, fh, fv))
        assert np.array_equal(again, expected), (crop, turns, fh, fv)


def test_source_box_maps_to_displayed_and_back():
    """建議裁切框（原始檔座標）畫到畫面上，再換回原始檔座標要一模一樣。"""
    for crop, turns, fh, fv in itertools.product((None, (5, 3, 50, 37)), range(4), (False, True), (False, True)):
        g = Geometry(crop, turns, fh, fv)
        box = (8, 6, 44, 30)
        shown = geometry.source_box_to_displayed(box, g, (60, 40))
        assert geometry.displayed_box_to_source(shown, g, (60, 40)) == box, (crop, turns, fh, fv)
    # 跟目前的裁切沒有交集
    assert geometry.source_box_to_displayed((52, 0, 60, 40), Geometry((5, 3, 50, 37)), (60, 40)) is None


def test_displayed_pixel_maps_back_to_the_source_pixel():
    """每種裁切、旋轉、翻轉的組合，畫面上的像素都要對回原始檔的同一個像素。"""
    h, w = 60, 90
    src = np.arange(h * w, dtype=np.float32).reshape(h, w)
    for crop, turns, fh, fv in itertools.product((None, (10, 5, 70, 45)), range(4), (False, True), (False, True)):
        g = Geometry(crop=crop, quarter_turns=turns, flip_h=fh, flip_v=fv)
        shown = geometry.apply(src, g)
        for x, y in ((0, 0), (3, 7), (shown.shape[1] - 1, shown.shape[0] - 1)):
            sx, sy = geometry.displayed_pixel_to_source(x, y, g, (w, h))
            assert src[sy, sx] == shown[y, x]
