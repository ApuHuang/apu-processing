"""只處理一小塊（1:1 小預覽）要跟整張處理後的同一塊一樣。"""

from dataclasses import replace

import numpy as np
import pytest

from apu_processing import pipeline
from apu_processing.progress import Cancelled

from .test_engine import _add_star, _noise

H, W = 1000, 1300


@pytest.fixture(scope="module")
def image():
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    nebula = 0.01 * np.exp(-((yy - 420) ** 2 + (xx - 600) ** 2) / (2 * 160 ** 2))
    img = np.stack([0.02 + 0.004 * xx / W + g * nebula + _noise((H, W), 2e-4, 20 + c)
                    for c, g in enumerate((1.0, 0.5, 0.4))]).astype(np.float32)
    rng = np.random.default_rng(8)
    for _ in range(150):
        _add_star(img, rng.uniform(20, H - 20), rng.uniform(20, W - 20), rng.uniform(0.01, 0.4), 3.0)
    return img


def _change(s, denoise=0.5, stars=0.5, sharpen=0.5, stretch=0.5, **kw):
    return replace(s, denoise=replace(s.denoise, amount=denoise),
                   detail=replace(s.detail, star_reduction=stars, sharpen=sharpen),
                   stretch=replace(s.stretch, strength=stretch), **kw)


BOXES = ((480, 300, 700, 500), (0, 0, 200, 180), (W - 210, H - 190, W, H))


def test_region_matches_the_whole_image(image):
    base = pipeline.ProcessingSettings()
    proc = pipeline.Processor(track=True)
    proc.set_source(image)
    proc.run(base)
    changes = [base, _change(base, denoise=1.0, sharpen=1.0), _change(base, denoise=0.1, stars=1.0, stretch=0.7),
               _change(base, denoise_enabled=False), _change(base, detail_enabled=False), _change(base, palette=1.0)]
    small = [[proc.run_region(s, b) for b in BOXES] for s in changes]     # 都只靠第一次整張留下的抽樣
    for s, regions in zip(changes, small):
        full = pipeline.process(image, s)
        for r, (x0, y0, x1, y1) in zip(regions, BOXES):
            assert r.display.shape == (3, y1 - y0, x1 - x0)
            d = np.abs(r.display - full.display[:, y0:y1, x0:x1])
            assert d.mean() < 0.006 and np.quantile(d, 0.99) < 0.03, (s, d.mean())


def test_overview_has_the_brightness_of_the_full_result(image):
    """整張快速預覽：降噪調高時亮度也要跟完整結果一樣（拿縮圖從頭處理會拉伸過頭）。"""
    base = pipeline.ProcessingSettings()
    proc = pipeline.Processor(track=True)
    proc.overview_factor = 4
    proc.set_source(image)
    assert proc.overview(base) is None                        # 還沒處理過
    proc.run(base)
    for s in (base, _change(base, denoise=1.0), _change(base, denoise_enabled=False), _change(base, stretch=0.8)):
        small = proc.overview(s)
        full = pipeline.process(image, s).display
        want = full.reshape(3, H // 4, 4, W // 4, 4).mean(axis=(2, 4))
        assert small.display.shape == want.shape
        assert abs(np.median(small.display - want)) < 0.012 and np.abs(small.display - want).mean() < 0.02
    assert proc.overview(replace(base, background_enabled=False)) is None


def test_region_works_without_a_previous_full_run(image):
    """沒有整張結果可以參考（例如剛關掉去光）：自己補量，一樣對得上。"""
    s = replace(pipeline.ProcessingSettings(), background_enabled=False)
    proc = pipeline.Processor()
    proc.set_source(image)
    x0, y0, x1, y1 = BOXES[0]
    r = proc.run_region(s, BOXES[0])
    full = proc.run(s)
    assert full.computed == ("denoise", "detail", "stretch")             # 去光、校色沿用小塊算過的
    assert np.abs(r.display - full.display[:, y0:y1, x0:x1]).mean() < 0.008


def test_tracking_does_not_change_the_result_and_mono_works(image):
    s = pipeline.ProcessingSettings()
    proc = pipeline.Processor(track=True)
    proc.set_source(image[0])
    full = proc.run(s)
    assert np.array_equal(full.display, pipeline.process(image[0], s).display)
    r = proc.run_region(s, BOXES[0])
    x0, y0, x1, y1 = BOXES[0]
    assert np.abs(r.display - full.display[y0:y1, x0:x1]).mean() < 0.006


def test_region_can_be_cancelled(image):
    proc = pipeline.Processor()
    proc.set_source(image)
    with pytest.raises(Cancelled):
        proc.run_region(pipeline.ProcessingSettings(), BOXES[0], lambda: True)
