"""分條平行的結果要跟一次算整張逐位元相同。"""
import numpy as np
import pytest
from scipy import ndimage

from apu_processing import denoise, detail, parallel


@pytest.fixture
def image():
    return np.random.default_rng(3).normal(1.0, 0.1, (301, 407)).astype(np.float32)


@pytest.fixture
def small_chunks(monkeypatch):
    monkeypatch.setattr(parallel, "CHUNK", 5000)
    monkeypatch.setattr(parallel.strips, "__defaults__", (5000,))
    monkeypatch.setattr(detail, "RL_CHUNK", 20_000)


def test_filters_match_whole_image(image, small_chunks):
    assert np.array_equal(parallel.gaussian(image, 2.3, truncate=3.0), ndimage.gaussian_filter(image, 2.3, truncate=3.0))
    assert np.array_equal(parallel.uniform(image, 3), ndimage.uniform_filter(image, size=3))
    assert np.array_equal(parallel.median3(image), ndimage.median_filter(image, size=3))
    tiles = image[:256, :384].reshape(4, 64, 6, 64)
    assert np.array_equal(parallel.tile_medians(image, 64), np.median(tiles, axis=(1, 3)))


@pytest.mark.parametrize("shape", [(301, 407), (20, 407), (301, 20)])
@pytest.mark.parametrize("j", [0, 2, 4])
def test_atrous_matches_padded_sum(image, small_chunks, shape, j):
    x = image[:shape[0], :shape[1]]
    step = 2 ** j
    expected = x
    for axis in (0, 1):
        n = x.shape[axis]
        pad = [(0, 0), (0, 0)]
        pad[axis] = (2 * step, 2 * step)
        p = np.pad(expected, pad, mode="symmetric" if 2 * step < n else "edge")
        expected = sum((np.take(p, range(k * step, k * step + n), axis) * wt for k, wt in enumerate(denoise.B3)),
                       np.zeros(x.shape, np.float32))
    assert np.array_equal(denoise._atrous(x, j), expected)


def test_deconvolution_does_not_depend_on_strips(image, monkeypatch):
    layer = np.maximum(image - 1.0, 0)
    passes = detail.gaussian_kernels(np.array([[2.0, 0.5], [0.5, 1.5]]))
    monkeypatch.setattr(detail, "RL_CHUNK", 10 ** 9)
    whole = detail._richardson_lucy(layer, passes, 5, np.float32(1e-7))
    monkeypatch.setattr(detail, "RL_CHUNK", 20_000)
    assert np.array_equal(detail._richardson_lucy(layer, passes, 5, np.float32(1e-7)), whole)


def test_errors_and_nested_calls(small_chunks):
    def boom(_s):
        raise ValueError("x")
    with pytest.raises(ValueError):
        parallel.strips(boom, 400, 400 * 400)
    seen = []
    parallel.strips(lambda s: parallel.strips(seen.append, 100, 10 ** 6), 400, 400 * 400)
    assert seen and all(s == slice(0, 100) for s in seen)


def _clipped_star(size: int = 61) -> np.ndarray:
    """曝光過度的星：平頂、邊緣陡，外面有淡淡的星暈。"""
    yy, xx = np.indices((size, size)) - size // 2
    r2 = (yy ** 2 + xx ** 2).astype(np.float32)
    return np.minimum(4 * np.exp(-r2 / 8), 1.0) + 0.03 * np.exp(-r2 / 60)


def test_clipped_star_gets_no_dark_ring():
    star = _clipped_star().astype(np.float32)
    kernels = detail.gaussian_kernels(np.eye(2) * 1.6 ** 2)
    u = detail._richardson_lucy(star, kernels, 15, np.float32(1e-7))
    row = lambda a: a[30, 34:48]                 # 星核（半徑約 3.3 px）外面
    rebound = lambda a: float((np.maximum.accumulate(row(a)[::-1])[::-1] - row(a)).max())
    filled = detail._fill_rings(u, star, 1e-4, 0.8)
    assert rebound(u) > 0.005                    # 只有反卷積：核心外有暗環
    assert rebound(filled) < 0.2 * rebound(u)
    assert (filled >= u).all()
    # 暗星（跟噪聲差不多）不墊
    np.testing.assert_array_equal(detail._fill_rings(u, star, 0.1, 0.8), u)


def test_fill_rings_does_not_depend_on_strips(image, monkeypatch):
    star = np.abs(image)
    u = star * 0.5
    whole = detail._fill_rings(u, star, 1e-4, 0.8)
    monkeypatch.setattr(parallel, "CHUNK", 1)
    monkeypatch.setattr(parallel.strips, "__defaults__", (2000,))
    np.testing.assert_array_equal(detail._fill_rings(u, star, 1e-4, 0.8), whole)
