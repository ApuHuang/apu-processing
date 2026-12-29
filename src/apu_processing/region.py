"""只處理一小塊（1:1 小預覽），結果要跟整張處理後的同一塊一樣。

直接把一小塊裁出來處理會對不上：很多步驟靠整張的統計（去光曲面、星色、噪聲、星點大小、天空）。
所以每一步都用整張量好的數字，只把「套用」限制在這一塊（四周多算 MARGIN，濾波才不會在邊緣走樣）。

拖滑桿時會跟著變的統計只有兩個，都不用重跑整張：
- 拉伸用的天空與 σ₈：降噪是「原圖 + 強度 × (D − 原圖)」，區塊平均也是線性的，所以留下降噪前與 D 的 8×8 區塊平均
  和天空像素的抽樣，任何強度都能直接混出來量；再跟「上次整張處理量到的」相除，抽樣造成的偏差就抵消
  （同一份縮小的影像也拿來畫整張的快速預覽 overview；拿縮圖從頭處理的話，縮圖的噪聲小，降噪調高時會拉伸過頭）
- 星雲細節的門檻：留下幾百格亮度的抽樣，混出這個強度的影像再量
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from . import color, compose, denoise, detail, stretch
from .progress import CancelCheck, check, never_cancel

if TYPE_CHECKING:
    from .pipeline import ProcessingSettings, Processor

MARGIN = 128          # 四周多算幾 px：降噪最大尺度的半徑是 62 px，縮星的反卷積再往外一點
SKY_SAMPLES = 200_000
PATCH, PATCH_PAD, PATCHES = 64, 8, 400


@dataclass
class RegionResult:
    linear: np.ndarray
    display: np.ndarray
    noise: stretch.StretchNoise


def sample_key(settings: denoise.DenoiseSettings) -> denoise.DenoiseSettings:
    """抽樣跟降噪強度無關，換強度可以重用。"""
    return replace(settings, amount=0.0)


class Samples:
    """整張降噪時留下的抽樣：降噪前與完全降噪後（都是亮度＋兩個色差，單色只有一個平面）。"""

    def __init__(self, before: np.ndarray, after: np.ndarray, models: tuple[denoise.PlaneNoise, ...],
                 factor: int = stretch.NOISE_SCALE):
        """factor：快速預覽的縮小倍率（8 的因數）。"""
        self.models = models
        L = before[0]
        h, w = L.shape
        f = stretch.NOISE_SCALE
        self.factor = factor
        self.small = [np.stack([stretch._block_mean(p, factor) for p in x]) for x in (before, after)]
        self.coarse = [np.stack([stretch._block_mean(p, f // factor) for p in x]) for x in self.small]
        tiles = stretch.sky_tiles(L)
        th, tw = tiles.shape
        mask = np.zeros(L.shape, bool)
        T = stretch.TILE
        mask[:th * T, :tw * T] = np.repeat(np.repeat(tiles, T, 0), T, 1)
        self.coarse_mask = stretch._block_mean(mask.astype(np.float32), f) > 0.999
        index = np.flatnonzero(mask)
        self.index = index[:: max(1, index.size // SKY_SAMPLES)]
        self.pixels = [np.stack([p.ravel()[self.index] for p in x]) for x in (before, after)]
        # 亮度的格子抽樣，拼成一張圖（每格四周留 PATCH_PAD，濾波不會碰到隔壁格）
        ys = np.arange(PATCH_PAD, h - PATCH - PATCH_PAD + 1, PATCH)
        xs = np.arange(PATCH_PAD, w - PATCH - PATCH_PAD + 1, PATCH)
        spots = [(y, x) for y in ys for x in xs]
        spots = [spots[i] for i in np.unique(np.linspace(0, len(spots) - 1, min(PATCHES, len(spots))).astype(int))] \
            if spots else []
        cols = max(1, int(len(spots) ** 0.5))
        spots = spots[:len(spots) // cols * cols]
        n = PATCH + 2 * PATCH_PAD
        self.mosaic = None
        if len(spots) >= 24:
            def tile_up(plane: np.ndarray) -> np.ndarray:
                cells = [plane[y - PATCH_PAD:y + PATCH + PATCH_PAD, x - PATCH_PAD:x + PATCH + PATCH_PAD] for y, x in spots]
                return np.block([cells[i:i + cols] for i in range(0, len(cells), cols)])
            self.mosaic = [tile_up(before[0]), tile_up(after[0])]
        self._cell = n
        self._sharpen: tuple[float, list] | None = None

    def _mix(self, pair: list[np.ndarray], amounts: list[float]) -> np.ndarray:
        a = np.asarray(amounts, np.float32).reshape((-1,) + (1,) * (pair[0].ndim - 1))
        return pair[0] + a * (pair[1] - pair[0])

    def stretch_noise(self, settings: denoise.DenoiseSettings | None, stars_layer: np.ndarray | None) -> stretch.StretchNoise:
        """這個降噪強度（None＝不降噪）下，拉伸要的天空與 σ₈。stars_layer：整張的星點層（分層處理時）。"""
        n = self.coarse[0].shape[0]
        amounts = denoise.mix_amounts(settings, n) if settings is not None else [0.0] * n
        pix = self._mix(self.pixels, amounts)
        coarse = self._mix(self.coarse, amounts)
        if n == 3:
            pix = denoise._from_opponent(pix)
            coarse = denoise._from_opponent(coarse)
        if stars_layer is not None:
            pix = pix + np.stack([p.ravel()[self.index] for p in stars_layer])
            coarse = coarse + np.stack([stretch._block_mean(p, stretch.NOISE_SCALE // self.factor)
                                        for p in self._small_stars(stars_layer)])
        L = coarse.mean(axis=0)
        f = stretch.NOISE_SCALE

        def noise(plane: np.ndarray) -> float:
            return f * max(stretch._pixel_noise(plane, self.coarse_mask), 1e-12)

        sigma = noise(L)
        tint, amount = stretch._faint_signal(coarse, L, stretch.TILE // f, sigma)
        return stretch.StretchNoise(tuple(float(np.median(p)) for p in pix), sigma, tuple(noise(p) for p in coarse),
                                    tint, amount)

    _stars: tuple[int, np.ndarray] | None = None

    def _small_stars(self, layer: np.ndarray) -> np.ndarray:
        hit = self._stars
        if hit is None or hit[0] != id(layer):
            hit = self._stars = (id(layer), np.stack([stretch._block_mean(p, self.factor) for p in layer]))
        return hit[1]

    def small_linear(self, settings: denoise.DenoiseSettings | None, stars_layer: np.ndarray | None) -> np.ndarray:
        """這個降噪強度下，縮小的整張線性影像（單色是 (1, H, W)）。"""
        n = self.small[0].shape[0]
        out = self._mix(self.small, denoise.mix_amounts(settings, n) if settings is not None else [0.0] * n)
        if n == 3:
            out = denoise._from_opponent(out)
        return out if stars_layer is None else out + self._small_stars(stars_layer)

    def sharpen_models(self, amount: float) -> list[tuple[float, float, float]] | None:
        """這個降噪強度下，星雲細節的噪聲模型。"""
        if self.mosaic is None:
            return None
        if self._sharpen is None or self._sharpen[0] != amount:
            L = self.mosaic[0] + np.float32(amount) * (self.mosaic[1] - self.mosaic[0])
            coeffs, _ = denoise.starlet(L, 2)
            level = denoise._atrous(denoise._atrous(L, 0), 1)
            n, p = self._cell, PATCH_PAD

            def inner(x: np.ndarray) -> np.ndarray:
                rows, cols = x.shape[0] // n, x.shape[1] // n
                y = x.reshape(rows, n, cols, n)[:, p:-p, :, p:-p]
                return y.reshape(rows * PATCH, cols * PATCH)

            level = inner(level)
            self._sharpen = (amount, [denoise.noise_model(inner(w), level) for w in coeffs])
        return self._sharpen[1]


def _relative(now: stretch.StretchNoise, then: stretch.StretchNoise, full: stretch.StretchNoise) -> stretch.StretchNoise:
    """抽樣量到的變化（now 對 then）套到整張實際量到的 full 上。"""
    sigma = full.sigma * now.sigma / then.sigma
    return stretch.StretchNoise(
        sky=tuple(f + n - t for f, n, t in zip(full.sky, now.sky, then.sky)),
        sigma=sigma,
        channel_sigma=tuple(f * n / t for f, n, t in zip(full.channel_sigma, now.channel_sigma, then.channel_sigma)),
        faint_color=full.faint_color,
        faint_amount=full.faint_amount * full.sigma / sigma)      # 單位是 σ₈ 的倍數


def run(proc: Processor, settings: ProcessingSettings, box: tuple[int, int, int, int],
        cancel: CancelCheck = never_cancel) -> RegionResult:
    """box：(x0, y0, x1, y1)。整張處理過（track=True）之後，拖滑桿只算這一塊；
    去光、校色的開關改了要重量整張，第一次會比較久。"""
    if proc.source is None:
        raise ValueError("no source")
    H, W = proc.source.shape[-2:]
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3])
    if x0 >= x1 or y0 >= y1:
        raise ValueError("empty region")
    oy, ox = max(0, y0 - MARGIN), max(0, x0 - MARGIN)
    cut = (slice(oy, min(H, y1 + MARGIN)), slice(ox, min(W, x1 + MARGIN)))

    # 去光、校色：整張量好的
    key, x, _ = proc._corrected(settings, cancel)
    check(cancel)
    key = key + (settings.color_enabled,)
    balance = proc._get("color", key)
    if balance is None:
        balance = color.measure_balance(x, by_filter=True) if settings.color_enabled and x.ndim == 3 else False
        proc._put("color", key, balance)
    check(cancel)
    noise, top = proc._color_stats(key, x, balance)
    y = x[(...,) + cut]
    if balance:
        y = color.apply(y, balance, noise, top)

    # 星點層
    layered = settings.detail_enabled and settings.detail.layered
    layers = proc._get("layers", key)
    if layered and layers is None:
        layers, _bg = proc._layers(key, proc._balanced(key, x, balance))
        check(cancel)
    S = layers.stars_layer[(slice(None),) + cut] if layered else None
    bg = y - (S[0] if y.ndim == 2 else S) if layered else y

    # 降噪的抽樣與模型：整張處理時留下的；沒有就補算一次（跟強度無關）
    skey = key + (sample_key(settings.denoise),)
    samples = proc._get("samples", skey)
    if samples is None:
        whole = proc._balanced(key, x, balance)
        if layers is not None:
            whole = whole - (layers.stars_layer[0] if whole.ndim == 2 else layers.stars_layer)
        found: list[Samples] = []
        denoise.reduce(whole, sample_key(settings.denoise), cancel, record=lambda b, a, m: found.append(
            Samples(b, a, m, proc.overview_factor)))
        samples = proc._put("samples", skey, found[0])
        del whole
    check(cancel)
    amount = settings.denoise.amount if settings.denoise_enabled else 0.0
    if amount > 0:
        bg = denoise.reduce(bg, settings.denoise, cancel, samples.models)
    check(cancel)

    # 細節與縮星
    z = bg
    if layered:
        stars = layers.stars
        S = detail.clean_layer(S, stars.noise, settings.detail.clean_stars)
        model = proc._star_model(key, layers, settings.detail)
        if model is not None:
            ratio = detail.shrink_ratio_region(np.maximum(S.mean(axis=0), 0), model, settings.detail, (oy, ox),
                                               _peak(proc, key, layers))
            if ratio is not None:
                S = S * ratio[None]
        S = detail.tighten_layer(S, settings.detail)
        check(cancel)
        bg = detail.sharpen(bg, stars.weight[cut], settings.detail, samples.sharpen_models(amount))
        z = (bg + S[0]) if bg.ndim == 2 else (bg + S).astype(np.float32)
    elif settings.detail_enabled:
        z = detail.process(bg, settings.detail, cancel)

    # 拉伸：天空與 σ₈ 用抽樣推，整張處理過的話以整張量到的為準
    n = _stretch_noise(proc, key, settings, samples, layers)
    inner = (..., slice(y0 - oy, y1 - oy), slice(x0 - ox, x1 - ox))
    shown = stretch.apply(z, settings.stretch, n)
    if settings.palette > 0 and shown.ndim == 3:
        shown = compose.hubble_palette(shown, settings.palette, proc.pixel_scale, _display_sky(n, settings.stretch))
    return RegionResult(z[inner], shown[inner], n)


def _stretch_noise(proc: Processor, key: tuple, settings: ProcessingSettings, samples: Samples,
                   layers: detail.Layers | None) -> stretch.StretchNoise:
    layer = layers.stars_layer if layers is not None else None
    n = samples.stretch_noise(settings.denoise if settings.denoise_enabled else None, layer)
    reference = proc._get("reference", key)
    if reference is not None and sample_key(reference[0].denoise) == sample_key(settings.denoise):
        ref_settings, full = reference
        then = samples.stretch_noise(ref_settings.denoise if ref_settings.denoise_enabled else None, layer)
        n = _relative(n, then, full)
    return n


def overview(proc: Processor, settings: ProcessingSettings) -> tuple[RegionResult, object] | None:
    """整張縮小 proc.overview_factor 倍的預覽，亮度跟整張處理後一樣；回傳 (結果, 校色倍率)。
    只用留下的抽樣；還沒有這個去光、校色設定的抽樣就回傳 None。縮星與星雲細節在縮圖上看不出來，不處理。"""
    key = (proc.revision, settings.background_enabled,
           settings.background if settings.background_enabled else None, settings.color_enabled)
    balance = proc._get("color", key)
    samples = proc._get("samples", key + (sample_key(settings.denoise),))
    if balance is None or samples is None or samples.factor != proc.overview_factor:
        return None
    layers = proc._get("layers", key)
    n = _stretch_noise(proc, key, settings, samples, layers)
    linear = samples.small_linear(settings.denoise if settings.denoise_enabled else None,
                                  layers.stars_layer if layers is not None else None)
    if proc.source.ndim == 2:
        linear = linear[0]
    shown = stretch.apply(linear, settings.stretch, n)
    if settings.palette > 0 and shown.ndim == 3:
        shown = compose.hubble_palette(shown, settings.palette, proc.pixel_scale * samples.factor,
                                       _display_sky(n, settings.stretch))
    return RegionResult(linear, shown, n), balance


def _peak(proc: Processor, key: tuple, layers: detail.Layers) -> float:
    peak = proc._get("star_peak", key)
    return peak if peak is not None else proc._put("star_peak", key, float(layers.stars_layer.mean(axis=0).max()))


def _display_sky(noise: stretch.StretchNoise, settings: stretch.StretchSettings) -> float:
    """拉伸後天空的亮度（三色平均）。"""
    black = stretch.black_points(noise, settings)
    gain = settings.gain()
    values = [stretch.curve(np.array([(s - b) * gain / (noise.sigma if settings.linked else c)], np.float32),
                            settings.background)[0]
              for s, b, c in zip(noise.sky, black, noise.channel_sigma)]
    return float(np.mean(values))
