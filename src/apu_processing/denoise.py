"""降噪：多尺度（starlet）收縮，再跟原圖按比例混合。

依據（tools/analysis/denoise_profile.py，17 組參考成品降噪前後）：
- 像素尺度的噪聲留下約一半、16–32 px 幾乎不動 —— 很像「完全降噪」與原圖各半混合
- 明亮星雲的結構 4 px 以上保留 84–100%；色彩噪聲在 8 px 以下同樣壓一半
所以這裡先做「盡量乾淨但不傷結構」的降噪 D(x)，輸出 = x + amount·(D(x) − x)。
混回一部分原圖會留下自然的細顆粒，D 本身的小瑕疵也減半（v0.9.8 刻意壓大尺度，結果變成斑駁與色塊）。

D(x)：亮度與兩個色差分開做 starlet（B3 樣條 à trous）分解；每個尺度的噪聲 σ_j 在天空量，
亮處噪聲較大（光子噪聲），每個尺度用「區塊亮度 → 係數離散度」擬合 σ² = a + b·亮度 來放大門檻；
係數用非負 garrote 收縮：w·max(0, 1 − (kσ)²/E)，E 是周圍 3×3 的平均能量（shrink="neighbour"），強的結構幾乎不受影響。
色彩噪聲混回的比例可以另外加強（chroma_boost，預設跟亮度一樣）。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import parallel
from .progress import CancelCheck, check, never_cancel

_POOL = ThreadPoolExecutor(max_workers=3)

B3 = np.array([1, 4, 6, 4, 1], np.float32) / 16
SCALES = 5
TILE = 64


@dataclass(frozen=True)
class DenoiseSettings:
    amount: float = 0.5                                  # 0＝不降噪，1＝完全用降噪結果
    # 每個尺度（1、2、4、8、16、32 px）的門檻，以該尺度的噪聲 σ 為單位
    k_luminance: tuple[float, ...] = (3.0, 2.5, 2.0, 1.5, 1.0)
    k_chroma: tuple[float, ...] = (3.5, 3.0, 2.5, 2.0, 1.5)
    # True：噪聲隨亮度增加的比例只在最小尺度量（那裡幾乎全是噪聲），各尺度只在天空量基準；
    # False：每個尺度各自擬合（大尺度在亮處會把結構當噪聲，門檻變高、結構被壓掉）
    shared_shape: bool = True
    # 每個尺度的噪聲基準怎麼來（shared_shape 時）：
    # "octave"（預設）：只量 1、2 px，更大的尺度照白噪聲的規律每放大一倍 × OCTAVE_RATIO（疊圖的噪聲相關只到 1–2 px）。
    #   拆疊實測（5 組）估計／真值 0.98–1.14；淡結構不再被當成噪聲零星砍掉（斑駁的主因）
    # "measured"：每個尺度在天空區塊直接量（0.2.1 以前；淡結構會算進去，8 px 估高 1.4–4.6 倍、16 px 3–15 倍）
    scale_noise: str = "octave"
    # 收縮怎麼決定：
    # "neighbour"（預設）：看係數周圍 NEIGHBOUR_SIZE² 的平均能量，門檻 × NEIGHBOUR_K。孤立的噪聲峰值（周圍都小）去掉，
    #   暗星、淡結構（一整塊都比噪聲大）留下。拆疊實測（降噪 100%）暗星光通量 0.71–0.75 → 0.83–0.86、16–32 px 斑駁變少
    # "coefficient"：每個係數自己跟門檻比（非負 garrote；剛好超過門檻的噪聲留成白點、暗星被砍）
    shrink: str = "neighbour"
    # 兩個色差平面的收縮（同上兩種）。鄰域收縮在色差上會留下成片的彩色雜點（17 組評分天空彩噪 1.06→1.19），色差用逐係數
    chroma_shrink: str = "coefficient"
    # 色彩噪聲的強度＝amount × 這個倍數（最多 1）。拆疊量到 2 倍時 1–8 px 彩噪剩 0.12–0.21（1 倍 0.50），
    # 但 17 組評分的色彩細節 0.97→0.33、色塊 0.30→0.52、亮星黑塊 0.018→0.036（大尺度色彩被抹平、亮星彩色星暈變黑斑）→ 預設 1
    chroma_boost: float = 1.0


NEIGHBOUR_SIZE = 3   # 5×5 會把星點旁邊 2 px 內的噪聲一起留下（星點長毛邊），暗星也少留 4–5%
NEIGHBOUR_K = 0.5


# 2 px 以上每放大一倍，噪聲 × 這個比例（白噪聲的 starlet 是 0.5；拆疊 5 組實測 0.51–0.54）
OCTAVE_RATIO = 0.52
# 量 2 px 噪聲時取天空區塊離散度的這個分位數（中位數會把淡結構算進去：拆疊實測偏高 5–21%，25% 分位 1–14%）
OCTAVE_QUANTILE = 0.25


def _atrous(plane: np.ndarray, j: int) -> np.ndarray:
    """B3 樣條帶洞平滑（先垂直、再水平）：只加 5 個位移後的影像（長卷積核大部分是 0，直接卷積很浪費）。
    分條做、每條用自己的暫存陣列，不配置整張的暫存。邊緣鏡射；影像比核還小時重複邊緣。"""
    step = 2 ** j
    h, w = plane.shape
    reach = 2 * step
    out = np.empty((h, w), np.float32)

    def source_rows(s: slice, shift: int) -> np.ndarray:
        a, b = s.start + shift, s.stop + shift
        if a >= 0 and b <= h:
            return plane[a:b]
        idx = np.arange(a, b)
        if reach < h:
            idx = np.where(idx < 0, -1 - idx, idx)
            idx = np.where(idx >= h, 2 * h - 1 - idx, idx)
        return plane[np.clip(idx, 0, h - 1)]

    def one(s: slice) -> None:
        n = s.stop - s.start
        wide = np.empty((n, w + 2 * reach), np.float32)
        mid = wide[:, reach:reach + w]
        term = np.empty((n, w), np.float32)
        np.multiply(source_rows(s, -reach), B3[0], out=mid)
        for k in range(1, 5):
            mid += np.multiply(source_rows(s, (k - 2) * step), B3[k], out=term)
        if reach < w:
            wide[:, :reach] = mid[:, reach - 1::-1]
            wide[:, reach + w:] = mid[:, :w - reach - 1:-1]
        else:
            wide[:, :reach] = mid[:, :1]
            wide[:, reach + w:] = mid[:, -1:]
        total = out[s]
        np.multiply(wide[:, :w], B3[0], out=total)
        for k in range(1, 5):
            total += np.multiply(wide[:, k * step:k * step + w], B3[k], out=term)

    parallel.strips(one, h, h * w)
    return out


def starlet(plane: np.ndarray, scales: int = SCALES) -> tuple[list[np.ndarray], np.ndarray]:
    coeffs = []
    c = plane
    for j in range(scales):
        smooth = _atrous(c, j)
        coeffs.append(parallel.rows(np.subtract, c, smooth))
        c = smooth
    return coeffs, c


def _opponent(image: np.ndarray) -> np.ndarray:
    def one(x: np.ndarray) -> np.ndarray:
        r, g, b = x
        return np.stack([(r + g + b) / 3, (r - b) / 2, (2 * g - r - b) / 4])
    return parallel.rows(one, image)


def _from_opponent(opp: np.ndarray) -> np.ndarray:
    def one(x: np.ndarray) -> np.ndarray:
        L, c1, c2 = x
        r = L + c1 - 2 * c2 / 3
        b = L - c1 - 2 * c2 / 3
        g = L + 4 * c2 / 3
        return np.stack([r, g, b])
    return parallel.rows(one, opp)


def _tile_stats(values: np.ndarray, level: np.ndarray, tile: int = TILE) -> tuple[np.ndarray, np.ndarray]:
    h, w = values.shape
    th, tw = h // tile, w // tile
    # 每格抽 1/4 的像素（隔點取樣）算中位數，統計上夠用、快 4 倍以上
    v = values[:th * tile:2, :tw * tile:2].reshape(th, tile // 2, tw, tile // 2)
    lv = level[:th * tile:2, :tw * tile:2].reshape(th, tile // 2, tw, tile // 2)
    med = np.median(np.abs(v).transpose(0, 2, 1, 3).reshape(th, tw, -1), axis=2) / 0.6745
    return med.ravel(), np.median(lv.transpose(0, 2, 1, 3).reshape(th, tw, -1), axis=2).ravel()


def noise_model(w1: np.ndarray, level: np.ndarray) -> tuple[float, float, float]:
    """最小尺度係數的離散度 vs 區塊亮度：σ² = a + b·(亮度 − 天空)。回傳 (a, b, 天空)。
    亮的區塊可能有結構，所以每個亮度區間取離散度較低的 25% 分位（純噪聲的區塊）。"""
    sig, lev = _tile_stats(w1, level)
    sky = float(np.quantile(lev, 0.1))
    x = np.maximum(lev - sky, 0)
    bins = np.quantile(x, np.linspace(0, 0.98, 12))
    xs, ys = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (x >= lo) & (x <= hi)
        if sel.sum() >= 8:
            xs.append(float(np.median(x[sel])))
            ys.append(float(np.quantile(sig[sel], 0.25)) ** 2)
    xs, ys = np.array(xs), np.array(ys)
    if xs.size >= 3 and np.ptp(xs) > 0:
        b, a = np.polyfit(xs, ys, 1)
    else:
        a, b = float(np.median(sig) ** 2), 0.0
    a = max(float(a), float(ys.min()) if ys.size else 1e-12, 1e-20)
    return a, max(float(b), 0.0), sky


def sky_noise(w: np.ndarray, level: np.ndarray, sky: float, quantile: float = 0.5) -> float:
    """係數在「天空」區塊（亮度最暗的 1/4）的離散度²：大尺度的噪聲基準只在天空量，亮處的係數混著結構。
    quantile：取各區塊離散度的哪個分位（預設中位數）。"""
    sig, lev = _tile_stats(w, level)
    dark = lev <= np.quantile(lev, 0.25)
    return max(float(np.quantile(sig[dark], quantile)) ** 2, 1e-20)


def scale_noise(coeffs: list[np.ndarray], level: np.ndarray, a0: float, sky: float, mode: str) -> list[float]:
    """每個尺度天空的噪聲 σ_j（不含亮度造成的放大）。"""
    if mode != "octave":
        return [float(np.sqrt(a0))] + [float(np.sqrt(sky_noise(w, level, sky))) for w in coeffs[1:]]
    out = [float(np.sqrt(a0))]
    if len(coeffs) > 1:
        s1 = float(np.sqrt(sky_noise(coeffs[1], level, sky, OCTAVE_QUANTILE)))
        for j, w in enumerate(coeffs[1:], start=1):
            # 推出來的值不超過直接量到的（直接量的只會因為淡結構偏高）
            measured = float(np.sqrt(sky_noise(w, level, sky))) if j > 1 else s1
            out.append(min(s1 * OCTAVE_RATIO ** (j - 1), measured))
    return out


@dataclass(frozen=True)
class PlaneNoise:
    """一個平面（亮度或色差）整張量到的噪聲模型。只處理一小塊時傳進來，門檻才跟整張一樣。"""
    a0: float
    b0: float
    sky: float
    base: tuple[float, ...] | None      # 各尺度的天空噪聲（shared_shape 時）


def _shrink(w: np.ndarray, thr: np.ndarray | float) -> np.ndarray:
    def one(w: np.ndarray, thr: np.ndarray | float = thr) -> np.ndarray:
        return w * np.maximum(0.0, 1.0 - (thr * thr) / np.maximum(w * w, 1e-30))
    return parallel.rows(one, w, thr) if isinstance(thr, np.ndarray) and thr.ndim == 2 else one(w)


def _shrink_neighbour(w: np.ndarray, thr: np.ndarray | float, size: int = NEIGHBOUR_SIZE) -> np.ndarray:
    """跟 _shrink 一樣的收縮形狀，但拿來跟門檻比的是周圍 size×size 的平均能量。"""
    energy = parallel.uniform(parallel.rows(np.square, w), size)
    if not isinstance(thr, np.ndarray):
        thr = np.full((1, 1), thr, np.float32)
    thr = np.broadcast_to(thr, w.shape)
    return parallel.rows(lambda w, e, t: w * np.maximum(0.0, 1.0 - (t * t) / np.maximum(e, 1e-30)), w, energy, thr)


def clean(image: np.ndarray, settings: DenoiseSettings = DenoiseSettings(),
          cancel: CancelCheck = never_cancel) -> np.ndarray:
    """D(x)：盡量乾淨、不傷結構的降噪結果（還沒混回原圖）。"""
    _, out = _clean_planes(image, settings, cancel)
    return out[0] if image.ndim == 2 else _from_opponent(out)


def _clean_planes(image: np.ndarray, settings: DenoiseSettings, cancel: CancelCheck,
                  models: Sequence[PlaneNoise] | None = None,
                  measured: dict[int, PlaneNoise] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """回傳 (輸入, 降噪後)，都是亮度＋兩個色差（單色只有一個平面）。
    models：整張量好的噪聲模型（沒給就在這張量）；measured：量到的模型放進這裡。"""
    mono = image.ndim == 2
    planes = image[None] if mono else _opponent(image)
    L = planes[0]
    level = _atrous(_atrous(L, 0), 1)  # 局部亮度（約 3 px 平滑）
    def one(p: int) -> np.ndarray:
        neighbour = (settings.shrink if p == 0 else settings.chroma_shrink) == "neighbour"
        ks = settings.k_luminance if p == 0 else settings.k_chroma
        coeffs, residual = starlet(planes[p], len(ks))
        acc = residual
        if models is not None:
            m = models[p]
        else:
            a0, b0, sky = noise_model(coeffs[0], level)
            m = PlaneNoise(a0, b0, sky, tuple(scale_noise(coeffs, level, a0, sky, settings.scale_noise))
                           if settings.shared_shape else None)
        if measured is not None:
            measured[p] = m
        a0, b0, sky, base = m.a0, m.b0, m.sky, m.base
        shape = parallel.rows(lambda v: np.sqrt(1 + (b0 / a0) * np.maximum(v - sky, 0)), level)
        for j, w in enumerate(coeffs):
            # 1、2 px 直接量（疊圖的噪聲有空間相關，不能用白噪聲的比例從 1 px 換算）
            if settings.shared_shape:
                local = parallel.rows(lambda v, s=np.float32(base[j]): s * v, shape)
            else:
                a, b, sky_j = noise_model(w, level)
                local = np.sqrt(a + b * np.maximum(level - sky_j, 0)).astype(np.float32)
            k = NEIGHBOUR_K * ks[j] if neighbour else ks[j]
            thr = parallel.rows(lambda v, k=k: k * v, local)
            acc = parallel.rows(np.add, acc, (_shrink_neighbour if neighbour else _shrink)(w, thr))
            check(cancel)
        return acc

    out = np.stack(list(_POOL.map(one, range(planes.shape[0]))))
    return planes, out


def mix_amounts(settings: DenoiseSettings, planes: int) -> list[float]:
    """每個平面混回的比例：亮度 amount，色差 amount × chroma_boost（最多 1）。"""
    a = max(0.0, settings.amount)
    return [a] + [min(1.0, a * settings.chroma_boost)] * (planes - 1)


def reduce(image: np.ndarray, settings: DenoiseSettings = DenoiseSettings(),
           cancel: CancelCheck = never_cancel, models: Sequence[PlaneNoise] | None = None,
           record: Callable[[np.ndarray, np.ndarray, tuple[PlaneNoise, ...]], None] | None = None) -> np.ndarray:
    """輸出 = 原圖 + 強度 × (D − 原圖)；亮度用 amount，色差用 amount × chroma_boost（最多 1）。
    models：整張量好的噪聲模型（只處理一小塊時用）。record(降噪前, D, 模型)：混合前呼叫一次，讓呼叫端留抽樣。"""
    if settings.amount <= 0 and record is None:
        return image
    measured: dict[int, PlaneNoise] = {}
    before, after = _clean_planes(image, settings, cancel, models, measured)
    if record is not None:
        record(before, after, tuple(measured[p] for p in range(before.shape[0])))
    if settings.amount <= 0:
        return image
    for p, a in enumerate(mix_amounts(settings, before.shape[0])):
        after[p] = parallel.rows(lambda x, y, a=np.float32(a): x + a * (y - x), before[p], after[p])
    out = after[0] if image.ndim == 2 else _from_opponent(after)
    return out.astype(np.float32, copy=False)
