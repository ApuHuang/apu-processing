"""校色：不靠星表，用「很多顆星的平均顏色」白平衡。

17 組參考成品用星表校色後，星點光通量比的中位數 R/G 1.07、B/G 1.00（每張差約 ±0.1，tools/analysis/star_color.py）。
所以量出影像裡星點的平均顏色，求三色倍率把它對到這個值，就近似用星表校色的結果。倍率只乘在天空以上的訊號，天空不動。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import parallel
from .stretch import StretchNoise, measure

TARGET_RG = 1.07
TARGET_BG = 1.00

# 寬頻（沒有窄帶濾鏡）的星色目標：1.07／1.00 是混合樣本，雙峰窄帶佔多數；寬頻參考校色後 B/G 是 0.72～0.82，
# 照 1.00 校會偏藍（tools/analysis/filter_class.py，17 組）。R/G 分類後沒有比較準，不分。
BROADBAND_BG = 0.756
BROADBAND_ANGLE = (57.0, 62.0)     # 星色直線的方向：以下是寬頻，以上照舊，中間漸變（實拍寬頻 46～60°、雙峰窄帶 84～94°）
LOCUS_SNR = 50.0                   # 量方向只用夠亮的星
LOCUS_MIN_STARS = 200
LOCUS_MIN_ANGLE = 35.0             # 比這更平的不是恆星排成的線（星系盤面）
LOCUS_MAX_WIDTH = 0.42             # 線的寬 ÷ 長：星排不成一條線（星系、窄帶合成）就不判斷；用比例，縮圖預覽也適用


@dataclass(frozen=True)
class ColorBalance:
    gains: tuple[float, float, float]
    star_count: int
    star_ratios: tuple[float, float]   # 校正前量到的 R/G、B/G


@dataclass(frozen=True)
class StarTable:
    """量星色用的星點：每顆星三色的光通量（8 px 以下的結構在星點範圍內加總），依綠色光通量由亮到暗。"""
    flux: np.ndarray        # (N, 3)
    snr: np.ndarray         # (N,)：亮度光通量 ÷（像素噪聲 × √面積）
    count: int              # 通過篩選的星數（flux 只留最亮的 max_stars 顆）


def star_labels(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """找星點範圍：亮度 8 px 以下的結構超過 8σ 的連通區域。回傳 (標籤圖, 標籤編號, 可用的, 像素噪聲, 面積)；
    可用＝面積 4–400 px、沒飽和（光通量是否為正另外看）。"""
    from .denoise import starlet

    L = parallel.mean0(image)
    Lt = parallel.rows(np.subtract, L, starlet(L, 3)[1])           # 8 px 以下的結構（比形態學 opening 快很多）
    sig = 1.4826 * float(np.median(np.abs(Lt - np.median(Lt))))
    lab, n = ndimage.label(Lt > 8 * max(sig, 1e-12))
    idx = np.arange(1, n + 1)
    if n == 0:
        return lab, idx, np.zeros(0, bool), sig, np.zeros(0)
    area = ndimage.sum_labels(np.ones_like(L), lab, idx)
    peak = np.zeros(n + 1, np.float32)
    on = lab > 0
    np.maximum.at(peak, lab[on], L[on])      # 只看星點範圍內的像素（ndimage.maximum 會排序整張圖）
    peak = peak[1:]
    sat = float(np.quantile(L[:: max(1, L.shape[0] // 1024), :: max(1, L.shape[1] // 1024)], 0.9995))
    return lab, idx, (area >= 4) & (area <= 400) & (peak < sat), sig, area


def label_fluxes(image: np.ndarray, lab: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """每個標籤三色的光通量（8 px 以下的結構加總），(n, 3)。"""
    from .denoise import starlet

    tops = [parallel.rows(np.subtract, c, starlet(c, 3)[1]) for c in image]
    return np.stack(parallel.each(lambda t: ndimage.sum_labels(t, lab, idx), tops), axis=1)


def star_table(image: np.ndarray, max_stars: int = 3000) -> StarTable:
    lab, idx, ok, sig, area = star_labels(image)
    if not len(idx):
        return StarTable(np.zeros((0, 3)), np.zeros(0), 0)
    flux = label_fluxes(image, lab, idx)
    ok &= (flux > 0).all(axis=1)
    f = flux[ok]
    order = np.argsort(-f[:, 1])[:max_stars]
    snr = f.mean(axis=1) / (max(sig, 1e-12) * np.sqrt(area[ok]))
    return StarTable(f[order], snr[order], int(ok.sum()))


def star_colors(image: np.ndarray, max_stars: int = 3000) -> tuple[float, float, int]:
    """星點的 R/G、B/G 光通量比（中位數）。星點＝8 px 以下的結構超過 8σ、面積 4–400 px、沒飽和。"""
    return _median_colors(star_table(image, max_stars))


def _median_colors(t: StarTable) -> tuple[float, float, int]:
    if t.count < 20:
        return float("nan"), float("nan"), t.count
    return float(np.median(t.flux[:, 0] / t.flux[:, 1])), float(np.median(t.flux[:, 2] / t.flux[:, 1])), t.count


def locus_angle(flux: np.ndarray, clip: float = 3.0, iters: int = 5) -> tuple[float, float, int]:
    """恆星在 (B−G, G−R)（星等）圖上排成的直線方向（度，往紅的方向）。三色倍率只會平移這條線、不會轉它，
    方向由濾鏡的通帶決定：可以拿來認寬頻／三峰／雙峰。總最小平方（垂直距離）＋ 3σ 剔除雙星與離群點。
    回傳 (角度, 垂直殘差的 robust σ, 用到的星數)；星不夠回傳 nan。"""
    f = np.asarray(flux, float)
    if len(f) < 10:
        return float("nan"), float("nan"), len(f)
    pts = np.column_stack([-2.5 * np.log10(f[:, 2] / f[:, 1]), -2.5 * np.log10(f[:, 1] / f[:, 0])])
    keep = np.isfinite(pts).all(axis=1)

    def solve(sel):
        c = np.median(pts[sel], axis=0)
        d = np.linalg.svd(pts[sel] - c, full_matrices=False)[2][0]
        d = d if d.sum() > 0 else -d
        return c, d, np.array([-d[1], d[0]])

    if keep.sum() < 10:
        return float("nan"), float("nan"), int(keep.sum())
    c, d, n = solve(keep)
    s = float("nan")
    for _ in range(iters):
        r = (pts - c) @ n
        mid = np.median(r[keep])
        s = 1.4826 * float(np.median(np.abs(r[keep] - mid)))
        new = np.isfinite(pts).all(axis=1) & (np.abs(r - mid) < clip * max(s, 1e-4))
        if new.sum() < 10 or (new == keep).all():
            break
        keep = new
        c, d, n = solve(keep)
    return float(np.degrees(np.arctan2(d[1], d[0]))), s, int(keep.sum())


def target_bg(table: StarTable) -> float:
    """星色直線的方向像寬頻時用寬頻的 B/G 目標；星太少、排不成一條線就照舊。"""
    flux = table.flux[table.snr >= LOCUS_SNR]
    angle, scatter, n = locus_angle(flux)
    if n < LOCUS_MIN_STARS or not angle >= LOCUS_MIN_ANGLE:
        return TARGET_BG
    a = np.radians(angle)
    along = -2.5 * (np.cos(a) * np.log10(flux[:, 2] / flux[:, 1]) + np.sin(a) * np.log10(flux[:, 1] / flux[:, 0]))
    length = 1.4826 * float(np.median(np.abs(along - np.median(along))))
    if scatter > LOCUS_MAX_WIDTH * length:
        return TARGET_BG
    return float(np.interp(angle, BROADBAND_ANGLE, (BROADBAND_BG, TARGET_BG)))


def measure_balance(image: np.ndarray, by_filter: bool = False) -> ColorBalance:
    """by_filter：從星色認出寬頻時換目標色（處理流程用）；預設不分，行為跟以前相同（公開介面）。"""
    if image.ndim == 2:
        return ColorBalance((1.0, 1.0, 1.0), 0, (1.0, 1.0))
    table = star_table(image)
    r, b, n = _median_colors(table)
    if not (np.isfinite(r) and np.isfinite(b)) or r <= 0 or b <= 0:
        return ColorBalance((1.0, 1.0, 1.0), n, (r, b))
    g = np.array([TARGET_RG / r, 1.0, (target_bg(table) if by_filter else TARGET_BG) / b])
    g /= g.mean()
    return ColorBalance(tuple(float(x) for x in g), n, (r, b))


def saturation_level(image: np.ndarray) -> float:
    """整張的上限；接近上限的像素太多（不是只有星核）或沒有時回傳 0＝不把飽和處改回中性。"""
    top = float(image.max())
    if top <= 0:
        return 0.0
    near = image.max(axis=0) >= 0.97 * top
    return top if near.mean() < 0.01 and near.any() else 0.0


def apply(image: np.ndarray, balance: ColorBalance, noise: StretchNoise | None = None,
          top: float | None = None) -> np.ndarray:
    """(x − 天空)·倍率 + 天空。

    原始檔裡已經飽和的星核（三色都頂到上限）乘上不同倍率會變色（例如紅 ×0.67、藍 ×1.56 → 青色星核），
    所以飽和的地方改回中性：三色都用倍率後的最大值，邊緣平滑過渡。
    只處理一小塊時，noise 與 top（saturation_level）傳整張量到的。
    """
    if image.ndim == 2:
        return image
    noise = noise or measure(image)
    sky = np.asarray(noise.sky, np.float32)[:, None, None]
    gains = np.asarray(balance.gains, np.float32)[:, None, None]
    out = parallel.rows(lambda x: (x - sky) * gains + sky, image)
    top = saturation_level(image) if top is None else top
    near = image.max(axis=0) >= 0.97 * top if top > 0 else None
    if near is not None and near.any():
        soft = parallel.gaussian(ndimage.binary_dilation(near, iterations=2).astype(np.float32), 1.5)
        out = parallel.rows(lambda x, s: x + s * (x.max(axis=0, keepdims=True) - x), out, soft[None])
    return out
