"""分條平行：把整張影像的運算切成幾條橫帶（或直帶）同時算。numpy、scipy 計算時會放開 GIL，用執行緒就夠。

只拿來切「每個輸出像素各算各的」的運算，結果跟一次算整張逐位元相同（tests/test_parallel.py）：
濾波沿著一個方向做時，切的是另一個方向，每一條線都完整，不需要重疊。
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage

# 用一半的執行緒：另一半留給介面（處理中還要能拖曳、縮放）
WORKERS = max(2, min(8, (os.cpu_count() or 4) // 2))
CHUNK = 400_000        # 一條大約幾個像素：放得進快取，也不會切得太碎

_inside = threading.local()


def _mark() -> None:
    _inside.worker = True


_POOL = ThreadPoolExecutor(WORKERS, thread_name_prefix="strips", initializer=_mark)


def strips(fn: Callable[[slice], None], n: int, pixels: int, chunk: int = CHUNK) -> None:
    """把 range(n) 切成幾段，每段呼叫 fn(slice)；pixels 是總像素數，每條大約 chunk 個。
    小圖直接算；已經在分條的執行緒裡也直接算（不會互等卡死）。"""
    count = min(pixels // chunk, n)
    if count < 2 or getattr(_inside, "worker", False):
        fn(slice(0, n))
        return
    cuts = [n * i // count for i in range(count + 1)]
    for _ in _POOL.map(fn, [slice(a, b) for a, b in zip(cuts[:-1], cuts[1:])]):
        pass


def each(fn: Callable[[np.ndarray], float], planes: np.ndarray) -> tuple:
    """每個色版各算一次（同時算）。"""
    if len(planes) < 2 or planes[0].size < CHUNK or getattr(_inside, "worker", False):
        return tuple(fn(p) for p in planes)
    return tuple(_POOL.map(fn, planes))


def tile_medians(image: np.ndarray, tile: int, step: int = 1) -> np.ndarray:
    """每個 tile × tile 區塊的中位數（區塊內每 step 個像素抽一個）。"""
    th, tw = image.shape[0] // tile, image.shape[1] // tile
    out = np.empty((th, tw), image.dtype)

    def one(s: slice) -> None:
        v = image[s.start * tile:s.stop * tile, :tw * tile].reshape(s.stop - s.start, tile, tw, tile)
        v = v[:, ::step, :, ::step]
        out[s] = np.median(v.transpose(0, 2, 1, 3).reshape(s.stop - s.start, tw, -1), axis=2)

    strips(one, th, th * tw * tile * tile)
    return out


def rows(fn: Callable[..., np.ndarray], *arrays: np.ndarray, dtype=np.float32) -> np.ndarray:
    """fn(*arrays) 逐像素運算，沿影像的列（倒數第二軸）切開算；輸出形狀跟第一個陣列一樣。"""
    first = arrays[0]
    out = np.empty(first.shape, dtype)

    def one(s: slice) -> None:
        out[..., s, :] = fn(*(a[..., s, :] for a in arrays))

    strips(one, first.shape[-2], first.shape[-2] * first.shape[-1])
    return out


def mean0(planes: np.ndarray) -> np.ndarray:
    """planes.mean(axis=0)：(C, H, W) → (H, W)。"""
    out = np.empty(planes.shape[1:], np.float32)

    def one(s: slice) -> None:
        out[s] = planes[:, s].mean(axis=0)

    strips(one, planes.shape[1], planes.shape[1] * planes.shape[2])
    return out


def along(fn: Callable[[np.ndarray, int], np.ndarray], image: np.ndarray, axis: int) -> np.ndarray:
    """沿 axis 做的一維濾波 fn(影像, axis)，切另一個方向（每條線都完整）。"""
    out = np.empty(image.shape, np.float32)

    def one(s: slice) -> None:
        cut = (slice(None), s) if axis == 0 else (s, slice(None))
        out[cut] = fn(image[cut], axis)

    strips(one, image.shape[1 - axis], image.size)
    return out


def gaussian(image: np.ndarray, sigma: float, truncate: float = 4.0) -> np.ndarray:
    """ndimage.gaussian_filter（float32 影像）。"""
    for axis in (0, 1):
        image = along(lambda a, ax: ndimage.gaussian_filter1d(a, sigma, axis=ax, truncate=truncate), image, axis)
    return image


def uniform(image: np.ndarray, size: int) -> np.ndarray:
    """ndimage.uniform_filter（float32 影像）。"""
    for axis in (0, 1):
        image = along(lambda a, ax: ndimage.uniform_filter1d(a, size, axis=ax), image, axis)
    return image


def median3(image: np.ndarray) -> np.ndarray:
    """ndimage.median_filter(size=3)：每條多帶上下各一列。"""
    out = np.empty(image.shape, np.float32)
    h = image.shape[0]

    def one(s: slice) -> None:
        a, b = max(0, s.start - 1), min(h, s.stop + 1)
        out[s] = ndimage.median_filter(image[a:b], size=3)[s.start - a:s.stop - a]

    strips(one, h, image.size)
    return out
