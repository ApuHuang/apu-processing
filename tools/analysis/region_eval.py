"""1:1 小預覽的驗證：run_region 算出來的小塊，跟整張處理後的同一塊差多少。

    python -m tools.analysis.region_eval 影像.fits [更多影像…]

先用建議設定處理整張（介面開檔的流程），再換各種設定：小塊只靠留下的抽樣算，整張老實重跑當答案。
每張取幾個位置，印出顯示值（0–1）的平均差、99% 分位、天空的偏移，還有小塊花的時間。
"""

from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from apu_processing import imageio, pipeline
from apu_processing.detail import _block_mean

SIZE = 300


def variants() -> dict[str, pipeline.ProcessingSettings]:
    s = pipeline.ProcessingSettings()

    def make(denoise=0.5, stars=0.5, sharpen=0.5, stretch=0.5, **kw):
        return replace(s, denoise=replace(s.denoise, amount=denoise),
                       detail=replace(s.detail, star_reduction=stars, sharpen=sharpen),
                       stretch=replace(s.stretch, strength=stretch), **kw)

    return {
        "建議設定": s,
        "降噪100 細節100": make(denoise=1.0, sharpen=1.0),
        "降噪10 縮星100 拉伸75": make(denoise=0.1, stars=1.0, stretch=0.75),
        "不降噪": make(denoise_enabled=False),
        "不做細節": make(detail_enabled=False),
        "色調100": make(palette=1.0),
    }


def places(h: int, w: int) -> list[tuple[int, int, int, int]]:
    at = [(0.5, 0.5), (0.2, 0.25), (0.75, 0.3), (0.33, 0.67), (0.0, 1.0)]
    out = []
    for fy, fx in at:
        y, x = int(fy * (h - SIZE)), int(fx * (w - SIZE))
        out.append((x, y, x + SIZE, y + SIZE))
    return out


def main(paths: list[str]) -> None:
    for path in paths:
        image, _ = imageio.load_image(Path(path))
        proc = pipeline.Processor(track=True)
        f = proc.overview_factor = pipeline.preview_factor(image.shape, 1600)
        proc.set_source(image)
        t = time.perf_counter()
        proc.run(pipeline.ProcessingSettings())
        print(f"\n{Path(path).name} {image.shape[-1]}×{image.shape[-2]}  整張 {time.perf_counter() - t:.1f} s")
        boxes = places(*image.shape[-2:])
        small, times = {}, {}
        views = {name: proc.overview(s).display for name, s in variants().items()}
        for name, s in variants().items():
            t = time.perf_counter()
            proc.run_region(s, boxes[0])
            first = time.perf_counter() - t
            t = time.perf_counter()
            small[name] = [proc.run_region(s, b) for b in boxes]
            times[name] = (first, (time.perf_counter() - t) / len(boxes))
        for name, s in variants().items():
            full = proc.run(s)
            errors = []
            for r, (x0, y0, x1, y1) in zip(small[name], boxes):
                d = r.display - full.display[..., y0:y1, x0:x1]
                errors.append((np.abs(d).mean(), np.quantile(np.abs(d), 0.99), abs(np.median(d))))
            whole = np.stack([_block_mean(p, f) for p in full.display]) if full.display.ndim == 3 \
                else _block_mean(full.display, f)
            v = views[name] - whole
            mean, p99, shift = np.max(np.array(errors), axis=0)
            print(f"  {name:<18} 平均差 {mean:.4f}  99% {p99:.4f}  偏移 {shift:.4f}  "
                  f"σ₈ {small[name][0].noise.sigma / full.noise.sigma - 1:+.2%}  "
                  f"小塊 {times[name][1]:.2f} s（第一次 {times[name][0]:.2f} s）  "
                  f"整張預覽 平均差 {np.abs(v).mean():.4f} 偏移 {np.median(v):+.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
