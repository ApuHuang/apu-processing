"""處理管線：線性階段（去光 → 校色 → 降噪 → 細節／縮星）＋ 顯示階段（拉伸 → 成品微調）。

引擎不 import tkinter；命令列、測試、評分工具與介面都呼叫這裡。
各階段的設定分開，之後做分階段快取時，只改後段設定不必重算前段。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

import numpy as np

from . import background, color, compose, denoise, detail, region, stretch
from .i18n import Msg
from .progress import CancelCheck, Progress, check, never_cancel, no_progress


@dataclass(frozen=True)
class ProcessingSettings:
    background_enabled: bool = True
    background: background.BackgroundSettings = field(default_factory=background.BackgroundSettings)
    color_enabled: bool = True
    denoise_enabled: bool = True
    denoise: denoise.DenoiseSettings = field(default_factory=denoise.DenoiseSettings)
    detail_enabled: bool = True
    detail: detail.DetailSettings = field(default_factory=detail.DetailSettings)
    stretch: stretch.StretchSettings = field(default_factory=stretch.StretchSettings)
    # 多濾鏡合成的哈伯色調（拉伸後去綠，0–1）。只有合成模式會設；單張影像一律 0
    palette: float = 0.0

    @classmethod
    def recommended(cls) -> ProcessingSettings:
        return cls()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ProcessingSettings:
        """讀舊設定檔：缺的欄位用預設值補，不認得的欄位略過。"""
        def build(kind, values):
            if not isinstance(values, dict):
                return kind()
            kwargs = {}
            for f in fields(kind):
                if f.name not in values:
                    continue
                sub = getattr(kind(), f.name)
                kwargs[f.name] = build(type(sub), values[f.name]) if hasattr(sub, "__dataclass_fields__") else values[f.name]
            return kind(**kwargs)
        return build(cls, data)


@dataclass
class Result:
    linear: np.ndarray
    display: np.ndarray
    balance: color.ColorBalance | None
    noise: stretch.StretchNoise
    computed: tuple[str, ...] = ()   # 這次實際重算的階段（其他沿用快取）


STAGES = ("background", "color", "denoise", "detail", "stretch")   # 另有選用的 "palette"（合成的哈伯色調）


class Processor:
    """分階段快取：同一張來源，設定改了只重算那一段之後的部分。

    每段的快取鍵＝前一段的鍵＋這段的設定。校色只存倍率（套用很快），省一份完整尺寸影像。
    pixel_scale：來源是縮圖時（快速預覽），一個像素等於完整尺寸的幾個像素，拉伸量噪聲時要換算。
    """

    def __init__(self, pixel_scale: float = 1.0, track: bool = False):
        """track：處理時順便留下 run_region 要用的抽樣（多花不到一秒、幾十 MB）。"""
        self.pixel_scale = pixel_scale
        self.track = track
        self.overview_factor = stretch.NOISE_SCALE      # overview 縮小幾倍（8 的因數）；track 時、處理之前設定
        self.source: np.ndarray | None = None
        self.sample_mask: np.ndarray | None = None
        self.revision = 0
        self._cache: dict[str, tuple[tuple, object]] = {}

    def set_source(self, image: np.ndarray | None, sample_mask: np.ndarray | None = None) -> None:
        """sample_mask：(H, W) 布林，去光可以取樣的像素（疊圖覆蓋足夠的範圍）；None＝全部。"""
        self.source = image
        self.sample_mask = sample_mask
        self.revision += 1
        self._cache.clear()

    def _put(self, stage: str, key: tuple, value):
        self._cache[stage] = (key, value)
        return value

    # 每一段用到的整張量測。run 與 run_region 共用同一份快取

    def _corrected(self, settings: ProcessingSettings, cancel: CancelCheck) -> tuple[tuple, np.ndarray, bool]:
        """去光後的影像。回傳 (鍵, 影像, 是不是這次才算的)。"""
        key = (self.revision, settings.background_enabled,
               settings.background if settings.background_enabled else None)
        x = self._get("background", key)
        if x is not None:
            return key, x, False
        x = background.correct(self.source, settings.background, cancel, self.sample_mask) \
            if settings.background_enabled else self.source
        return key, self._put("background", key, x), True

    def _color_stats(self, key: tuple, x: np.ndarray, balance) -> tuple[stretch.StretchNoise | None, float]:
        """套用校色需要的整張量測：天空、飽和上限。"""
        hit = self._get("color_stats", key)
        if hit is None:
            hit = self._put("color_stats", key,
                            (stretch.measure(x), color.saturation_level(x)) if balance else (None, 0.0))
        return hit

    def _balanced(self, key: tuple, x: np.ndarray, balance) -> np.ndarray:
        if not balance:
            return x
        noise, top = self._color_stats(key, x, balance)
        return color.apply(x, balance, noise, top)

    def _layers(self, key: tuple, y: np.ndarray) -> tuple[detail.Layers, np.ndarray]:
        """星點與背景分層：(星點層與星點, 背景層)。背景層＝y − 星點層，不留在快取裡（省一份完整尺寸影像）。"""
        layers = self._get("layers", key)
        if layers is None:
            layers = detail.split(y)
            bg, layers.background = layers.background, None
            self._put("layers", key, layers)
            return layers, bg
        bg = y - (layers.stars_layer[0] if y.ndim == 2 else layers.stars_layer)
        return layers, bg.astype(np.float32, copy=False)

    def _star_model(self, key: tuple, layers: detail.Layers, settings: detail.DetailSettings) -> detail.StarModel | None:
        if len(layers.stars.y) == 0 or settings.shrink_factor() >= 0.999:
            return None
        key = key + (settings.round_stars, settings.big_star, settings.huge_star)
        model = self._get("star_model", key)
        return model or self._put("star_model", key, detail.measure_star_model(layers.L, layers.stars, settings))

    def run_region(self, settings: ProcessingSettings, box: tuple[int, int, int, int],
                   cancel: CancelCheck = never_cancel) -> region.RegionResult:
        """只處理 box (x0, y0, x1, y1) 這一塊，結果跟整張處理後的同一塊一樣（見 region.py）。"""
        return region.run(self, settings, box, cancel)

    def overview(self, settings: ProcessingSettings) -> Result | None:
        """整張縮小的預覽，馬上就好；還沒處理過這個去光、校色設定時回傳 None（見 region.overview）。"""
        found = region.overview(self, settings)
        if found is None:
            return None
        r, balance = found
        return Result(r.linear, r.display, balance or None, r.noise)

    def _get(self, stage: str, key: tuple):
        hit = self._cache.get(stage)
        return hit[1] if hit is not None and hit[0] == key else None

    def run(self, settings: ProcessingSettings, progress: Progress = no_progress,
            cancel: CancelCheck = never_cancel) -> Result:
        if self.source is None:
            raise ValueError("no source")
        computed = []
        progress(0.1, Msg("stage.background"))
        key, x, fresh = self._corrected(settings, cancel)
        if fresh:
            computed.append("background")
        check(cancel)

        key = key + (settings.color_enabled,)
        balance = self._get("color", key)
        if balance is None:
            if settings.color_enabled and x.ndim == 3:
                progress(0.3, Msg("stage.color"))
                balance = color.measure_balance(x, by_filter=True)
            else:
                balance = False
            self._cache["color"] = (key, balance)
            computed.append("color")
        check(cancel)
        color_key = key

        layered = settings.detail_enabled and settings.detail.layered
        key = key + (settings.denoise_enabled, settings.denoise if settings.denoise_enabled else None, layered)
        y = self._get("denoise", key)
        if y is None:
            y = self._balanced(color_key, x, balance)
            record = None
            if self.track and settings.denoise_enabled:
                def record(before, after, models) -> None:
                    self._put("samples", color_key + (region.sample_key(settings.denoise),),
                              region.Samples(before, after, models, self.overview_factor))
            if layered:
                # 星點與背景分開：只有背景層降噪（星點層留到細節階段處理）
                layers, bg = self._layers(color_key, y)
                check(cancel)
                if settings.denoise_enabled:
                    progress(0.5, Msg("stage.denoise"))
                    bg = denoise.reduce(bg, settings.denoise, cancel, record=record)
                y = (bg, layers)
            elif settings.denoise_enabled:
                progress(0.5, Msg("stage.denoise"))
                y = denoise.reduce(y, settings.denoise, cancel, record=record)
            self._cache["denoise"] = (key, y)
            computed.append("denoise")
        check(cancel)

        key = key + (settings.detail_enabled, settings.detail if settings.detail_enabled else None)
        hit = self._get("detail", key)
        if hit is None:
            z = y
            if layered:
                progress(0.65, Msg("stage.detail"))
                z = detail.finish(y[0], y[1], settings.detail, cancel,
                                  self._star_model(color_key, y[1], settings.detail))
            elif settings.detail_enabled:
                progress(0.65, Msg("stage.detail"))
                z = detail.process(y, settings.detail, cancel)
            noise = stretch.measure(z, self.pixel_scale)
            hit = (z, noise)
            self._cache["detail"] = (key, hit)
            self._put("reference", color_key, (settings, noise))      # run_region 拿整張量到的當基準
            computed.append("detail")
        z, noise = hit
        check(cancel)

        key = key + (settings.stretch,)
        shown = self._get("stretch", key)
        if shown is None:
            progress(0.85, Msg("stage.stretch"))
            shown = stretch.apply(z, settings.stretch, noise)
            self._cache["stretch"] = (key, shown)
            computed.append("stretch")

        if settings.palette > 0:
            key = key + (settings.palette,)
            hit = self._get("palette", key)
            if hit is None:
                progress(0.95, Msg("stage.palette"))
                hit = compose.hubble_palette(shown, settings.palette, self.pixel_scale)
                self._cache["palette"] = (key, hit)
                computed.append("palette")
            shown = hit
        progress(1.0, Msg("stage.done"))
        return Result(z, shown, balance or None, noise, tuple(computed))


def process(image: np.ndarray, settings: ProcessingSettings = ProcessingSettings(),
            progress: Progress = no_progress, cancel: CancelCheck = never_cancel) -> Result:
    """不留快取的一次處理（命令列、評分工具用）。"""
    p = Processor()
    p.set_source(image)
    return p.run(settings, progress, cancel)


def preview_factor(shape: tuple[int, ...], long_side: int = 1600) -> int:
    """快速預覽的縮小倍率：2、4、8 裡最小、能讓長邊 ≤ long_side 的一個（8 的因數，拉伸量噪聲才換算得準）。"""
    longest = max(shape[-2:])
    for f in (1, 2, 4, 8):
        if longest / f <= long_side:
            return f
    return 8
