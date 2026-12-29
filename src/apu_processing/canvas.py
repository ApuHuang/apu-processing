"""影像畫布：縮放、拖曳平移、成品微調即時預覽。

每一幀只處理畫面上看得到的像素（第 1 步效能探路驗證過的做法，tools/probe_tk_preview.py）：
從預覽快取（長邊 2560）或完整尺寸的顯示快取裁出可見範圍 → 縮到畫布大小 → 套成品微調的查表 → PhotoImage。
轉滾輪時先用「已經套好成品微調的 8-bit 預覽」畫粗略的一幀，停手 0.15 秒再畫精細的。
對照檢視：分割線左邊畫另一張圖，兩邊各自只算自己那一半，所以不會變兩倍慢。
同時只算一幀、只留最新請求（after_idle 合併），拖滑桿時不會排隊。

Mac 的 Tk（8.6 與 9 都是）在 Retina 上一個影像像素畫成 2×2 螢幕像素，看不到真正的 1:1；使用者選擇接受（2026-09-30）。
"""

from __future__ import annotations

import os
import threading
import time
import tkinter as tk
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageTk

from . import display as display_mod
from .darkroom import IS_MAC, Darkroom

PREVIEW_LONG_SIDE = 2560
MIN_ZOOM, MAX_ZOOM = 0.02, 8.0
REFINE_MS = 150              # 轉滾輪停手多久後補畫精細的一幀
PREPARE_MS = 200             # 畫面不動多久後，在背景準備轉滾輪用的預覽
CLICK_SLOP = 4               # 放開時移動不到幾個像素算點一下
SPLIT_GRAB = 6               # 離分割線幾個像素內算抓到線

_WORKERS = max(2, min(6, os.cpu_count() or 2))
_POOL = ThreadPoolExecutor(_WORKERS, thread_name_prefix="canvas")


def area_downsample(image: np.ndarray, long_side: int) -> np.ndarray:
    """面積平均縮圖（PIL BOX，每個色版分開）。"""
    planes = image[None] if image.ndim == 2 else image
    h, w = planes.shape[1:]
    scale = long_side / max(h, w)
    if scale >= 1:
        return image
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    out = np.stack([np.asarray(Image.fromarray(p, "F").resize(size, Image.Resampling.BOX)) for p in planes])
    return out[0] if image.ndim == 2 else out


def _resize(region: np.ndarray, size: tuple[int, int], box: tuple[float, float, float, float]) -> np.ndarray:
    """region 裡 box 的範圍縮放成 size（色版平行；PIL 計算時會放開 GIL）。"""
    method = Image.Resampling.NEAREST if size[0] > (box[2] - box[0]) * 1.5 else Image.Resampling.BILINEAR
    return np.stack(list(_POOL.map(
        lambda ch: np.asarray(Image.fromarray(np.ascontiguousarray(ch), "F").resize(size, method, box=box)), region)))


def to_rgb8(planes: np.ndarray, adjust: display_mod.DisplayAdjustments) -> np.ndarray:
    """(3, H, W) 的顯示影像套成品微調，變成 (H, W, 3) 的 8-bit。每個像素各自獨立，切成橫條平行算，結果相同。"""
    h = planes.shape[1]
    out = np.empty((h, planes.shape[2], 3), np.uint8)
    edges = np.linspace(0, h, min(_WORKERS, max(1, h // 32)) + 1).astype(int)

    def strip(k: int) -> None:
        a, b = edges[k], edges[k + 1]
        shown = display_mod.apply(planes[:, a:b], adjust)
        out[a:b] = np.moveaxis(np.clip(shown, 0, 1) * 255 + 0.5, 0, -1).astype(np.uint8)

    list(_POOL.map(strip, range(len(edges) - 1)))
    return out


class _Layer:
    """畫布上的一張圖：完整尺寸、預覽縮圖、它自己的成品微調，以及套好微調的 8-bit 預覽（轉滾輪用）。"""

    def __init__(self, image: np.ndarray, pixel_scale: float, adjust: display_mod.DisplayAdjustments,
                 preview: np.ndarray | None = None):
        self.full, self.pixel_scale, self.adjust = image, pixel_scale, adjust
        self.preview = area_downsample(image, PREVIEW_LONG_SIDE) if preview is None else preview
        self._quick: Image.Image | None = None
        self._version = 0

    def set_adjust(self, adjust: display_mod.DisplayAdjustments) -> None:
        self.adjust, self._quick = adjust, None
        self._version += 1

    def make_quick(self) -> Image.Image:
        quick = self._quick
        if quick is None:
            version = self._version
            quick = Image.fromarray(to_rgb8(self.preview, self.adjust), "RGB")
            if version == self._version:         # 背景執行緒算到一半微調又改了：這份不留
                self._quick = quick
        return quick

    def prepare(self) -> None:
        """停手時先在背景把 8-bit 預覽算好，第一次轉滾輪才不會頓一下。"""
        if self._quick is None:
            threading.Thread(target=self.make_quick, daemon=True).start()

    def draw(self, x0: float, y0: float, x1: float, y1: float, size: tuple[int, int], zoom: float,
             quick: bool) -> Image.Image:
        """影像座標（完整尺寸）的範圍畫成 size 大小。"""
        w = self.full.shape[2] * self.pixel_scale
        ps = self.preview.shape[2] / w           # 預覽像素／完整像素
        use_preview = quick or zoom <= ps * 1.0001
        src = self.preview if use_preview else self.full
        s = ps if use_preview else self.full.shape[2] / w
        sh, sw = src.shape[1:]
        bx1, by1 = min(sw, x1 * s), min(sh, y1 * s)
        box = (min(max(0.0, x0 * s), bx1 - 1e-3), min(max(0.0, y0 * s), by1 - 1e-3), bx1, by1)
        if quick:
            method = Image.Resampling.NEAREST if size[0] > (box[2] - box[0]) * 4 else Image.Resampling.BILINEAR
            return self.make_quick().resize(size, method, box=box)
        # 只取看得到的範圍，四周多留 2 px 給內插
        xa, ya = max(0, int(box[0]) - 2), max(0, int(box[1]) - 2)
        xb, yb = min(sw, int(np.ceil(box[2])) + 2), min(sh, int(np.ceil(box[3])) + 2)
        local = (box[0] - xa, box[1] - ya, box[2] - xa, box[3] - ya)
        return Image.fromarray(to_rgb8(_resize(src[:, ya:yb, xa:xb], size, local), self.adjust), "RGB")


class ImageCanvas(tk.Canvas):
    """顯示 0–1 的顯示影像 (3, H, W) 或 (H, W)。set_image 換圖；set_adjustments 換成品微調（只重畫）。"""

    def __init__(self, master: tk.Misc, on_zoom: Callable[[float], None] | None = None):
        super().__init__(master, bg=Darkroom.canvas, highlightthickness=0, bd=0)
        self.full: np.ndarray | None = None       # (3, H, W) float32
        self.preview: np.ndarray | None = None
        self.pixel_scale = 1.0                     # 這張圖一個像素＝完整尺寸幾個像素（快速預覽是縮圖）
        self.adjust = display_mod.DisplayAdjustments()
        self._layer: _Layer | None = None
        self._left: _Layer | None = None           # 對照檢視左邊那張；None＝沒有對照
        self.split = 0.5                           # 分割線位置（畫布寬度的比例）
        self.on_hover: Callable[[], None] | None = None    # 游標移動、離開影像時呼叫；位置用 hover_point()
        self._mouse: tuple[int, int] | None = None
        self._split_drag = False
        self._quick = False                        # 下一幀先畫粗略的
        self._refine_job: str | None = None
        self._prepare_job: str | None = None
        self.zoom: float | None = None             # 螢幕像素 / 影像像素；None＝符合視窗
        self.cx = self.cy = 0.0
        self.on_zoom = on_zoom
        self.last_frame_ms = 0.0
        self._pending = False
        self._photo: ImageTk.PhotoImage | None = None
        self._item = self.create_image(0, 0, anchor="nw")
        self._drag: tuple[int, int, float, float] | None = None
        # 裁切模式：拖曳畫框（影像座標，完整尺寸）
        self.crop_mode = False
        self.crop_box: tuple[float, float, float, float] | None = None
        self.on_crop_change: Callable[[], None] | None = None
        self._crop_start: tuple[float, float] | None = None
        self._crop_item = self.create_rectangle(0, 0, 0, 0, outline=Darkroom.beta, width=2, dash=(6, 4), state="hidden")
        self.marker: tuple[float, float, float, float] | None = None    # 小預覽正在看的範圍（影像座標）
        self._marker_item = self.create_rectangle(0, 0, 0, 0, outline=Darkroom.accent, width=1, state="hidden")
        self.on_click: Callable[[float, float], None] | None = None     # 點一下（沒有拖曳）影像上的位置
        self._split_item = self.create_line(0, 0, 0, 0, fill=Darkroom.label, width=2, state="hidden")
        self._labels: list[tuple[int, int]] = []   # 對照兩邊的名稱：（底色框, 文字）
        for _ in range(2):
            back = self.create_rectangle(0, 0, 0, 0, fill=Darkroom.chrome, outline="", state="hidden")
            self._labels.append((back, self.create_text(0, 0, fill=Darkroom.label, state="hidden")))
        self.bind("<Motion>", self._hover)
        self.bind("<Leave>", self._leave)
        self.bind("<Destroy>", lambda _e: self._cancel_jobs())
        self.bind("<Configure>", lambda _e: (self._place_split(), self.request()))
        self.bind("<MouseWheel>", self._wheel)
        self.bind("<Button-4>", lambda e: self.zoom_at(e.x, e.y, 1.25))
        self.bind("<Button-5>", lambda e: self.zoom_at(e.x, e.y, 0.8))
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._motion)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Double-Button-1>", lambda _e: None if self.crop_mode else self.fit())

    # ------------------------------------------------------------------ 內容

    def set_image(self, image: np.ndarray | None, keep_view: bool = True, pixel_scale: float = 1.0) -> None:
        """換圖。縮放與位置以完整尺寸的像素為單位，所以快速預覽（縮圖）與完整結果之間切換時畫面不會跳。"""
        if image is not None and image.ndim == 2:
            image = np.repeat(image[None], 3, axis=0)
        old_size = self.image_size()
        self.full = image
        self.pixel_scale = pixel_scale
        self._layer = None if image is None else _Layer(image, pixel_scale, self.adjust)
        self.preview = None if image is None else self._layer.preview
        self._left = None
        new_size = self.image_size()
        if image is None or not keep_view or abs(old_size[0] - new_size[0]) > 2 * pixel_scale \
                or abs(old_size[1] - new_size[1]) > 2 * pixel_scale:
            self.zoom = None
            self.cx, self.cy = new_size[0] / 2, new_size[1] / 2
        self._place_split()
        self.request()

    def set_compare(self, image: np.ndarray, pixel_scale: float, adjust: display_mod.DisplayAdjustments,
                    labels: tuple[str, str], font: object = None) -> None:
        """對照檢視：分割線左邊畫這張（同一個目標、同樣的完整尺寸），右邊是 set_image 的圖。
        換圖（set_image）就離開對照，所以要在 set_image 之後呼叫。"""
        if image.ndim == 2:
            image = np.repeat(image[None], 3, axis=0)
        self._left = _Layer(image, pixel_scale, adjust)
        for (_back, text), name in zip(self._labels, labels):
            self.itemconfigure(text, text=name)
            if font is not None:
                self.itemconfigure(text, font=font)
        self._place_split()
        self.request()

    @property
    def comparing(self) -> bool:
        return self._left is not None

    def _place_split(self) -> None:
        """分割線與兩邊名稱的位置。"""
        state = "normal" if self.comparing else "hidden"
        x, h = self._split_x(), self.winfo_height()
        self.coords(self._split_item, x, 0, x, h)
        self.itemconfigure(self._split_item, state=state)
        self.tag_raise(self._split_item)
        for (back, text), (tx, anchor) in zip(self._labels, ((14, "nw"), (self.winfo_width() - 14, "ne"))):
            self.itemconfigure(text, state=state, anchor=anchor)
            self.itemconfigure(back, state=state)
            self.coords(text, tx, 12)
            box = self.bbox(text) if self.comparing else None
            if box:
                self.coords(back, box[0] - 7, box[1] - 3, box[2] + 7, box[3] + 3)
                self.tag_raise(back)
                self.tag_raise(text)

    def _split_x(self) -> int:
        return round(self.split * self.winfo_width())

    def set_adjustments(self, adjust: display_mod.DisplayAdjustments) -> None:
        self.adjust = adjust
        if self._layer is not None:
            self._layer.set_adjust(adjust)
        self.request()

    # ------------------------------------------------------------------ 檢視

    def image_size(self) -> tuple[int, int]:
        """完整尺寸的寬高（快速預覽時是縮圖尺寸 × pixel_scale）。"""
        if self.full is None:
            return (0, 0)
        return (round(self.full.shape[2] * self.pixel_scale), round(self.full.shape[1] * self.pixel_scale))

    def fit_zoom(self) -> float:
        w, h = self.image_size()
        if not w:
            return 1.0
        return min(max(1, self.winfo_width()) / w, max(1, self.winfo_height()) / h)

    def current_zoom(self) -> float:
        return self.zoom if self.zoom is not None else self.fit_zoom()

    def fit(self) -> None:
        self.zoom = None
        w, h = self.image_size()
        self.cx, self.cy = w / 2, h / 2
        self.request()
        if self.on_zoom:
            self.on_zoom(self.current_zoom())

    def set_zoom(self, zoom: float) -> None:
        self.zoom = min(MAX_ZOOM, max(MIN_ZOOM, zoom))
        self.request()
        if self.on_zoom:
            self.on_zoom(self.zoom)

    def zoom_at(self, x: float, y: float, factor: float) -> None:
        if self.full is None:
            return
        z = self.current_zoom()
        cw, ch = self.winfo_width(), self.winfo_height()
        ix = self.cx + (x - cw / 2) / z
        iy = self.cy + (y - ch / 2) / z
        nz = min(MAX_ZOOM, max(min(self.fit_zoom(), 1.0) * 0.5, z * factor))
        self.cx = ix - (x - cw / 2) / nz
        self.cy = iy - (y - ch / 2) / nz
        self.zoom = nz
        self._clamp_center()
        self.request(quick=True)
        if self.on_zoom:
            self.on_zoom(nz)

    def _wheel(self, event: tk.Event) -> None:
        # 觸控板（Mac 的 delta 小、連續）跟滑鼠滾輪都縮放；以游標為中心
        step = event.delta if IS_MAC else event.delta / 120
        if step:
            self.zoom_at(event.x, event.y, 1.1 ** max(-5, min(5, step)))

    def to_image(self, sx: float, sy: float) -> tuple[float, float]:
        """畫布座標 → 影像座標（完整尺寸像素）。"""
        z = self.current_zoom()
        return self.cx + (sx - self.winfo_width() / 2) / z, self.cy + (sy - self.winfo_height() / 2) / z

    def to_screen(self, ix: float, iy: float) -> tuple[float, float]:
        z = self.current_zoom()
        return self.winfo_width() / 2 + (ix - self.cx) * z, self.winfo_height() / 2 + (iy - self.cy) * z

    def set_crop_mode(self, on: bool) -> None:
        self.crop_mode = on
        self.crop_box = None
        self.configure(cursor="crosshair" if on else "")
        self._draw_crop()
        self._draw_marker()

    def set_crop_box(self, box: tuple[float, float, float, float] | None) -> None:
        """裁切模式下直接畫一個框（影像座標），例如依覆蓋率建議的範圍。"""
        self.crop_box = box
        self._draw_crop()
        if self.on_crop_change:
            self.on_crop_change()

    # ------------------------------------------------------------------ 游標

    def hover_point(self) -> tuple[float, float] | None:
        """游標所在的影像座標（完整尺寸）；不在影像上就是 None。"""
        if self._mouse is None or self.full is None:
            return None
        x, y = self.to_image(*self._mouse)
        w, h = self.image_size()
        return (x, y) if 0 <= x < w and 0 <= y < h else None

    def hover_on_left(self) -> bool:
        """對照檢視時游標在不在左邊那張上。"""
        return self.comparing and self._mouse is not None and self._mouse[0] < self._split_x()

    def _near_split(self, x: int) -> bool:
        return self.comparing and abs(x - self._split_x()) <= SPLIT_GRAB

    def _hover(self, event: tk.Event) -> None:
        self._mouse = (event.x, event.y)
        if not self.crop_mode:
            want = "sb_h_double_arrow" if self._near_split(event.x) else ""
            if str(self.cget("cursor")) != want:
                self.configure(cursor=want)
        if self.on_hover:
            self.on_hover()

    def _leave(self, _event: tk.Event) -> None:
        self._mouse = None
        if self.on_hover:
            self.on_hover()

    def set_marker(self, box: tuple[float, float, float, float] | None) -> None:
        self.marker = box
        self._draw_marker()

    def _draw_marker(self) -> None:
        if self.marker is None or self.full is None or self.crop_mode:
            self.itemconfigure(self._marker_item, state="hidden")
            return
        self.coords(self._marker_item, *self.to_screen(*self.marker[:2]), *self.to_screen(*self.marker[2:]))
        self.itemconfigure(self._marker_item, state="normal")

    def _draw_crop(self) -> None:
        if not self.crop_mode or self.crop_box is None:
            self.itemconfigure(self._crop_item, state="hidden")
            return
        x0, y0 = self.to_screen(self.crop_box[0], self.crop_box[1])
        x1, y1 = self.to_screen(self.crop_box[2], self.crop_box[3])
        self.coords(self._crop_item, x0, y0, x1, y1)
        self.itemconfigure(self._crop_item, state="normal")
        self.tag_raise(self._crop_item)

    def _press(self, event: tk.Event) -> None:
        if self.crop_mode and self.full is not None:
            w, h = self.image_size()
            ix, iy = self.to_image(event.x, event.y)
            self._crop_start = (min(max(ix, 0), w), min(max(iy, 0), h))
            return
        if self._near_split(event.x):
            self._split_drag = True
            return
        self._drag = (event.x, event.y, self.cx, self.cy)

    def _motion(self, event: tk.Event) -> None:
        if self.crop_mode and self._crop_start is not None:
            w, h = self.image_size()
            ix, iy = self.to_image(event.x, event.y)
            ix, iy = min(max(ix, 0), w), min(max(iy, 0), h)
            x0, y0 = self._crop_start
            self.crop_box = (min(x0, ix), min(y0, iy), max(x0, ix), max(y0, iy))
            self._draw_crop()
            if self.on_crop_change:
                self.on_crop_change()
            return
        if self._split_drag:
            self.split = min(1.0, max(0.0, event.x / max(1, self.winfo_width())))
            self._place_split()
            self.request()
            return
        if self._drag is None or self.full is None:
            return
        x0, y0, cx0, cy0 = self._drag
        if self.zoom is None and max(abs(event.x - x0), abs(event.y - y0)) < CLICK_SLOP:
            return                      # 點的時候手抖一下，不要離開「符合視窗」
        z = self.current_zoom()
        if self.zoom is None:
            self.zoom = z
        self.cx = cx0 - (event.x - x0) / z
        self.cy = cy0 - (event.y - y0) / z
        self._clamp_center()
        self.request()

    def _release(self, event: tk.Event) -> None:
        if self._drag is not None and self.full is not None and self.on_click is not None \
                and max(abs(event.x - self._drag[0]), abs(event.y - self._drag[1])) < CLICK_SLOP:
            x, y = self.to_image(event.x, event.y)
            w, h = self.image_size()
            if 0 <= x < w and 0 <= y < h:
                self.on_click(x, y)
        self._drag = None
        self._crop_start = None
        self._split_drag = False

    def _clamp_center(self) -> None:
        w, h = self.image_size()
        self.cx = min(max(self.cx, 0), w)
        self.cy = min(max(self.cy, 0), h)

    # ------------------------------------------------------------------ 繪製

    def request(self, quick: bool = False) -> None:
        """排一次重畫。quick：先畫粗略的（轉滾輪），停手後自動補精細的。"""
        self._cancel_jobs()
        self._quick = quick
        if quick:
            self._refine_job = self.after(REFINE_MS, self._refine)
        else:
            self._prepare_job = self.after(PREPARE_MS, self._prepare)
        if not self._pending:
            self._pending = True
            self.after_idle(self._render)

    def _cancel_jobs(self) -> None:
        for name in ("_refine_job", "_prepare_job"):
            job = getattr(self, name)
            if job is not None:
                self.after_cancel(job)
                setattr(self, name, None)

    def _prepare(self) -> None:
        self._prepare_job = None
        for layer in (self._layer, self._left):
            if layer is not None:
                layer.prepare()

    def _refine(self) -> None:
        self._refine_job = None
        self.request()

    def _render(self) -> None:
        self._pending = False
        try:
            self.render(self._quick)
        except tk.TclError:
            pass

    def render(self, quick: bool = False) -> None:
        if self.full is None:
            self.itemconfigure(self._item, image="")
            self._photo = None
            return
        t0 = time.perf_counter()
        cw, ch = max(1, self.winfo_width()), max(1, self.winfo_height())
        w, h = self.image_size()
        z = self.current_zoom()
        if self.zoom is None:
            self.cx, self.cy = w / 2, h / 2
        x0, x1 = max(0.0, self.cx - cw / 2 / z), min(float(w), self.cx + cw / 2 / z)
        y0, y1 = max(0.0, self.cy - ch / 2 / z), min(float(h), self.cy + ch / 2 / z)
        out_w, out_h = max(1, round((x1 - x0) * z)), max(1, round((y1 - y0) * z))
        # 可見範圍左上角在畫布上的位置（影像比畫布小時自然置中）
        left, top = round(cw / 2 + (x0 - self.cx) * z), round(ch / 2 + (y0 - self.cy) * z)
        # 每一幀都是整個畫布大小：縮放時不用一直重新配置 PhotoImage
        frame = Image.new("RGB", (cw, ch))
        cut = min(max(self._split_x() - left, 0), out_w) if self.comparing else 0
        for layer, a, b in ((self._left, 0, cut), (self._layer, cut, out_w)):
            if layer is not None and b > a:
                part = layer.draw(x0 + a * (x1 - x0) / out_w, y0, x0 + b * (x1 - x0) / out_w, y1,
                                  (b - a, out_h), z, quick)
                frame.paste(part, (left + a, top))
        if self._photo is not None and self._photo.width() == cw and self._photo.height() == ch:
            self._photo.paste(frame)
        else:
            self._photo = ImageTk.PhotoImage(frame, master=self)
            self.itemconfigure(self._item, image=self._photo)
        self._draw_crop()
        self._draw_marker()
        self.last_frame_ms = (time.perf_counter() - t0) * 1000
