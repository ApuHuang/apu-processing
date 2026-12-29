"""1:1 小預覽：面板最上面的一塊，一個影像像素畫成一個畫面像素。

拖曳平移；按住不動看改之前的樣子，放開回來。內容由 ProcessingView 給：整張結果，或只處理這一塊的結果（region）。
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageTk

from .canvas import to_rgb8
from .darkroom import Darkroom
from .display import DisplayAdjustments
from .i18n import tr

DRAG_START = 4       # 移動超過幾個像素才算拖曳（不到就是按住）


@dataclass
class Picture:
    """一張顯示影像：origin 是左上角在完整影像裡的座標，pixel_scale 是一個像素等於完整尺寸幾個像素。"""
    image: np.ndarray
    origin: tuple[int, int] = (0, 0)
    pixel_scale: float = 1.0
    adjust: DisplayAdjustments | None = None      # None＝用目前的成品微調

    def covers(self, box: tuple[int, int, int, int]) -> bool:
        h, w = self.image.shape[-2:]
        x, y = self.origin
        return box[0] >= x and box[1] >= y and box[2] <= x + w * self.pixel_scale and box[3] <= y + h * self.pixel_scale


class Loupe(tk.Canvas):
    def __init__(self, master: tk.Misc, app, height: int, on_move: Callable[[], None]):
        super().__init__(master, height=height, bg=Darkroom.canvas, highlightthickness=0, bd=0, cursor="fleur")
        self.app, self.on_move = app, on_move
        self.size: tuple[int, int] = (0, 0)              # 完整影像的寬高
        self.center = (0.0, 0.0)
        self.base: Picture | None = None                 # 墊底：整張結果或快速預覽
        self.region: Picture | None = None               # 只處理這一塊的結果（蓋得住畫面時優先）
        self.before: Picture | None = None               # 按住時看的
        self.before_label = ""
        self.adjust = DisplayAdjustments()
        self.holding = False
        self._press_at: tuple[int, int, float, float] | None = None
        self._dragging = False
        self._photo: ImageTk.PhotoImage | None = None
        self._item = self.create_image(0, 0, anchor="nw")
        self._back = self.create_rectangle(0, 0, 0, 0, fill=Darkroom.chrome, outline="", state="hidden")
        self._text = self.create_text(app.px(8), app.px(6), anchor="nw", fill=Darkroom.label, font=app.fonts.small)
        self._pending = False
        self.bind("<Configure>", lambda _e: (self.request(), self.on_move()))
        self.bind("<Map>", lambda _e: self.on_move())            # 收合後再展開
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._motion)
        self.bind("<ButtonRelease-1>", self._release)

    # ------------------------------------------------------------------ 位置

    def view_box(self) -> tuple[int, int, int, int]:
        """目前看的範圍（完整影像座標）；影像比預覽小就是整個寬或高。"""
        out = []
        for size, room, c in zip(self.size, (self.winfo_width(), self.winfo_height()), self.center):
            n = min(size, max(1, room))
            start = min(max(0, round(c - n / 2)), size - n)
            out.append((start, start + n))
        return out[0][0], out[1][0], out[0][1], out[1][1]

    def set_size(self, size: tuple[int, int]) -> None:
        """影像尺寸變了就回到中央。"""
        if size != self.size:
            self.size = size
            self.center = (size[0] / 2, size[1] / 2)

    def look_at(self, x: float, y: float) -> None:
        """看這個位置；記住的中心不超出影像，平移到邊緣再往回拖才不會有空行程。"""
        w, h = self.size
        hw, hh = min(w, self.winfo_width()) / 2, min(h, self.winfo_height()) / 2
        self.center = (min(max(x, hw), w - hw), min(max(y, hh), h - hh))
        self.request()
        self.on_move()

    # ------------------------------------------------------------------ 操作

    def _press(self, event: tk.Event) -> None:
        if self.size[0]:
            self._press_at = (event.x, event.y, *self.center)
            self._dragging = False
            self.holding = self.before is not None
            self.request()

    def _motion(self, event: tk.Event) -> None:
        if self._press_at is None:
            return
        x, y, cx, cy = self._press_at
        if not self._dragging and max(abs(event.x - x), abs(event.y - y)) < DRAG_START:
            return
        self._dragging, self.holding = True, False
        self.look_at(cx - (event.x - x), cy - (event.y - y))

    def _release(self, _event: tk.Event) -> None:
        self._press_at, self.holding = None, False
        self.request()

    # ------------------------------------------------------------------ 繪製

    def request(self) -> None:
        if not self._pending:
            self._pending = True
            self.after_idle(self._render)

    def _render(self) -> None:
        self._pending = False
        try:
            self.render()
        except tk.TclError:
            pass

    def picture(self) -> Picture | None:
        """現在該畫哪一張。"""
        if self.holding and self.before is not None:
            return self.before
        if self.region is not None and self.region.covers(self.view_box()):
            return self.region
        return self.base

    def render(self) -> None:
        cw, ch = max(1, self.winfo_width()), max(1, self.winfo_height())
        frame = Image.new("RGB", (cw, ch))
        pic = self.picture() if self.size[0] else None
        if pic is not None:
            x0, y0, x1, y1 = self.view_box()
            s = pic.pixel_scale
            img = pic.image if pic.image.ndim == 3 else np.broadcast_to(pic.image, (3,) + pic.image.shape)
            ox, oy = pic.origin
            h, w = img.shape[1:]
            box = ((x0 - ox) / s, (y0 - oy) / s, min(w, (x1 - ox) / s), min(h, (y1 - oy) / s))
            xa, ya, xb, yb = int(box[0]), int(box[1]), int(np.ceil(box[2])), int(np.ceil(box[3]))
            part = Image.fromarray(to_rgb8(img[:, ya:yb, xa:xb], pic.adjust or self.adjust), "RGB")
            if s != 1:
                part = part.resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR,
                                   box=(box[0] - xa, box[1] - ya, box[2] - xa, box[3] - ya))
            frame.paste(part, ((cw - (x1 - x0)) // 2, (ch - (y1 - y0)) // 2))
        if self._photo is not None and (self._photo.width(), self._photo.height()) == (cw, ch):
            self._photo.paste(frame)
        else:
            self._photo = ImageTk.PhotoImage(frame, master=self)
            self.itemconfigure(self._item, image=self._photo)
        text = self.before_label if self.holding else (tr("gui.loupe.waiting") if self.app.loupe_waiting() else "")
        self.itemconfigure(self._text, text=text)
        box = self.bbox(self._text) if text else None
        self.itemconfigure(self._back, state="normal" if box else "hidden")
        if box:
            p = self.app.px(4)
            self.coords(self._back, box[0] - p, box[1] - p // 2, box[2] + p, box[3] + p // 2)
