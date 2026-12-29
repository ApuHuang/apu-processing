"""暗房介面元件：APU Astro 系列共用的同一套元件，類別名稱與參數都不要改，將來才能直接抽成共用套件。

- setup_style(root, px, fonts) 設定 ttk 樣式
- 元件的 app 參數是 ProcessingView（提供 px、fonts、panel_state、show_popover、close_popover、popover_owner）
"""

from __future__ import annotations

import sys
import tkinter as tk
from collections.abc import Callable
from tkinter import font, ttk
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from .i18n import tr
from .settings import save_settings

if TYPE_CHECKING:
    from .gui import ProcessingView

IS_MAC = sys.platform == "darwin"


class Darkroom:
    """暗房介面的色票與尺寸：深空儀表板。

    固定深色、不跟系統設定：星空影像的背景亮度、色偏跟周圍環境有關，淺色視窗會拉走對比的判斷。
    底色只帶一點點藍（彩度很低），影像底維持純黑 canvas；青色 accent 只用在選中、進度、焦點，
    橘只用在需要注意的地方（裁切框、警告）。
    """
    canvas = "#000000"           # 影像底，永遠純黑
    chrome = "#0b0f16"           # 頂部列、狀態列、工具列、面板底
    panel = "#111722"            # 面板卡片
    group_header = "#171f2d"     # 卡片標題列、清單的分組列
    control = "#1f2939"
    hover = "#2a374b"
    segment_on = "#2c4a6b"
    separator = "#1f2a3a"
    separator_strong = "#34455d"
    label = "#e6edf6"
    secondary = "#93a3b8"
    disabled = "#5d6b7f"
    accent = "#56c8f5"
    beta = "#ffb454"
    prominent = "#1a6fd4"
    prominent_hover = "#2077dc"
    prominent_pressed = "#1258ad"
    prominent_disabled = "#16304d"
    selection = "#173a5e"
    selected_step = "#10263a"
    top_bar_height = 50
    status_bar_height = 30
    panel_width = 320
    panel_max = 760          # 右側面板拖曳調寬的上限（英文版字比較長）


def smooth(master: tk.Misc, w: int, h: int, bg: str, draw: Callable[[ImageDraw.ImageDraw, int], None],
           k: int = 4) -> ImageTk.PhotoImage:
    """放大 k 倍畫好再縮小：Tk 的 Canvas 沒有反鋸齒，圓和斜線會有鋸齒。draw(d, k) 的座標要自己乘 k。"""
    img = Image.new("RGB", (max(1, w) * k, max(1, h) * k), bg)
    draw(ImageDraw.Draw(img), k)
    return ImageTk.PhotoImage(img.resize((max(1, w), max(1, h)), Image.LANCZOS), master=master)


def _trace(widget: tk.Misc, variable: tk.Variable, callback: Callable[[], None]) -> None:
    """變數改了就呼叫 callback；元件被刪掉時一起拿掉，切換語言重建介面時才不會呼叫到已刪除的元件。"""
    name = variable.trace_add("write", lambda *_: callback())

    def remove(event: tk.Event) -> None:
        if event.widget is widget:
            try:
                variable.trace_remove("write", name)
            except tk.TclError:
                pass

    widget.bind("<Destroy>", remove, add="+")


def _short_path(path: str, limit: int = 40) -> str:
    if len(path) <= limit:
        return path
    head = limit // 3
    return f"{path[:head]}…{path[-(limit - head - 1):]}"


class Fonts:
    def __init__(self, root: tk.Tk):
        families = set(font.families(root))
        ui = next((f for f in ("Microsoft JhengHei UI", "Microsoft JhengHei", "PingFang TC", "Helvetica Neue")
                   if f in families), "TkDefaultFont")
        # 標題與數字用的工業感字型；中文字會自動改用系統的中文字型
        display = next((f for f in ("Bahnschrift", "DIN Alternate", "Avenir Next") if f in families), ui)
        mono = next((f for f in ("Cascadia Mono", "Consolas", "Menlo", "DejaVu Sans Mono") if f in families), "TkFixedFont")
        self.title = font.Font(root, family=display, size=14, weight="bold")
        self.target = font.Font(root, family=ui, size=11)      # 檔名可能有中文
        self.badge = font.Font(root, family=ui, size=7, weight="bold")
        self.ui = font.Font(root, family=ui, size=9)
        self.small = font.Font(root, family=ui, size=9)
        self.bold = font.Font(root, family=ui, size=9, weight="bold")
        self.mono = font.Font(root, family=mono, size=9)
        self.hero = font.Font(root, family=display, size=28, weight="bold")
        self.hero_sub = font.Font(root, family=ui, size=11)
        for name in ("TkDefaultFont", "TkTextFont", "TkHeadingFont", "TkMenuFont"):
            font.nametofont(name).configure(family=ui, size=9)


# ---------------------------------------------------------------------- 元件


TOOLTIP_DELAY_MS = 1000   # 滑鼠停多久才顯示說明（太快的話移過去時一直跳出來很吵）


class Tooltip:
    """滑鼠停一下才出現的說明，對應 APU Astro 按鈕的 .help。
    可以掛在整列（Frame）上：滑鼠在列裡的子元件之間移動時說明不會消失。"""

    def __init__(self, widget: tk.Widget, text: str, app: "ProcessingView"):
        self.widget, self.text, self.app = widget, text, app
        self._job: str | None = None
        self._tip: tk.Toplevel | None = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._leave, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _event: object = None) -> None:
        if self._job is None and self._tip is None:
            self._job = self.widget.after(TOOLTIP_DELAY_MS, self._show)

    def _inside(self, x_root: int, y_root: int) -> bool:
        try:
            w = self.widget.winfo_containing(x_root, y_root)
        except (tk.TclError, KeyError):
            return False
        return w is not None and (w is self.widget or str(w).startswith(str(self.widget) + "."))

    def _leave(self, event: tk.Event) -> None:
        if not self._inside(event.x_root, event.y_root):  # 移到列裡的子元件不算離開
            self._hide()

    def _show(self) -> None:
        self._job = None
        if not self.widget.winfo_exists():
            return
        D = Darkroom
        self._tip = tip = tk.Toplevel(self.widget)
        tip.overrideredirect(True)
        tip.configure(bg=D.separator)
        tk.Label(tip, text=self.text, font=self.app.fonts.small, fg=D.label, bg=D.group_header,
                 justify="left", wraplength=self.app.px(300), padx=self.app.px(8), pady=self.app.px(4)
                 ).pack(padx=1, pady=1)
        tip.update_idletasks()
        x = self.widget.winfo_rootx() + self.widget.winfo_width() - tip.winfo_reqwidth()
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + self.app.px(4)
        tip.geometry(f"+{max(x, 0)}+{y}")

    def _hide(self, _event: object = None) -> None:
        if self._job is not None:
            self.widget.after_cancel(self._job)
            self._job = None
        if self._tip is not None:
            self._tip.destroy()
            self._tip = None


class Switch(tk.Canvas):
    """開關：對應 APU Astro 的 ParameterToggle。停用時畫成暗色、點了沒反應。"""

    def __init__(self, master: tk.Widget, app: "ProcessingView", variable: tk.BooleanVar, bg: str):
        self.w, self.h = app.px(30), app.px(17)
        super().__init__(master, width=self.w, height=self.h, bg=bg, highlightthickness=0, bd=0, cursor="hand2")
        self.var = variable
        self.enabled = True
        self.forced_off = False
        self.bind("<Button-1>", lambda _e: self.enabled and variable.set(not variable.get()))
        _trace(self, variable, self._draw)
        self._draw()

    def set_enabled(self, enabled: bool, forced_off: bool = False) -> None:
        """forced_off：功能用不了（例如沒有 GPU）時畫成關，但保留使用者原本的設定。"""
        self.enabled = enabled
        self.forced_off = forced_off and not enabled
        self.configure(cursor="hand2" if enabled else "arrow")
        self._draw()

    def _draw(self) -> None:
        D = Darkroom
        on, w, h = bool(self.var.get()) and not self.forced_off, self.w, self.h
        if self.enabled:
            fill, edge, knob = (D.prominent, D.accent, "#ffffff") if on else (D.control, D.separator_strong, D.secondary)
        else:
            fill, edge, knob = (D.prominent_disabled if on else D.panel), D.separator, D.disabled

        def draw(d: ImageDraw.ImageDraw, k: int) -> None:
            d.rounded_rectangle((0, 0, w * k - 1, h * k - 1), radius=h * k / 2, fill=fill, outline=edge, width=k)
            pad = 4 * k
            size = h * k - 2 * pad
            x = w * k - pad - size if on else pad
            d.ellipse((x, pad, x + size, pad + size), fill=knob)

        self._image = smooth(self, w, h, str(self.cget("bg")), draw)
        self.delete("all")
        self.create_image(0, 0, image=self._image, anchor="nw")


class Segmented(tk.Frame):
    """分段切換：對應 APU Astro 頂部列的「繁中｜EN」。"""

    def __init__(self, master: tk.Widget, app: "ProcessingView", options: list[tuple[str, str]], variable: tk.StringVar,
                 stretch: bool = False):
        super().__init__(master, bg=Darkroom.control, padx=2, pady=2)
        self.var = variable
        self.labels: dict[str, tk.Label] = {}
        for i, (value, text) in enumerate(options):
            lb = tk.Label(self, text=text, font=app.fonts.small, cursor="hand2",
                          padx=app.px(10), pady=app.px(1))
            if stretch:
                lb.grid(row=0, column=i, sticky="ew", padx=1)
                self.columnconfigure(i, weight=1, uniform="seg")
            else:
                lb.pack(side="left", padx=1)
            lb.bind("<Button-1>", lambda _e, v=value: variable.set(v))
            self.labels[value] = lb
        _trace(self, variable, self._draw)
        self._draw()

    def _draw(self) -> None:
        current = self.var.get()
        for value, lb in self.labels.items():
            if value == current:
                lb.configure(bg=Darkroom.segment_on, fg="#ffffff")
            else:
                lb.configure(bg=Darkroom.control, fg=Darkroom.secondary)


class PanelGroup(tk.Frame):
    """右側面板裡可收合的一組，對應 APU Astro 的 PanelGroup。收合狀態會記住。"""

    def __init__(self, master: tk.Widget, app: "ProcessingView", key: str, title: str, info: str | None = None):
        D = Darkroom
        super().__init__(master, bg=D.panel, highlightthickness=1, highlightbackground=D.separator)
        self.app, self.key = app, key
        header = tk.Frame(self, bg=D.group_header, height=app.px(34), cursor="hand2")
        header.pack(fill="x")
        header.pack_propagate(False)
        self.marker = tk.Frame(header, bg=D.group_header, width=app.px(2))  # 展開時亮起
        self.marker.pack(side="left", fill="y")
        self.chevron = tk.Label(header, font=app.fonts.small, fg=D.secondary, bg=D.group_header, width=2)
        self.chevron.pack(side="left", padx=(app.px(8), 0))
        title_label = tk.Label(header, text=title, font=app.fonts.bold, fg=D.label, bg=D.group_header)
        title_label.pack(side="left")
        if info:
            InfoButton(header, app, info).pack(side="right", padx=app.px(10))
        for w in (header, self.chevron, title_label):
            w.bind("<Button-1>", self.toggle)
        self.body = tk.Frame(self, bg=D.panel, padx=app.px(14), pady=app.px(10))
        self.expanded = app.panel_state.get(key, True)
        self._layout()
        self.pack(fill="x", padx=app.px(8), pady=(app.px(8), 0))

    def _layout(self) -> None:
        self.chevron.configure(text="▾" if self.expanded else "▸")
        self.marker.configure(bg=Darkroom.accent if self.expanded else Darkroom.group_header)
        if self.expanded:
            self.body.pack(fill="x")
        else:
            self.body.pack_forget()

    def toggle(self, _event: object = None) -> None:
        self.expanded = not self.expanded
        self._layout()
        self.app.panel_state[self.key] = self.expanded
        save_settings(panel=self.app.panel_state)


class InfoButton(tk.Label):
    """分組標題上的 ⓘ，點了才顯示說明，對應 APU Astro 的 InfoButton。"""

    def __init__(self, master: tk.Widget, app: "ProcessingView", text: str):
        super().__init__(master, text="ⓘ", font=app.fonts.ui, fg=Darkroom.secondary, bg=Darkroom.group_header,
                         cursor="hand2")
        self.app, self.text = app, text
        self.bind("<Button-1>", self._toggle)
        Tooltip(self, tr("gui.details"), app)

    def _toggle(self, _event: object = None) -> str:
        if self.app.popover_owner is self:
            self.app.close_popover()
        else:
            self.app.show_popover(self, self.text)
        return "break"  # 不要連帶收合分組


class Slider(tk.Canvas):
    """滑桿本體：細軌道、已填的一段用 accent、圓把手。可以點軌道、拖曳，取得焦點後用左右鍵一步一步調。
    範圍有正有負時從 0 的位置開始填，一眼看出往哪邊調。"""

    def __init__(self, master: tk.Widget, app: "ProcessingView", variable: tk.Variable, lo: float, hi: float,
                 step: float, bg: str):
        self.h = app.px(18)
        super().__init__(master, height=self.h, width=app.px(80), bg=bg, highlightthickness=0, bd=0, cursor="hand2",
                         takefocus=1)
        self.var, self.lo, self.hi, self.step = variable, lo, hi, step
        self.r = app.px(6)
        self.enabled, self._hot = True, False
        self._knobs: dict[tuple, ImageTk.PhotoImage] = {}
        self.bind("<Button-1>", self._press)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<Left>", lambda _e: self._nudge(-1))
        self.bind("<Right>", lambda _e: self._nudge(1))
        for seq, hot in (("<Enter>", True), ("<Leave>", False)):
            self.bind(seq, lambda _e, v=hot: self._set_hot(v))
        for seq in ("<FocusIn>", "<FocusOut>", "<Configure>"):
            self.bind(seq, lambda _e: self._draw())
        _trace(self, variable, self._draw)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        self.configure(cursor="hand2" if enabled else "arrow", takefocus=1 if enabled else 0)
        self._draw()

    def _set_hot(self, hot: bool) -> None:
        self._hot = hot
        self._draw()

    def _press(self, event: tk.Event) -> None:
        if self.enabled:
            self.focus_set()
            self._drag(event)

    def _drag(self, event: tk.Event) -> None:
        room = self.winfo_width() - 2 * self.r - 2
        if self.enabled and room > 0:
            self.set_value(self.lo + (event.x - self.r - 1) / room * (self.hi - self.lo))

    def _nudge(self, direction: int) -> None:
        if self.enabled:
            self.set_value(float(self.var.get()) + direction * self.step)

    def set_value(self, value: float) -> None:
        """對齊到刻度、限制在範圍內；值沒變就不寫（寫入會觸發存設定）。"""
        value = round(min(self.hi, max(self.lo, round(value / self.step) * self.step)), 6)
        if abs(value - float(self.var.get())) > 1e-9:
            self.var.set(value)

    def _draw(self) -> None:
        D = Darkroom
        try:
            value = float(self.var.get())
        except (tk.TclError, ValueError):
            value = self.lo
        w, y, r = self.winfo_width(), self.h // 2, self.r
        f = min(1.0, max(0.0, (value - self.lo) / (self.hi - self.lo)))
        x = round(1 + r + f * (w - 2 * r - 2))
        self.delete("all")
        self.create_rectangle(1, y - 1, w - 1, y + 1, fill=D.control, outline="")
        zero = 1
        if self.lo < 0 < self.hi:
            zero = round(1 + r - self.lo / (self.hi - self.lo) * (w - 2 * r - 2))
            self.create_line(zero, y - r + 1, zero, y + r, fill=D.separator_strong)
        self.create_rectangle(min(zero, x), y - 1, max(zero, x), y + 1, outline="",
                              fill=D.accent if self.enabled else D.separator_strong)
        focus = self.enabled and (self._hot or self.focus_get_safe() is self)
        key = (self.enabled, focus)
        if key not in self._knobs:
            ring = D.accent if focus else (D.label if self.enabled else D.disabled)
            core = D.label if self.enabled else D.disabled

            def draw(d: ImageDraw.ImageDraw, k: int) -> None:
                n = (2 * r + 1) * k - 1
                d.ellipse((0, 0, n, n), fill=ring)
                d.ellipse((2 * k, 2 * k, n - 2 * k, n - 2 * k), fill=str(self.cget("bg")))
                d.ellipse((3.5 * k, 3.5 * k, n - 3.5 * k, n - 3.5 * k), fill=core)

            self._knobs[key] = smooth(self, 2 * r + 1, 2 * r + 1, str(self.cget("bg")), draw)
        self.create_image(x, y, image=self._knobs[key])

    def focus_get_safe(self) -> tk.Misc | None:
        try:
            return self.focus_get()
        except (KeyError, tk.TclError):  # 焦點在 ttk 下拉清單時 Tk 會查不到元件
            return None


class ParameterSlider(tk.Frame):
    """滑桿列：標題、目前的值（等寬數字）、滑桿，對應 APU Astro 的 ParameterSlider。"""

    def __init__(self, master: tk.Widget, app: "ProcessingView", title: str, variable: tk.Variable, lo: float, hi: float,
                 fmt: Callable[[float], str], step: float = 1.0):
        D = Darkroom
        super().__init__(master, bg=D.panel)
        self.var, self.fmt = variable, fmt
        head = tk.Frame(self, bg=D.panel)
        head.pack(fill="x")
        self.title = tk.Label(head, text=title, font=app.fonts.small, fg=D.secondary, bg=D.panel)
        self.title.pack(side="left")
        self.value = tk.Label(head, font=app.fonts.mono, fg=D.label, bg=D.panel)
        self.value.pack(side="right")
        self.scale = Slider(self, app, variable, lo, hi, step, D.panel)
        self.scale.pack(fill="x", pady=(app.px(2), 0))
        _trace(self, variable, self._refresh)
        self._refresh()

    def set_enabled(self, enabled: bool) -> None:
        self.scale.set_enabled(enabled)
        self.value.configure(fg=Darkroom.label if enabled else Darkroom.disabled)

    def _refresh(self) -> None:
        try:
            self.value.configure(text=self.fmt(float(self.var.get())))
        except (tk.TclError, ValueError):
            self.value.configure(text="—")


class ParameterToggle(tk.Frame):
    """開關列：標題填滿寬度，開關在右邊。"""

    def __init__(self, master: tk.Widget, app: "ProcessingView", title: str, variable: tk.BooleanVar, bg: str = Darkroom.panel):
        super().__init__(master, bg=bg)
        self.label = tk.Label(self, text=title, font=app.fonts.ui, fg=Darkroom.label, bg=bg, cursor="hand2")
        self.label.pack(side="left")
        self.switch = Switch(self, app, variable, bg)
        self.switch.pack(side="right")
        self.label.bind("<Button-1>", lambda _e: self.switch.enabled and variable.set(not variable.get()))

    def set_enabled(self, enabled: bool, forced_off: bool = False) -> None:
        self.switch.set_enabled(enabled, forced_off)
        self.label.configure(fg=Darkroom.label if enabled else Darkroom.disabled)


class MetricRow(tk.Frame):
    """唯讀的數值列，對應 APU Astro 的 MetricRow。"""

    def __init__(self, master: tk.Widget, app: "ProcessingView", title: str):
        D = Darkroom
        super().__init__(master, bg=D.panel)
        tk.Label(self, text=title, font=app.fonts.small, fg=D.secondary, bg=D.panel).pack(side="left")
        self.value = tk.Label(self, text="—", font=app.fonts.mono, fg=D.label, bg=D.panel)
        self.value.pack(side="right")
        self.pack(fill="x", pady=app.px(1))

    def set(self, text: str) -> None:
        self.value.configure(text=text)


def _icon_rotate(d: ImageDraw.ImageDraw, u: float, c: str, left: bool) -> None:
    n = max(1, round(1.6 * u))
    d.arc((4 * u, 5 * u, 20 * u, 21 * u), *((180, 420) if left else (120, 360)), fill=c, width=n)
    x = 4 if left else 20
    d.polygon([v * u for v in (x - 4, 12.5, x + 4, 12.5, x, 18)], fill=c)


def _icon_flip(d: ImageDraw.ImageDraw, u: float, c: str, horizontal: bool) -> None:
    def pt(x: float, y: float) -> tuple[float, float]:
        return (x * u, y * u) if horizontal else (y * u, x * u)

    n = max(1, round(1.6 * u))
    d.polygon([pt(9, 5), pt(9, 19), pt(2, 19)], fill=c)
    d.line([pt(15, 5), pt(15, 19), pt(22, 19), pt(15, 5)], fill=c, width=n, joint="curve")
    for y in (2, 7, 12, 17):
        d.line([pt(12, y), pt(12, y + 3)], fill=c, width=max(1, round(u)))


ICONS = {"rotate_left": lambda d, u, c: _icon_rotate(d, u, c, True),
         "rotate_right": lambda d, u, c: _icon_rotate(d, u, c, False),
         "flip_h": lambda d, u, c: _icon_flip(d, u, c, True),
         "flip_v": lambda d, u, c: _icon_flip(d, u, c, False)}


class IconButton(ttk.Button):
    """只有圖示的按鈕；help 是它的名稱，滑鼠停一下會顯示。"""

    def __init__(self, master: tk.Widget, app: "ProcessingView", icon: str, help: str, command: Callable[[], None]):
        D, n = Darkroom, app.px(16)

        def draw(color: str) -> ImageTk.PhotoImage:
            img = Image.new("RGBA", (n * 4, n * 4), color + "00")       # 透明底：滑過、按下時跟著按鈕底色
            ICONS[icon](ImageDraw.Draw(img), n * 4 / 24, color)
            return ImageTk.PhotoImage(img.resize((n, n), Image.LANCZOS), master=master)

        self._images = draw(D.label), draw(D.disabled)
        super().__init__(master, image=(self._images[0], "disabled", self._images[1]), style="Icon.TButton",
                         command=command)
        Tooltip(self, help, app)


class StageTrack(tk.Canvas):
    """處理進度：每個步驟一格。做完的是深藍，正在做的亮起來，還沒做的是暗的。"""

    def __init__(self, master: tk.Widget, app: "ProcessingView", stages: tuple[str, ...], bg: str):
        self.cell, self.gap, self.h = app.px(24), app.px(3), app.px(6)
        super().__init__(master, width=len(stages) * (self.cell + self.gap) - self.gap, height=self.h, bg=bg,
                         highlightthickness=0, bd=0)
        self.stages = stages
        self.set(None)

    def set(self, stage: str | None) -> None:
        self._fill(self.stages.index(stage) if stage in self.stages else -1)

    def finish(self) -> None:
        self._fill(len(self.stages))

    def _fill(self, now: int) -> None:
        D = Darkroom
        self.delete("all")
        for i in range(len(self.stages)):
            x = i * (self.cell + self.gap)
            self.create_rectangle(x, 0, x + self.cell, self.h, outline="",
                                  fill=D.accent if i == now else D.segment_on if i < now else D.control)


class EmptySky(tk.Canvas):
    """還沒開檔時的畫面：一條拉伸曲線掃過星空，左邊還沒拉伸、星星很暗，越往右拉出越多星星；下面是直方圖。
    靜態的，視窗大小改變時重畫。"""

    def __init__(self, master: tk.Widget, app: "ProcessingView", title: str, hint: str, action: str,
                 command: Callable[[], None]):
        super().__init__(master, bg=Darkroom.canvas, highlightthickness=0, bd=0)
        self.app, self.title, self.hint = app, title, hint
        self.button = ttk.Button(self, text=action, style="Prominent.TButton", command=command)
        self._photo: ImageTk.PhotoImage | None = None
        self._job: str | None = None
        self.bind("<Configure>", lambda _e: self._schedule())

    def _schedule(self) -> None:
        if self._job is None:
            self._job = self.after_idle(self._draw)

    def _draw(self) -> None:
        self._job = None
        D, px = Darkroom, self.app.px
        w, h = self.winfo_width(), self.winfo_height()
        if w < 50 or h < 50:
            return
        pw, ph = min(w * 0.84, px(920)), min(h * 0.72, px(520))         # 座標框
        x0, y0 = (w - pw) / 2, (h - ph) / 2
        x1, y1 = x0 + pw, y0 + ph

        def curve(t: np.ndarray | float) -> np.ndarray | float:
            return 1 - (1 + 26 * np.asarray(t)) ** -0.62

        top = float(curve(1.0))

        def draw(d: ImageDraw.ImageDraw, k: int) -> None:
            rng = np.random.default_rng(1893)        # 固定的星星，換大小時不會跳
            shades = ("#111823", "#1c2532", "#2f4056", "#5d748f", "#b9cbe0")
            for x, y, m, r in rng.random((round(w * h / 1500), 4)):
                bright = m ** 2.2 * (0.12 + 1.25 * float(curve(x)) * x)      # 越右邊拉得越亮
                size = (0.35 + 1.1 * m ** 9) * k
                x, y = x * w * k, y * h * k
                d.ellipse((x - size, y - size, x + size, y + size), fill=shades[min(4, int(5 * bright))])
            n = 96                                   # 直方圖：天空的窄峰拖一條長尾巴
            t = (np.arange(n) + 0.5) / n
            hist = np.exp(-((t - 0.10) / 0.035) ** 2) + 0.34 * np.exp(-(t - 0.10) / 0.16) * (t > 0.10)
            hist = hist / hist.max() * ph * 0.26
            for i in range(n):
                a = x0 + pw * i / n
                d.rectangle((a * k, (y1 - hist[i]) * k, (a + pw / n - 1) * k, y1 * k), fill=D.group_header)
            d.line((x0 * k, y1 * k, x1 * k, y1 * k), fill=D.separator_strong, width=k)
            for i in range(41):                      # 刻度，每 5 格一條長的
                a, tick = x0 + pw * i / 40, px(9 if i % 5 == 0 else 4)
                d.line((a * k, y1 * k, a * k, (y1 + tick) * k), fill=D.separator_strong, width=k)
            for i in range(21):
                b, tick = y1 - ph * i / 20, px(9 if i % 5 == 0 else 4)
                d.line(((x0 - tick) * k, b * k, x0 * k, b * k), fill=D.separator_strong, width=k)
            for i in range(0, 60, 2):                # 沒有拉伸的樣子：對角虛線
                a, b = i / 60, (i + 1) / 60
                d.line(((x0 + pw * a) * k, (y1 - ph * a) * k, (x0 + pw * b) * k, (y1 - ph * b) * k),
                       fill=D.separator, width=k)
            t = np.linspace(0, 1, 240) ** 2
            pts = [(float((x0 + pw * a) * k), float((y1 - ph * v / top) * k)) for a, v in zip(t, curve(t))]
            d.line(pts, fill=D.accent, width=2 * k, joint="curve")
            a = 0.10                                 # 天空所在的位置
            ax, ay = (x0 + pw * a) * k, (y1 - ph * float(curve(a)) / top) * k
            for r, color in ((px(9), D.selected_step), (px(4), D.accent)):
                d.ellipse((ax - r * k, ay - r * k, ax + r * k, ay + r * k), fill=color)

        self._photo = smooth(self, w, h, D.canvas, draw, k=2)
        self.delete("all")
        self.create_image(0, 0, image=self._photo, anchor="nw")
        cx, cy = x0 + pw * 0.70, y0 + ph * 0.71        # 虛線下方的空白處
        self.create_text(cx, cy - px(44), text=self.title, font=self.app.fonts.hero, fill=D.label)
        self.create_text(cx, cy + px(12), text=self.hint, font=self.app.fonts.hero_sub, fill=D.secondary,
                         justify="center", width=pw * 0.60)
        self.create_window(cx, cy + px(68), window=self.button)


def setup_style(root: tk.Misc, px: Callable[[float], int], fonts: Fonts) -> None:
    """ttk 樣式。"""
    D = Darkroom
    style = ttk.Style(root)
    style.theme_use("clam")
    flat = {"bordercolor": D.separator_strong, "focuscolor": D.control}
    style.configure("Dark.TButton", background=D.control, foreground=D.label, lightcolor=D.control,
                    darkcolor=D.control, padding=(px(14), px(2)), width=0, anchor="center", font=fonts.ui, **flat)
    style.map("Dark.TButton",
              background=[("disabled", D.group_header), ("pressed", D.segment_on), ("active", D.hover)],
              lightcolor=[("disabled", D.group_header), ("active", D.hover)],
              darkcolor=[("disabled", D.group_header), ("active", D.hover)],
              bordercolor=[("disabled", D.separator), ("focus", D.accent), ("active", D.accent)],
              foreground=[("disabled", Darkroom.disabled)])
    style.configure("Prominent.TButton", background=D.prominent, foreground="white", lightcolor=D.prominent,
                    darkcolor=D.prominent, bordercolor=D.prominent, focuscolor=D.prominent,
                    padding=(px(14), px(2)), width=0, anchor="center", font=fonts.ui)
    style.map("Prominent.TButton",
              background=[("disabled", D.prominent_disabled), ("pressed", D.prominent_pressed), ("active", D.prominent_hover)],
              lightcolor=[("disabled", D.prominent_disabled), ("active", D.prominent_hover)],
              darkcolor=[("disabled", D.prominent_disabled), ("active", D.prominent_hover)],
              bordercolor=[("disabled", D.prominent_disabled), ("focus", D.label), ("active", D.accent)],
              foreground=[("disabled", D.secondary)])
    style.configure("Icon.TButton", background=D.control, lightcolor=D.control, darkcolor=D.control,
                    padding=(px(2), px(4)), width=0, anchor="center", **flat)
    style.map("Icon.TButton", **{k: style.map("Dark.TButton", k) for k in
                                 ("background", "lightcolor", "darkcolor", "bordercolor")})
    # 細捲軸：不要上下箭頭與握把的橫紋
    style.layout("Dark.Vertical.TScrollbar", [("Vertical.Scrollbar.trough", {"sticky": "ns", "children": [
        ("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])
    style.configure("Dark.Vertical.TScrollbar", background=D.control, troughcolor=D.chrome, bordercolor=D.chrome,
                    lightcolor=D.control, darkcolor=D.control, gripcount=0, arrowsize=px(9), width=px(9))
    style.map("Dark.Vertical.TScrollbar", background=[("active", D.separator_strong)])
    style.configure("Dark.TCombobox", fieldbackground=D.control, background=D.control, foreground=D.label,
                    arrowcolor=D.label, bordercolor=D.separator_strong, lightcolor=D.control, darkcolor=D.control,
                    selectbackground=D.control, selectforeground=D.label, padding=(px(6), px(2)))
    style.map("Dark.TCombobox", fieldbackground=[("readonly", D.control), ("disabled", D.panel)],
              bordercolor=[("focus", D.accent)],
              foreground=[("disabled", D.disabled)], selectbackground=[("readonly", D.control)])
    # 下拉清單本身是 Tk 的 Listbox
    root.option_add("*TCombobox*Listbox.background", D.group_header)
    root.option_add("*TCombobox*Listbox.foreground", D.label)
    root.option_add("*TCombobox*Listbox.selectBackground", D.selection)
    root.option_add("*TCombobox*Listbox.selectForeground", D.label)


def enable_dpi_awareness() -> None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass


def dark_title_bar(root: tk.Tk) -> None:
    """系統標題列也用深色（Windows 10 20H1 以後 / macOS），整個視窗才是一致的暗房。"""
    if sys.platform == "win32":
        try:
            import ctypes
            root.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
            value = ctypes.c_int(1)
            for attribute in (20, 19):
                if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(value),
                                                              ctypes.sizeof(value)) == 0:
                    break
        except (AttributeError, OSError):
            pass
    elif IS_MAC:
        try:
            root.tk.call("::tk::unsupported::MacWindowStyle", "appearance", root, "darkaqua")
        except tk.TclError:
            pass

