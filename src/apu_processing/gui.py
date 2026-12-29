"""視窗介面，APU Astro 系列同一套暗房介面：頂部列、中間影像、右側可收合參數面板、底部狀態列。

主畫面是 ProcessingView(tk.Frame)，不自己建立 tk.Tk()；gui.main() 才建立視窗、選單列與快捷鍵。
將來 APU Astro 整合 App 可以把 ProcessingView 當成一個分頁，用 open_image(path) 開檔。
對外：open_image(path)、open_images(paths)（好幾張單色 master 合成）、ask_open()、ask_save()、is_busy()、close()、
rebuild()（換語言後重建）。

處理流程：開檔 → 背景執行緒跑建議設定（大圖先用縮圖出快速預覽，再換完整結果）。之後改處理設定，停手 0.3 秒更新
整張的快速預覽與 1:1 小預覽（只處理那一小塊），按「套用到整張」才跑完整尺寸；小圖處理很快，直接跑完整的。
成品微調只重畫畫面，不重跑管線。
啟動：python -m apu_processing.gui [影像檔]
"""

from __future__ import annotations

import gc
import os
import queue
import sys
import threading
import time
import tkinter as tk
import traceback
import webbrowser
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable

import numpy as np
from PIL import Image, ImageTk

from . import __version__, compose, coverage, display, geometry, imageio, pipeline, recipe, stretch, update
from .canvas import ImageCanvas
from .curves import CurveEditor
from .darkroom import (IS_MAC, Darkroom, EmptySky, Fonts, IconButton, MetricRow, PanelGroup, ParameterSlider,
                       ParameterToggle, Segmented, StageTrack, Tooltip, dark_title_bar, enable_dpi_awareness,
                       setup_style)
from .detail import _block_mean
from .i18n import APP_NAME, LANGUAGES, Msg, get_language, set_language, tr
from .loupe import Loupe, Picture
from .progress import Cancelled
from .settings import load_settings, save_settings

ASSETS = Path(__file__).parent / "assets"
ICON = ASSETS / "app.ico"
LOGO = ASSETS / "icon_128.png"
STAGES = ("background", "color", "denoise", "detail", "stretch")   # 狀態列的五格
OPEN_SHORTCUT = "⌘O" if IS_MAC else "Ctrl+O"
DEBOUNCE_MS = 300
QUICK_DENOISE = 0.5          # 縮圖快速預覽的降噪強度上限
REGION_DEBOUNCE_MS = 150     # 小預覽換位置，停手多久才算
REGION_SLACK = 48            # 小預覽四周多算幾 px
QUICK_LIMIT = 1600           # 長邊超過這個就先出快速預覽


def _open_types() -> list[tuple[str, str]]:
    """開檔視窗的檔案類型（名稱跟著目前語言）。"""
    return [(tr("gui.filetype.images"), "*.fit *.fits *.fts *.tif *.tiff *.png *.recipe.json"),
            ("FITS", "*.fit *.fits *.fts"), (tr("gui.filetype.recipe"), "*.recipe.json"),
            (tr("gui.filetype.all"), "*")]


def _load(path: Path) -> tuple[np.ndarray, object]:
    """讀一張影像；還沒解拜耳的單張不處理（當成黑白會有棋盤格），說明要先疊圖。"""
    image, header = imageio.load_image(path)
    if imageio.is_undebayered(image, header):
        raise ValueError(Msg("msg.undebayered", name=path.name))
    return image, header


def _load_coverage(path: Path, given: Path | None) -> np.ndarray | None:
    """master 的覆蓋率（最多張數的幾成）；沒有或讀不了就是 None——覆蓋率只是輔助，不影響開檔。"""
    found = given if given is not None else coverage.find_for(path)
    if found is None:
        return None
    try:
        return coverage.load_fraction(found)
    except (OSError, ValueError):
        return None


def _compose_title(preset: str, stems: list[str], limit: int = 60) -> str:
    """合成時頂部的名稱：共同的檔名開頭只寫一次，例如 NGC2244_S、_H、_O →「SHO · NGC2244 (S + H + O)」。
    共同開頭只在分隔符號切（M42_Ha、M43_Ha 不會變成 M4）；太長就截斷（標籤不會自己縮短，會被切掉兩頭）。"""
    stems = list(dict.fromkeys(stems))
    common = os.path.commonprefix(stems) if len(stems) > 1 else ""
    cut = max(common.rfind(c) for c in " _-.") + 1
    head = common[:cut].rstrip(" _-.")
    if head:
        text = f"{preset} · {head} ({' + '.join(s[cut:] or s for s in stems)})"
    else:
        text = f"{preset} · {' + '.join(stems)}"
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _ellipsize(text: str, font: tk.font.Font, width: int) -> str:
    """放得進 width 像素就原樣；放不下從後面截掉、加「…」（最少留一個字）。"""
    if font.measure(text) <= width:
        return text
    lo, hi = 1, len(text)
    while lo < hi:                          # 最長的、加上「…」還放得下的前段
        mid = (lo + hi + 1) // 2
        if font.measure(text[:mid].rstrip() + "…") <= width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + "…"


def _for_quick(settings: pipeline.ProcessingSettings) -> pipeline.ProcessingSettings:
    """拿縮圖從頭處理時的設定：縮圖的噪聲已經小了，再照高強度降噪會讓拉伸過頭，跟完整結果差很多。"""
    if settings.denoise.amount <= QUICK_DENOISE:
        return settings
    return replace(settings, denoise=replace(settings.denoise, amount=QUICK_DENOISE))


class _Job:
    """背景工作：一次處理請求。cancel 設起來就停；generation 較舊的結果丟掉。"""

    def __init__(self, generation: int):
        self.generation = generation
        self.cancelled = threading.Event()


class ProcessingView(tk.Frame):
    def __init__(self, parent: tk.Misc, root: tk.Tk, *,
                 on_language: Callable[[str], None] | None = None, show_language: bool = True):
        """on_language：按下頂部列的語言切換時呼叫（由外面換語言、重建 View 與選單列）；
        沒給就自己換語言並 rebuild()。show_language=False 時頂部列不顯示語言切換。"""
        super().__init__(parent, bg=Darkroom.canvas)
        self.root = root
        self.on_language = on_language
        self.show_language = show_language
        self.path: Path | None = None
        self.header = None
        self.loaded: np.ndarray | None = None          # 原始檔（未裁切旋轉）
        self.loaded_display: np.ndarray | None = None
        self.geometry = geometry.Geometry()
        self.source: np.ndarray | None = None
        self.original_display: np.ndarray | None = None
        self.current: pipeline.Result | None = None
        self.current_is_full = False
        self.previous_display: np.ndarray | None = None
        # 套用過的整張結果與它的設定；current 是畫面上的（可能是快速預覽）
        self.result: pipeline.Result | None = None
        self.applied: pipeline.ProcessingSettings | None = None
        self.preview_job: _Job | None = None           # 有未套用的變更時：整張快速預覽
        self.region_job: _Job | None = None            # 小預覽
        self.overview: pipeline.Result | None = None   # 用留下的抽樣畫的整張預覽（跟完整結果的亮度一致）
        self.region_for: tuple | None = None           # 小預覽算好的是哪個設定
        self._region_debounce: str | None = None
        self._save_after: Path | None = None           # 套用完要存的檔案
        self._busy_lock = threading.Lock()             # processor 一次只給一個執行緒用
        self.processor = pipeline.Processor(track=True)
        self.quick = pipeline.Processor()
        self.quick_factor = 1
        self.generation = 0
        self.job: _Job | None = None
        self.events: queue.Queue = queue.Queue()
        self.popover: tk.Toplevel | None = None
        self.popover_owner: tk.Widget | None = None
        self._debounce: str | None = None
        self._status_key = ("gui.status.start", {})
        # 多濾鏡合成：開了好幾張單色 master 時才有
        self.composer: compose.Composer | None = None
        self.compose_settings: compose.ComposeSettings | None = None
        self.compose_paths: list[Path] = []
        self.compose_filters: list[str] = []
        self.compose_token = 0
        self._compose_debounce: str | None = None
        # 疊圖覆蓋率（最多張數的幾成，原始檔方向）與依它建議的裁切框（原始檔座標）；沒有覆蓋率圖就是 None
        self.coverage: np.ndarray | None = None
        self.coverage_box: tuple[int, int, int, int] | None = None
        # 新版本：check_for_updates() 查到比目前新的版本時才有，頂部版號旁邊出現下載鍵
        self.update_info: update.Update | None = None

        st = load_settings()
        self.panel_state: dict[str, bool] = dict(st.get("panel", {}))
        self.settings = pipeline.ProcessingSettings.from_dict(st.get("processing", {}))
        self.adjust = display.DisplayAdjustments.from_dict(st.get("display", {}))
        self._make_vars()

        self._scale = root.winfo_fpixels("1i") / 96.0
        self.fonts = Fonts(root)
        setup_style(root, self.px, self.fonts)
        # 這個 View 專用的事件標籤：加在自己底下每個元件上，不用 bind_all，
        # 跟別的畫面放在同一個視窗時（整合版的分頁）不會互相搶事件
        self._tag = f"ApuProcessingView{id(self)}"
        self.bind_class(self._tag, "<Button-1>", self._maybe_close_popover, add="+")
        self.bind_class(self._tag, "<Escape>", lambda _e: self.close_popover())
        self.bind_class(self._tag, "<MouseWheel>", self._scroll_panel, add="+")
        self._build()
        self._poll_job = self.after(50, self._poll)

    # ------------------------------------------------------------------ 共用（暗房元件會呼叫）

    def px(self, v: float) -> int:
        return int(round(v * self._scale))

    def last_dir(self) -> str:
        return str(self.path.parent) if self.path else load_settings().get("last_dir", "")

    def show_popover(self, owner: tk.Widget, text: str) -> None:
        D = Darkroom
        self.close_popover()
        top = tk.Toplevel(self.root)
        top.overrideredirect(True)
        top.configure(bg=D.separator)
        tk.Label(top, text=text, font=self.fonts.ui, fg=D.label, bg=D.group_header, justify="left",
                 wraplength=self.px(360), padx=self.px(16), pady=self.px(14)).pack(padx=1, pady=1)
        top.update_idletasks()
        x = owner.winfo_rootx() - top.winfo_reqwidth() - self.px(8)
        y = owner.winfo_rooty() - self.px(6)
        top.geometry(f"+{max(x, self.root.winfo_rootx())}+{y}")
        self.popover, self.popover_owner = top, owner

    def close_popover(self) -> None:
        if self.popover is not None:
            try:
                self.popover.destroy()
            except tk.TclError:
                pass
        self.popover, self.popover_owner = None, None

    def _maybe_close_popover(self, event: tk.Event) -> None:
        if self.popover is None or event.widget is self.popover_owner:
            return
        try:
            if str(event.widget).startswith(str(self.popover)):
                return
        except (tk.TclError, AttributeError):
            pass
        self.close_popover()

    # ------------------------------------------------------------------ 變數

    def _make_vars(self) -> None:
        s, a = self.settings, self.adjust
        self.lang_var = tk.StringVar(value=get_language())
        self.view_var = tk.StringVar(value="current")
        # 選單「開啟時檢查新版本」（獨立版的說明選單用）
        self.update_check_var = tk.BooleanVar(value=update.enabled())
        self.update_check_var.trace_add("write", lambda *_: self.set_update_check(bool(self.update_check_var.get())))
        self.v = {
            "background_enabled": tk.BooleanVar(value=s.background_enabled),
            "color_enabled": tk.BooleanVar(value=s.color_enabled),
            "denoise_enabled": tk.BooleanVar(value=s.denoise_enabled),
            "denoise": tk.DoubleVar(value=round(s.denoise.amount * 100)),
            "detail_enabled": tk.BooleanVar(value=s.detail_enabled),
            "stars": tk.DoubleVar(value=round(s.detail.star_reduction * 100)),
            "sharpen": tk.DoubleVar(value=round(s.detail.sharpen * 100)),
            "stretch": tk.DoubleVar(value=round(s.stretch.strength * 100)),
            "sky": tk.DoubleVar(value=round(s.stretch.background * 1000) / 10),
            "linked": tk.BooleanVar(value=s.stretch.linked),
            "bg_color": tk.DoubleVar(value=round(s.stretch.background_color * 100)),
        }
        self.d = {
            "exposure": tk.DoubleVar(value=round(a.exposure * 100)),
            "contrast": tk.DoubleVar(value=round(a.contrast * 100)),
            "saturation": tk.DoubleVar(value=round(a.saturation * 100)),
            "green_removal": tk.DoubleVar(value=round(a.green_removal * 100)),
        }
        # 合成模式的組合與校色開關（校色另外一個變數：窄帶預設關閉，不改到單張影像的設定）
        self.compose_preset_var = tk.StringVar(value="HOO")
        self.compose_color_var = tk.BooleanVar(value=False)
        self.compose_palette_var = tk.DoubleVar(value=0)
        # 每個通道的強度：組合最多 3 個通道，固定 3 個變數重複使用（Tk 變數丟掉後可能在背景執行緒被回收）
        self.compose_strength_vars = [tk.DoubleVar(value=100) for _ in range(3)]
        for var in self.compose_strength_vars:
            var.trace_add("write", lambda *_: self._compose_changed())
        self.compose_preset_var.trace_add("write", lambda *_: self.root.after_idle(self._compose_preset_changed))
        self.compose_color_var.trace_add("write", lambda *_: self._processing_changed())
        self.compose_palette_var.trace_add("write", lambda *_: self._processing_changed())
        for var in self.v.values():
            var.trace_add("write", lambda *_: self._processing_changed())
        for var in self.d.values():
            var.trace_add("write", lambda *_: self._display_changed())
        self.view_var.trace_add("write", lambda *_: self._show_view())
        # 等點擊處理完才重建（切換鈕本身會被 destroy）
        self.lang_var.trace_add("write", lambda *_: self.root.after_idle(self._language_clicked))

    def _settings_from_vars(self) -> pipeline.ProcessingSettings:
        v, s = self.v, self.settings
        return replace(
            s,
            background_enabled=bool(v["background_enabled"].get()),
            color_enabled=bool(v["color_enabled"].get()),
            denoise_enabled=bool(v["denoise_enabled"].get()),
            denoise=replace(s.denoise, amount=float(v["denoise"].get()) / 100),
            detail_enabled=bool(v["detail_enabled"].get()),
            detail=replace(s.detail, star_reduction=float(v["stars"].get()) / 100,
                           sharpen=float(v["sharpen"].get()) / 100),
            stretch=replace(s.stretch, strength=float(v["stretch"].get()) / 100,
                            background=float(v["sky"].get()) / 100, linked=bool(v["linked"].get()),
                            background_color=float(v["bg_color"].get()) / 100),
        )

    def _adjust_from_vars(self) -> display.DisplayAdjustments:
        d = self.d
        return display.DisplayAdjustments(
            exposure=float(d["exposure"].get()) / 100, contrast=float(d["contrast"].get()) / 100,
            saturation=float(d["saturation"].get()) / 100, green_removal=float(d["green_removal"].get()) / 100,
            curves=self.adjust.curves)

    def _load_vars(self, s: pipeline.ProcessingSettings, a: display.DisplayAdjustments) -> None:
        """一次改很多變數時先暫停自動更新，改完再排一次。"""
        self._suspend = True
        try:
            v, d = self.v, self.d
            v["background_enabled"].set(s.background_enabled)
            v["color_enabled"].set(s.color_enabled)
            v["denoise_enabled"].set(s.denoise_enabled)
            v["denoise"].set(round(s.denoise.amount * 100))
            v["detail_enabled"].set(s.detail_enabled)
            v["stars"].set(round(s.detail.star_reduction * 100))
            v["sharpen"].set(round(s.detail.sharpen * 100))
            v["stretch"].set(round(s.stretch.strength * 100))
            v["sky"].set(round(s.stretch.background * 1000) / 10)
            v["linked"].set(s.stretch.linked)
            v["bg_color"].set(round(s.stretch.background_color * 100))
            d["exposure"].set(round(a.exposure * 100))
            d["contrast"].set(round(a.contrast * 100))
            d["saturation"].set(round(a.saturation * 100))
            d["green_removal"].set(round(a.green_removal * 100))
            self.adjust = a
            if hasattr(self, "curve_editor"):
                self.curve_editor.set_curves(a.curves)
        finally:
            self._suspend = False
        self._processing_changed()
        self._display_changed()

    _suspend = False

    # ------------------------------------------------------------------ 版面

    def _build(self) -> None:
        self._build_top_bar()
        self._build_status_bar()
        body = tk.Frame(self, bg=Darkroom.canvas)
        body.pack(fill="both", expand=True)
        self._build_panel(body)
        self._build_panel_handle(body)
        area = tk.Frame(body, bg=Darkroom.canvas)
        area.pack(side="left", fill="both", expand=True)
        self.canvas = ImageCanvas(area, on_zoom=lambda _z: self._refresh_summary())
        self.canvas.on_crop_change = self._refresh_all
        self.canvas.on_hover = self._refresh_summary
        self.canvas.on_click = lambda x, y: self.loupe.look_at(x, y)
        self.canvas.pack(fill="both", expand=True)
        self.empty = EmptySky(area, self, APP_NAME, tr("gui.empty.hint"),
                              f"{tr('gui.btn.open')}  {OPEN_SHORTCUT}", self.ask_open)
        self._tag_widgets(self)
        self._refresh_all()

    def _tag_widgets(self, widget: tk.Misc) -> None:
        """把這個 View 的事件標籤加到自己和底下每個元件（放在 'all' 之前；重建介面後要再做一次）。"""
        tags = list(widget.bindtags())
        if self._tag not in tags:
            tags.insert(max(0, len(tags) - 1), self._tag)
            widget.bindtags(tuple(tags))
        for child in widget.winfo_children():
            if not isinstance(child, tk.Toplevel):
                self._tag_widgets(child)

    def _build_top_bar(self) -> None:
        D = Darkroom
        bar = tk.Frame(self, bg=D.chrome, height=self.px(D.top_bar_height))
        bar.pack(fill="x")
        bar.pack_propagate(False)
        tk.Frame(self, bg=D.separator, height=1).pack(fill="x")
        identity = tk.Frame(bar, bg=D.chrome)
        identity.pack(side="left", padx=(self.px(14), 0))
        if LOGO.is_file():
            with Image.open(LOGO) as im:
                n = self.px(26)
                self._logo = ImageTk.PhotoImage(im.convert("RGBA").resize((n, n), Image.LANCZOS), master=self)
            tk.Label(identity, image=self._logo, bg=D.chrome, bd=0).pack(side="left", padx=(0, self.px(9)))
        tk.Label(identity, text=APP_NAME, font=self.fonts.title, fg=D.label, bg=D.chrome).pack(side="left")
        badge = tk.Frame(identity, bg=D.separator_strong, padx=1, pady=1)
        badge.pack(side="left", padx=(self.px(7), 0))
        version = tk.Label(badge, text=f"v{__version__}", font=self.fonts.badge, fg=D.secondary, bg=D.chrome,
                           padx=self.px(4), cursor="hand2")
        version.pack()
        # 版號按一下：要不要檢查新版本、下載頁面（Windows 沒有選單列；Mac 另外在「說明」選單）
        version.bind("<Button-1>", self._version_menu)
        Tooltip(version, tr("gui.version.help"), self)
        # 有新版才出現：跟版號同樣的小框（藍色），按一下用瀏覽器下載
        self.update_badge = tk.Frame(identity, bg=D.accent, padx=1, pady=1, cursor="hand2")
        self.update_label = tk.Label(self.update_badge, font=self.fonts.badge, fg=D.accent, bg=D.chrome,
                                     padx=self.px(4), cursor="hand2")
        self.update_label.pack()
        for w in (self.update_badge, self.update_label):
            w.bind("<Button-1>", lambda _e: self.open_update())
        self.update_label.bind("<Enter>", lambda _e: self.update_label.configure(bg=D.hover))
        self.update_label.bind("<Leave>", lambda _e: self.update_label.configure(bg=D.chrome))
        self._update_tooltip = Tooltip(self.update_label, "", self)
        self._show_update(self.update_info)

        actions = tk.Frame(bar, bg=D.chrome)
        actions.pack(side="right", padx=(0, self.px(14)))
        if self.show_language:
            Segmented(actions, self, [("zh", "繁中"), ("en", "EN")], self.lang_var).pack(side="left")
            tk.Frame(actions, bg=D.separator, width=1, height=self.px(18)).pack(side="left", padx=self.px(10))
        self.open_btn = ttk.Button(actions, text=tr("gui.btn.open"), style="Dark.TButton", command=self.ask_open)
        self.open_btn.pack(side="left")
        Tooltip(self.open_btn, tr("gui.btn.open.help", shortcut=OPEN_SHORTCUT), self)
        self.save_btn = ttk.Button(actions, text=tr("gui.btn.save"), style="Dark.TButton", command=self.ask_save)
        self.save_btn.pack(side="left", padx=(self.px(6), 0))
        Tooltip(self.save_btn, tr("gui.btn.save.help"), self)
        self.auto_btn = ttk.Button(actions, text=tr("gui.btn.recommended"), style="Dark.TButton",
                                   command=self.apply_recommended)
        self.auto_btn.pack(side="left", padx=(self.px(6), 0))
        Tooltip(self.auto_btn, tr("gui.btn.recommended.help"), self)

        # 中間：比較切換與檔名
        middle = tk.Frame(bar, bg=D.chrome)
        middle.pack(side="left", expand=True, padx=(self.px(12), 0))
        self.view_seg = Segmented(middle, self, [("original", tr("gui.view.original")),
                                                 ("previous", tr("gui.view.previous")),
                                                 ("current", tr("gui.view.current")),
                                                 ("compare", tr("gui.view.compare"))], self.view_var)
        Tooltip(self.view_seg.labels["compare"], tr("gui.view.compare.help"), self)
        self.view_seg.pack(side="left")
        self.doc_title = tk.Label(middle, font=self.fonts.target, fg=D.secondary, bg=D.chrome)
        self.doc_title.pack(side="left", padx=self.px(14))
        # 檔名放不下時從後面截掉加「…」（標籤不會自己縮，放不下會兩頭被切掉）
        self._top_parts = (bar, identity, actions)
        bar.bind("<Configure>", lambda _e: self._fit_doc_title())

    def _build_status_bar(self) -> None:
        D = Darkroom
        bar = tk.Frame(self, bg=D.chrome, height=self.px(D.status_bar_height))
        bar.pack(side="bottom", fill="x")
        bar.pack_propagate(False)
        tk.Frame(self, bg=D.separator, height=1).pack(side="bottom", fill="x")
        self.progress = StageTrack(bar, self, STAGES, D.chrome)
        self.progress.pack(side="left", padx=(self.px(14), 0))
        zooms = tk.Frame(bar, bg=D.chrome)
        zooms.pack(side="right", padx=(0, self.px(8)))
        mod = "⌘" if IS_MAC else "Ctrl+"
        for key, shortcut, command in (("gui.menu.fit", "0", lambda: self.canvas.fit()),
                                       ("gui.menu.actual", "1", lambda: self.canvas.set_zoom(1.0))):
            b = tk.Label(zooms, text=tr(key), font=self.fonts.small, fg=D.secondary, bg=D.chrome, cursor="hand2",
                         padx=self.px(7))
            b.pack(side="left", fill="y")
            b.bind("<Button-1>", lambda _e, c=command: c())
            b.bind("<Enter>", lambda _e, b=b: b.configure(fg=D.label, bg=D.control))
            b.bind("<Leave>", lambda _e, b=b: b.configure(fg=D.secondary, bg=D.chrome))
            Tooltip(b, mod + shortcut, self)
        self.summary = tk.Label(bar, font=self.fonts.small, fg=D.label, bg=D.chrome)
        self.summary.pack(side="right", padx=self.px(8))
        self.status = tk.Label(bar, font=self.fonts.small, fg=D.secondary, bg=D.chrome, anchor="w")
        self.status.pack(side="left", fill="x", expand=True, padx=self.px(8))

    def _panel_width(self) -> float:
        """右側面板寬度（未乘縮放），拖曳調整過的記在設定檔 panel_width。"""
        D = Darkroom
        try:
            w = float(load_settings().get("panel_width", D.panel_width))
        except (TypeError, ValueError):
            w = D.panel_width
        return max(D.panel_width, min(D.panel_max, w))

    def set_panel_width(self, width: float, save: bool = True) -> None:
        width = max(Darkroom.panel_width, min(Darkroom.panel_max, float(width)))
        self.panel_outer.configure(width=self.px(width))
        if save:
            save_settings(panel_width=round(width))

    def _build_panel_handle(self, body: tk.Frame) -> None:
        """面板左邊的分隔線，可以拖曳調整面板寬度；雙擊回到預設。"""
        D = Darkroom
        handle = tk.Frame(body, bg=D.chrome, width=self.px(5), cursor="sb_h_double_arrow")
        handle.pack(side="right", fill="y")
        tk.Frame(handle, bg=D.separator, width=1).pack(side="left", fill="y")
        state = {"width": self._panel_width()}

        def drag(e: tk.Event) -> None:
            right = self.panel_outer.winfo_rootx() + self.panel_outer.winfo_width()
            room = (body.winfo_width() - self.px(400)) / self._scale        # 至少留 400 px 給影像
            state["width"] = min((right - e.x_root) / self._scale, max(D.panel_width, room))
            self.set_panel_width(state["width"], save=False)

        def reset(_event: tk.Event) -> None:
            state["width"] = D.panel_width
            self.set_panel_width(D.panel_width)

        handle.bind("<B1-Motion>", drag)
        handle.bind("<ButtonRelease-1>", lambda _e: self.set_panel_width(state["width"]))
        handle.bind("<Double-Button-1>", reset)
        handle.bind("<Enter>", lambda _e: handle.configure(bg=D.separator_strong))
        handle.bind("<Leave>", lambda _e: handle.configure(bg=D.chrome))

    def _version_menu(self, event: tk.Event) -> None:
        D = Darkroom
        menu = tk.Menu(self, tearoff=False, bg=D.group_header, fg=D.label, activebackground=D.selection,
                       activeforeground=D.label, selectcolor=D.accent, bd=0, font=self.fonts.ui)
        menu.add_checkbutton(label=tr("gui.menu.check_updates"), variable=self.update_check_var)
        menu.add_command(label=tr("gui.menu.releases"), command=lambda: webbrowser.open(update.RELEASES_URL))
        menu.tk_popup(event.x_root, event.y_root)

    def _slider(self, parent: tk.Frame, key: str, variable: tk.Variable, lo: float, hi: float,
                fmt: Callable[[float], str], step: float = 1) -> ParameterSlider:
        """滑桿列，滑鼠停在上面有說明（gui.tip.*）。"""
        s = ParameterSlider(parent, self, tr(f"gui.slider.{key}"), variable, lo, hi, fmt, step)
        s.pack(fill="x", pady=(0, self.px(6)))
        Tooltip(s, tr(f"gui.tip.{key}"), self)
        return s

    def _toggle(self, parent: tk.Frame, key: str, variable: tk.BooleanVar, top: int = 2) -> None:
        t = ParameterToggle(parent, self, tr(f"gui.toggle.{key}"), variable)
        t.pack(fill="x", pady=(self.px(top), self.px(4)))
        Tooltip(t, tr(f"gui.tip.{key}"), self)

    def _build_panel(self, body: tk.Frame) -> None:
        D = Darkroom
        outer = self.panel_outer = tk.Frame(body, bg=D.chrome, width=self.px(self._panel_width()))
        outer.pack(side="right", fill="y")
        outer.pack_propagate(False)
        # 小預覽固定在最上面，不跟著下面的參數捲動
        group = PanelGroup(outer, self, "loupe", tr("gui.group.loupe"), tr("gui.group.loupe.info"))
        group.body.configure(padx=0, pady=0)
        self.loupe = Loupe(group.body, self, self.px(230), self._loupe_moved)
        self.loupe.pack(fill="x")
        self.apply_btn = ttk.Button(outer, text=tr("gui.btn.apply_all"), style="Prominent.TButton",
                                    command=self.apply_changes)
        self.apply_btn.pack(fill="x", padx=self.px(8), pady=self.px(8))
        Tooltip(self.apply_btn, tr("gui.btn.apply_all.help"), self)
        tk.Frame(outer, bg=D.separator, height=1).pack(fill="x")
        canvas = tk.Canvas(outer, bg=D.chrome, highlightthickness=0, bd=0)
        scrollbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview, style="Dark.Vertical.TScrollbar")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        panel = tk.Frame(canvas, bg=D.chrome)
        window = canvas.create_window((0, 0), window=panel, anchor="nw")
        self.panel_canvas = canvas

        def relayout(_event: object = None) -> None:
            scrolls = panel.winfo_reqheight() > canvas.winfo_height() > 1
            # 捲軸放在卡片右邊的留白裡，上下兩區的卡片才會一樣寬
            canvas.itemconfigure(window, width=outer.winfo_width() if scrolls else canvas.winfo_width())
            canvas.configure(scrollregion=(0, 0, 0, panel.winfo_reqheight()))
            if scrolls:
                scrollbar.pack(side="right", fill="y", before=canvas)
            else:
                scrollbar.pack_forget()
                canvas.yview_moveto(0)

        panel.bind("<Configure>", relayout)
        canvas.bind("<Configure>", relayout)
        self._relayout_panel = relayout
        pct = lambda v: f"{v:.0f}%"  # noqa: E731
        signed = lambda v: f"{v:+.0f}"  # noqa: E731

        if self.composer is not None:
            self._build_compose_group(panel, pct)

        group = PanelGroup(panel, self, "info", tr("gui.group.info"), tr("gui.group.info.info"))
        self.metrics = {k: MetricRow(group.body, self, tr(f"gui.metric.{k}")) for k in ("size", "noise", "color")}
        grid = tk.Frame(group.body, bg=D.panel)
        grid.pack(fill="x", pady=(self.px(8), 0))
        self.geometry_buttons = []
        for i, (icon, cmd) in enumerate((("rotate_left", lambda: self.rotate(1)),
                                         ("rotate_right", lambda: self.rotate(-1)),
                                         ("flip_h", lambda: self.flip(True)),
                                         ("flip_v", lambda: self.flip(False)))):
            b = IconButton(grid, self, icon, tr(f"gui.btn.{icon}"), cmd)
            b.grid(row=0, column=i, sticky="ew", padx=(self.px(4) if i else 0, 0))
            grid.columnconfigure(i, weight=1, uniform="g")
            self.geometry_buttons.append(b)
        row = tk.Frame(group.body, bg=D.panel)
        row.pack(fill="x", pady=(self.px(4), 0))
        self.crop_btn = ttk.Button(row, text=tr("gui.btn.crop"), style="Dark.TButton", command=self.toggle_crop)
        self.crop_btn.pack(side="left", fill="x", expand=True)
        Tooltip(self.crop_btn, tr("gui.btn.crop.help"), self)
        self.apply_crop_btn = ttk.Button(row, text=tr("gui.btn.apply_crop"), style="Prominent.TButton",
                                         command=self.apply_crop)
        self.apply_crop_btn.pack(side="left", padx=(self.px(4), 0))
        self.reset_geo_btn = ttk.Button(row, text=tr("gui.btn.reset_geometry"), style="Dark.TButton",
                                        command=self.reset_geometry)
        self.reset_geo_btn.pack(side="right", fill="x", expand=True, padx=(self.px(4), 0))
        Tooltip(self.reset_geo_btn, tr("gui.btn.reset_geometry.help"), self)
        self.suggest_crop_btn = ttk.Button(group.body, text=tr("gui.btn.suggest_crop"), style="Dark.TButton",
                                           command=self.suggest_crop)
        self.suggest_crop_btn.pack(fill="x", pady=(self.px(4), 0))
        Tooltip(self.suggest_crop_btn, tr("gui.btn.suggest_crop.help"), self)

        group = PanelGroup(panel, self, "processing", tr("gui.group.processing"), tr("gui.group.processing.info"))
        v = self.v
        self._toggle(group.body, "background", v["background_enabled"])
        self._toggle(group.body, "color", self.compose_color_var if self.composer is not None else v["color_enabled"])
        self._toggle(group.body, "denoise_on", v["denoise_enabled"])
        self.denoise_slider = self._slider(group.body, "denoise", v["denoise"], 0, 100, pct)
        self._toggle(group.body, "detail", v["detail_enabled"], 6)
        self.stars_slider = self._slider(group.body, "stars", v["stars"], 0, 100, pct)
        self.sharpen_slider = self._slider(group.body, "sharpen", v["sharpen"], 0, 100, pct)

        group = PanelGroup(panel, self, "stretch", tr("gui.group.stretch"), tr("gui.group.stretch.info"))
        self._slider(group.body, "stretch", v["stretch"], 0, 100, pct)
        self._slider(group.body, "sky", v["sky"], 2, 30, lambda x: f"{x:.1f}%", 0.5)
        self._slider(group.body, "bg_color", v["bg_color"], 0, 100, pct)
        self._toggle(group.body, "linked", v["linked"])

        group = PanelGroup(panel, self, "finishing", tr("gui.group.finishing"), tr("gui.group.finishing.info"))
        for key, lo, hi, fmt in (("exposure", -100, 100, signed), ("contrast", -100, 100, signed),
                                 ("saturation", 0, 200, pct), ("green_removal", 0, 100, pct)):
            self._slider(group.body, key, self.d[key], lo, hi, fmt)
        tk.Label(group.body, text=tr("gui.curves"), font=self.fonts.small, fg=D.secondary, bg=D.panel).pack(
            anchor="w", pady=(self.px(6), self.px(3)))
        self.curve_editor = CurveEditor(group.body, self, self._curves_changed)
        self.curve_editor.set_curves(self.adjust.curves)
        self.curve_editor.pack(fill="x")
        row = tk.Frame(group.body, bg=D.panel)
        row.pack(fill="x", pady=(self.px(6), 0))
        ttk.Button(row, text=tr("gui.btn.reset_curve"), style="Dark.TButton",
                   command=self.curve_editor.reset_channel).pack(side="left")
        ttk.Button(row, text=tr("gui.btn.reset_finishing"), style="Dark.TButton",
                   command=self.reset_finishing).pack(side="left", padx=(self.px(6), 0))

    def _build_compose_group(self, panel: tk.Frame, pct: Callable[[float], str]) -> None:
        D = Darkroom
        s = self.compose_settings
        group = PanelGroup(panel, self, "compose", tr("gui.group.compose"), tr("gui.group.compose.info"))
        Segmented(group.body, self, [(p, p) for p in compose.PRESETS], self.compose_preset_var, stretch=True).pack(
            fill="x")
        choices = [self._compose_source_label(i) for i in range(len(self.compose_paths))] + [tr("gui.compose.none")]
        weights = dict(compose.PRESETS[s.preset])
        self.compose_combos = []
        for i, ch in enumerate(s.channels):
            target = "+".join(c for c, w in zip("RGB", weights[ch.role]) if w)
            tk.Label(group.body, text=f"{ch.role} → {target}", font=self.fonts.bold, fg=D.label, bg=D.panel).pack(
                anchor="w", pady=(self.px(10), self.px(3)))
            combo = ttk.Combobox(group.body, state="readonly", style="Dark.TCombobox", font=self.fonts.small,
                                 values=choices)
            combo.current(ch.source if ch.source >= 0 else len(choices) - 1)
            combo.bind("<<ComboboxSelected>>", lambda _e, k=i, cb=combo: self._compose_source_changed(k, cb.current()))
            combo.pack(fill="x")
            self.compose_combos.append(combo)
            tk.Frame(group.body, bg=D.panel, height=self.px(4)).pack()
            self._slider(group.body, "compose_strength", self.compose_strength_vars[i], 0, 300, pct, 5)
        tk.Frame(group.body, bg=D.panel, height=self.px(6)).pack()
        self._slider(group.body, "palette", self.compose_palette_var, 0, 100, pct, 5)

    def _compose_source_label(self, index: int) -> str:
        name, filt = self.compose_paths[index].name, self.compose_filters[index]
        return f"{name}（{filt}）" if filt else name

    def _scroll_panel(self, event: tk.Event) -> None:
        w = event.widget
        try:
            inside = str(w).startswith(str(self.panel_canvas))
        except (tk.TclError, AttributeError):
            return
        if not inside or not self.panel_canvas.winfo_exists():
            return
        first, last = self.panel_canvas.yview()
        if first <= 0 and last >= 1:
            return
        if IS_MAC:
            steps = -event.delta
        else:
            steps = -3 * (int(event.delta / 120) if abs(event.delta) >= 120 else (1 if event.delta > 0 else -1))
        if steps:
            self.panel_canvas.yview_scroll(steps, "units")

    def _language_clicked(self) -> None:
        lang = self.lang_var.get()
        if lang == get_language():
            return
        if self.on_language is not None:
            self.on_language(lang)
        else:
            set_language(lang)
            save_settings(language=lang)
            self.rebuild()

    def rebuild(self) -> None:
        """照目前語言重建介面；影像、設定與檢視位置不變。"""
        if self.lang_var.get() != get_language():
            self.lang_var.set(get_language())
        self.close_popover()
        view = (self.canvas.zoom, self.canvas.cx, self.canvas.cy)
        looking = (self.loupe.size, self.loupe.center)
        self.canvas.set_crop_mode(False)
        for child in self.winfo_children():
            child.destroy()
        self._build()
        # 拆掉的舊元件（例如曲線編輯器自己的 StringVar）在循環參考裡，馬上在主執行緒回收；
        # 不然背景處理中觸發的回收會在背景執行緒釋放 Tk 變數（tkinter 會報錯）
        gc.collect()
        self.canvas.zoom, self.canvas.cx, self.canvas.cy = view
        self.loupe.size, self.loupe.center = looking
        self.region_for = None                          # 小預覽的內容跟著舊元件拆掉了
        if self.result is not None and self.job is None and not self.has_changes():
            self.progress.finish()
        self._show_view()
        self.update_idletasks()
        self._relayout_panel()
        self._loupe_moved()
        self._refresh_summary()                         # 畫布有了大小，縮放比例才是對的

    # ------------------------------------------------------------------ 狀態

    def set_status(self, key: str, **kw: object) -> None:
        self._status_key = (key, kw)
        try:
            self.status.configure(text=tr(key, **kw))
        except tk.TclError:
            pass

    def _refresh_summary(self) -> None:
        parts = []
        pixel = self._pixel_text()
        if pixel:
            parts.append(pixel)
        if self.canvas.full is not None:
            parts.append(tr("gui.summary.zoom", z=round(self.canvas.current_zoom() * 100)))
        try:
            self.summary.configure(text="     ".join(parts))
        except tk.TclError:
            pass

    def _pixel_text(self) -> str:
        """游標所在像素：原始檔的座標（0 起算、左上原點，裁切旋轉後還對得上）與線性值。
        目前結果是處理後、拉伸前的值；原圖、快速預覽、上次結果（沒留線性資料）顯示原始檔的值。"""
        point = self.canvas.hover_point()
        if point is None or self.source is None:
            return ""
        x, y = int(point[0]), int(point[1])
        data, label = self.source, "gui.pixel.original"
        if (self.view_var.get() in ("current", "compare") and self.current is not None and self.current_is_full
                and not self.canvas.hover_on_left()):
            data, label = self.current.linear, "gui.pixel.processed"
        h, w = data.shape[-2:]
        if not (0 <= x < w and 0 <= y < h):
            return ""
        size = (self.loaded.shape[-1], self.loaded.shape[-2])
        sx, sy = geometry.displayed_pixel_to_source(x, y, self.geometry, size)
        values = [data[y, x]] if data.ndim == 2 else data[:, y, x]
        names = [""] if data.ndim == 2 else ["R ", "G ", "B "]
        return f"{sx}, {sy}   {tr(label)} " + "  ".join(f"{n}{v:.4f}" for n, v in zip(names, values))

    @staticmethod
    def _show_if(widget: tk.Widget, show: bool, **pack: object) -> None:
        if not show:
            widget.pack_forget()
        elif widget.winfo_manager() != "pack":
            widget.pack(**pack)

    def _refresh_all(self) -> None:
        has = self.source is not None
        busy = self.job is not None
        self.save_btn.state(["!disabled"] if self.result is not None and not busy else ["disabled"])
        for b in self.geometry_buttons + [self.crop_btn]:
            b.state(["!disabled"] if has else ["disabled"])
        cropping = has and self.canvas.crop_mode
        self.crop_btn.configure(text=tr("gui.btn.cancel_crop" if cropping else "gui.btn.crop"))
        # 「套用裁切」只在框選時出現，免得跟「套用到整張」搞混；沒有覆蓋率圖就不用放「依覆蓋率建議裁切」
        self._show_if(self.apply_crop_btn, cropping, side="left", fill="x", expand=True, padx=(self.px(4), 0))
        self._show_if(self.suggest_crop_btn, self.coverage is not None, fill="x", pady=(self.px(4), 0))
        self.apply_crop_btn.state(["!disabled"] if cropping and self.canvas.crop_box is not None else ["disabled"])
        self.reset_geo_btn.state(["!disabled"] if has and not self.geometry.is_identity() else ["disabled"])
        self.suggest_crop_btn.state(["!disabled"] if has and self._suggested_display_box() is not None
                                    else ["disabled"])
        self.auto_btn.state(["!disabled"] if has else ["disabled"])
        self.apply_btn.state(["!disabled"] if self.has_changes() and not busy else ["disabled"])
        if has:
            self.empty.place_forget()
        else:
            self.empty.place(relwidth=1, relheight=1)
        if self.composer is not None:
            stems = [self.compose_paths[c.source].stem for c in self.compose_settings.channels if c.source >= 0]
            self._set_doc_title(_compose_title(self.compose_settings.preset, stems))
        else:
            self._set_doc_title(self.path.name if self.path else tr("gui.no_image"))
        self.denoise_slider.set_enabled(bool(self.v["denoise_enabled"].get()))
        on = bool(self.v["detail_enabled"].get())
        self.stars_slider.set_enabled(on)
        self.sharpen_slider.set_enabled(on)
        if self.source is not None:
            c, h, w = (1,) + self.source.shape if self.source.ndim == 2 else self.source.shape
            self.metrics["size"].set(f"{w} × {h}{'' if c == 3 else ' ' + tr('gui.mono')}")
        if self.current is not None:
            self.metrics["noise"].set(f"{self.current.noise.sigma:.2e}")
            b = self.current.balance
            self.metrics["color"].set("—" if b is None else " / ".join(f"{g:.2f}" for g in b.gains))
        self.set_status(*self._status_key[:1], **self._status_key[1])
        self._refresh_summary()

    # ------------------------------------------------------------------ 開檔

    def ask_open(self) -> None:
        paths = filedialog.askopenfilenames(parent=self.root, title=tr("gui.btn.open"), initialdir=self.last_dir(),
                                            filetypes=_open_types())
        if paths:
            self.open_images(paths)

    def open_recipe(self, path: str | Path) -> None:
        """疊圖紀錄：開同一個對齊組（同一套器材）的所有 master，覆蓋率圖一起帶進來。"""
        path = Path(path)
        try:
            project = recipe.load(path)
        except ValueError as e:
            messagebox.showerror(APP_NAME, f"{tr('gui.error.open', name=path.name)}\n\n{e}", parent=self.root)
            return
        group, outputs = project.main_group()
        coverages = [o.coverage for o in outputs]
        if len(outputs) == 1:
            self.open_image(outputs[0].path, coverages[0])
        else:
            self.open_images([o.path for o in outputs], coverages)
        if len(project.groups()) > 1:
            self.set_status("gui.status.recipe_groups", n=len(project.groups()), group=group)

    def open_images(self, paths: list[str | Path] | tuple[str | Path, ...],
                    coverage_paths: list[Path | None] | None = None) -> None:
        """一張就照一般開檔；好幾張就當成同一個目標各濾鏡的單色 master，合成成彩色再處理；疊圖紀錄就開它列的 master。
        coverage_paths：每張的覆蓋率圖；沒給就找 master 旁邊加 _coverage 的檔案。"""
        paths = [Path(p) for p in paths]
        records = [p for p in paths if recipe.is_recipe(p)]
        if records:
            self.open_recipe(records[0])
            return
        if len(paths) == 1:
            self.open_image(paths[0], coverage_paths[0] if coverage_paths else None)
            return
        self._cancel_job()
        self.set_status("gui.status.opening_many", n=len(paths))
        self.progress.set(None)

        events = self.events  # 同 open_image

        def work() -> None:
            try:
                planes, headers = [], []
                for p in paths:
                    image, header = _load(p)
                    planes.append(image)
                    headers.append(header)
                composer = compose.Composer(planes, [p.name for p in paths])
                filters = [str(h.get("FILTER", "")).strip() for h in headers]
                settings = compose.ComposeSettings.recommended(filters)
                rgb = composer.compose(settings)
                fractions = [_load_coverage(p, c) for p, c in
                             zip(paths, coverage_paths or [None] * len(paths))]
                cov = coverage.combine(fractions, composer.shape)
                events.put(("composed", paths, composer, settings, filters, headers[0], rgb, stretch.apply(rgb),
                            cov, coverage.suggest_crop(cov) if cov is not None else None))
            except Exception as e:  # noqa: BLE001  顯示給使用者
                events.put(("error", tr("gui.error.compose"), e))

        threading.Thread(target=work, daemon=True).start()

    def _composed(self, paths: list[Path], composer: compose.Composer, settings: compose.ComposeSettings,
                  filters: list[str], header, rgb: np.ndarray, original: np.ndarray,
                  cov: np.ndarray | None, cov_box: tuple[int, int, int, int] | None) -> None:
        self.composer, self.compose_paths, self.compose_filters = composer, paths, filters
        self.coverage, self.coverage_box = cov, cov_box
        self._compose_base_header = header
        self._set_compose(settings)
        self.path, self.header = paths[0], self._compose_header()
        self.loaded, self.loaded_display = rgb, original
        self.geometry = geometry.Geometry()
        save_settings(last_dir=str(paths[0].parent))
        self.rebuild()                 # 面板多出「合成」那一組
        self._use_source(keep_view=False)

    def _compose_header(self):
        """FITS 輸出的 header：第一張的觀測資訊，拿掉單一濾鏡、記下合成方式。"""
        header = self._compose_base_header.copy()
        header.remove("FILTER", ignore_missing=True, remove_all=True)
        s = self.compose_settings
        header["APUCOMP"] = (s.preset, "APU Processing: channel combination")
        for c in s.channels:
            if c.source >= 0:
                header.add_history(f"APU Processing {s.preset}: {c.role} = {self.compose_paths[c.source].name}"
                                   f" x{c.strength:.2f}")
        return header

    def _set_compose(self, settings: compose.ComposeSettings) -> None:
        """換合成設定：重建每個通道的強度變數；組合換了，校色回到這個組合的預設（窄帶關閉）。"""
        changed_preset = self.compose_settings is None or self.compose_settings.preset != settings.preset
        self.compose_settings = settings
        self._suspend = True
        try:
            self.compose_preset_var.set(settings.preset)
            if changed_preset:
                self.compose_color_var.set(not settings.narrowband)
                self.compose_palette_var.set(round(compose.PALETTE_DEFAULTS.get(settings.preset, 0.0) * 100))
            for var, c in zip(self.compose_strength_vars, settings.channels):
                var.set(round(c.strength * 100))
        finally:
            self._suspend = False

    def _compose_preset_changed(self) -> None:
        if self.composer is None or self._suspend:
            return
        preset = self.compose_preset_var.get()
        if preset == self.compose_settings.preset:
            return
        self._set_compose(compose.ComposeSettings.for_preset(preset, self.compose_filters))
        self.rebuild()
        self._recompose()

    def _compose_source_changed(self, index: int, choice: int) -> None:
        source = choice if 0 <= choice < len(self.compose_paths) else -1
        self.compose_settings = self.compose_settings.with_source(index, source)
        self._refresh_all()
        self._recompose()

    def _compose_changed(self) -> None:
        if self._suspend or self.composer is None:
            return
        s = self.compose_settings
        for i, var in enumerate(self.compose_strength_vars[:len(s.channels)]):
            try:
                s = s.with_strength(i, float(var.get()) / 100)
            except (tk.TclError, ValueError):
                return
        self.compose_settings = s
        if self._compose_debounce is not None:
            self.after_cancel(self._compose_debounce)
        self._compose_debounce = self.after(DEBOUNCE_MS, self._recompose)

    def _recompose(self) -> None:
        """依目前的合成設定重組彩色影像（背景執行緒），組好再從頭處理；檢視位置不變。"""
        self._compose_debounce = None
        if self.composer is None:
            return
        self._cancel_job()
        self.compose_token += 1
        token, composer, settings, events = self.compose_token, self.composer, self.compose_settings, self.events
        self.set_status("gui.status.composing")

        def work() -> None:
            try:
                rgb = composer.compose(settings)
                events.put(("recomposed", token, rgb, stretch.apply(rgb)))
            except Exception as e:  # noqa: BLE001
                events.put(("error", tr("gui.error.compose"), e))

        threading.Thread(target=work, daemon=True).start()

    def _recomposed(self, token: int, rgb: np.ndarray, original: np.ndarray) -> None:
        if token != self.compose_token or self.composer is None:
            return
        self.loaded, self.loaded_display = rgb, original
        self.header = self._compose_header()
        self._use_source(keep_view=True)

    def open_image(self, path: str | Path, coverage_path: Path | None = None) -> None:
        """開一張影像並自動跑建議設定（整合 App 也呼叫這個）。疊圖紀錄就改開它列的 master。
        coverage_path：覆蓋率圖；沒給就找旁邊加 _coverage 的檔案。"""
        path = Path(path)
        if recipe.is_recipe(path):
            self.open_recipe(path)
            return
        self._cancel_job()
        self.set_status("gui.status.opening", name=path.name)
        self.progress.set(None)

        events = self.events  # 背景工作只抓需要的東西：View 關掉後不會在背景執行緒裡被釋放

        def work() -> None:
            try:
                image, header = _load(path)
                original = stretch.apply(image, stretch.StretchSettings())
                cov = coverage.combine([_load_coverage(path, coverage_path)], image.shape[-2:])
                events.put(("opened", path, image, header, original,
                            cov, coverage.suggest_crop(cov) if cov is not None else None))
            except Exception as e:  # noqa: BLE001  顯示給使用者
                events.put(("error", tr("gui.error.open", name=path.name), e))

        threading.Thread(target=work, daemon=True).start()

    def _opened(self, path: Path, image: np.ndarray, header, original: np.ndarray,
                cov: np.ndarray | None = None, cov_box: tuple[int, int, int, int] | None = None) -> None:
        self.coverage, self.coverage_box = cov, cov_box
        leaving_compose = self.composer is not None
        self.composer, self.compose_settings, self.compose_paths, self.compose_filters = None, None, [], []
        self.compose_token += 1          # 還在組的舊合成結果丟掉
        self.path, self.header = path, header
        self.loaded, self.loaded_display = image, original
        self.geometry = geometry.Geometry()
        save_settings(last_dir=str(path.parent))
        if leaving_compose:
            self.rebuild()               # 拿掉「合成」那一組
        self._use_source(keep_view=False)

    def _use_source(self, keep_view: bool) -> None:
        """依目前的幾何（裁切、旋轉、翻轉）從原始檔產生要處理的影像，重新處理。"""
        self._cancel_job()
        image = geometry.apply(self.loaded, self.geometry)
        self.source = image
        self.original_display = geometry.apply(self.loaded_display, self.geometry)
        self.current, self.current_is_full, self.previous_display = None, False, None
        self.result, self.applied, self.region_for, self._save_after = None, None, None, None
        self.loupe.region = None
        self.loupe.set_size((image.shape[-1], image.shape[-2]))
        # 去光只在覆蓋足夠的地方取樣（覆蓋率跟著裁切、旋轉、翻轉）
        mask = None
        if self.coverage is not None:
            mask = coverage.good_mask(geometry.apply(self.coverage, self.geometry))
            if mask.all():
                mask = None
        self.processor.set_source(image, mask)
        self.quick_factor = pipeline.preview_factor(image.shape, QUICK_LIMIT)
        if self.quick_factor > 1:
            f = self.processor.overview_factor = self.quick_factor
            small = np.stack([_block_mean(p, f) for p in (image[None] if image.ndim == 2 else image)])
            small_mask = _block_mean(mask.astype(np.float32), f) > 0.999 if mask is not None else None
            self.quick = pipeline.Processor(pixel_scale=f)
            self.quick.set_source(small[0] if image.ndim == 2 else small, small_mask)
        self.canvas.set_crop_mode(False)
        self.canvas.set_image(self.original_display, keep_view=keep_view)
        if self.view_var.get() != "compare":
            self.view_var.set("current")
        self._loupe_moved()
        self._refresh_all()
        self._start_processing(quick_first=True)

    # ------------------------------------------------------------------ 幾何

    def _set_geometry(self, g: geometry.Geometry) -> None:
        if self.source is None:
            return
        self.geometry = g
        self._use_source(keep_view=False)

    def rotate(self, turns: int) -> None:
        g = self.geometry
        # 旋轉疊在既有的翻轉之後：翻轉會讓轉向相反
        flipped = g.flip_h != g.flip_v
        self._set_geometry(replace(g, quarter_turns=(g.quarter_turns + (-turns if flipped else turns)) % 4))

    def flip(self, horizontal: bool) -> None:
        g = self.geometry
        self._set_geometry(replace(g, flip_h=not g.flip_h) if horizontal else replace(g, flip_v=not g.flip_v))

    def toggle_crop(self) -> None:
        if self.source is None:
            return
        on = not self.canvas.crop_mode
        self.canvas.set_crop_mode(on)
        if on:
            self.view_var.set("original")
            self.set_status("gui.status.crop")
        elif self.job is None:
            self.set_status("gui.status.pending" if self.has_changes() else "stage.done")
        self._refresh_all()

    def apply_crop(self) -> None:
        box = self.canvas.crop_box
        if box is None or self.source is None:
            return
        src_box = geometry.displayed_box_to_source(box, self.geometry, (self.loaded.shape[-1], self.loaded.shape[-2]))
        self._set_geometry(replace(self.geometry, crop=src_box))

    def reset_geometry(self) -> None:
        if not self.geometry.is_identity():
            self._set_geometry(geometry.Geometry())

    def _suggested_display_box(self) -> tuple[int, int, int, int] | None:
        """依覆蓋率建議的裁切框，換成顯示中影像的座標；已經裁在範圍裡面、或沒有建議時是 None。"""
        if self.coverage_box is None or self.loaded is None:
            return None
        size = (self.loaded.shape[-1], self.loaded.shape[-2])
        box = geometry.source_box_to_displayed(self.coverage_box, self.geometry, size)
        if box is None or self.source is None:
            return None
        h, w = self.source.shape[-2:]
        return None if box == (0, 0, w, h) else box

    def suggest_crop(self) -> None:
        """畫出覆蓋足夠的範圍讓使用者確認；按「套用」才真的裁（非破壞，「還原」可以回來）。"""
        box = self._suggested_display_box()
        if box is None:
            return
        if not self.canvas.crop_mode:
            self.canvas.set_crop_mode(True)
            self.view_var.set("original")
        self.canvas.set_crop_box(box)
        self.set_status("gui.status.crop_suggested")
        self._refresh_all()

    # ------------------------------------------------------------------ 處理

    def apply_recommended(self) -> None:
        """一鍵回到建議值：直接處理整張，不用再按套用。"""
        self._load_vars(pipeline.ProcessingSettings.recommended(), display.DisplayAdjustments())
        if self.has_changes():
            self.apply_changes()

    def reset_finishing(self) -> None:
        self._load_vars(self._settings_from_vars(), display.DisplayAdjustments())

    def _processing_changed(self) -> None:
        if self._suspend:
            return
        self.settings = self._settings_from_vars()
        save_settings(processing=self.settings.to_dict())
        try:
            self._refresh_all()
        except (tk.TclError, AttributeError):
            return
        if self.source is None:
            return
        if self._debounce is not None:
            self.after_cancel(self._debounce)
        self._debounce = self.after(DEBOUNCE_MS, self._settings_settled)

    def _display_changed(self) -> None:
        if self._suspend:
            return
        self.adjust = self._adjust_from_vars()
        save_settings(display=self.adjust.to_dict())
        if hasattr(self, "canvas"):
            self._adjust_loupe()
            self.canvas.set_adjustments(self.adjust if self.view_var.get() != "original" else
                                        display.DisplayAdjustments())

    def _curves_changed(self, curves: display.ToneCurves) -> None:
        self.adjust = replace(self._adjust_from_vars(), curves=curves)
        save_settings(display=self.adjust.to_dict())
        self._adjust_loupe()
        self.canvas.set_adjustments(self.adjust if self.view_var.get() != "original" else display.DisplayAdjustments())

    def _cancel_job(self) -> None:
        """停掉所有背景處理（完整、快速預覽、小預覽）。"""
        for name in ("job", "preview_job", "region_job"):
            job = getattr(self, name)
            if job is not None:
                job.cancelled.set()
                setattr(self, name, None)

    # ------------------------------------------------------------------ 未套用的變更

    def _effective_settings(self) -> pipeline.ProcessingSettings:
        """真正拿去處理的設定（合成模式的校色、哈伯色調是另外的變數）。"""
        if self.composer is None:
            return self.settings
        return replace(self.settings, color_enabled=bool(self.compose_color_var.get()),
                       palette=float(self.compose_palette_var.get()) / 100)

    def has_changes(self) -> bool:
        """設定跟套用到整張的不一樣。"""
        return self.result is not None and self._effective_settings() != self.applied

    def _settings_settled(self) -> None:
        """改設定停手後：還沒有整張結果（剛開檔）或小圖就直接處理整張，不然只更新預覽。"""
        self._debounce = None
        if self.source is None:
            return
        if self._save_after is not None and self.job is not None:
            return                            # 正在套用、等著存檔：讓它做完，完成後再更新預覽
        if self.result is None or self.quick_factor == 1:
            if self.result is None or self.has_changes():
                self._start_processing(quick_first=True)
            return
        self._cancel_job()
        if not self.has_changes():            # 改回套用過的設定：直接換回整張結果
            self.current, self.current_is_full = self.result, True
            self.set_status("stage.done")
            self.progress.finish()
            self._show_view()
            self._refresh_all()
            return
        self._start_preview()

    def _start_preview(self) -> None:
        """未套用的變更：整張的快速預覽（縮圖）與小預覽，各自一個背景執行緒。"""
        self.generation += 1
        job = self.preview_job = _Job(self.generation)
        settings, events, quick, processor = self._effective_settings(), self.events, self.quick, self.processor
        self.set_status("gui.status.pending")
        self.progress.set(None)

        def work() -> None:
            try:
                # 用整張處理時留下的縮小影像；剛改去光、校色開關時還沒有，先拿縮圖從頭處理
                r = processor.overview(settings)
                exact = r is not None
                if r is None:
                    r = quick.run(_for_quick(settings), cancel=job.cancelled.is_set)
                events.put(("preview", job, r, exact))
            except Cancelled:
                pass
            except Exception as e:  # noqa: BLE001
                if not job.cancelled.is_set():
                    events.put(("error", tr("gui.error.process"), e))

        threading.Thread(target=work, daemon=True).start()
        self._start_region()
        self._update_loupe()
        self._refresh_all()

    def _start_overview(self, settings: pipeline.ProcessingSettings) -> None:
        r = self.processor.overview(settings)
        if r is not None:
            self.current = self.overview = r
            self._show_view()
            self._refresh_all()

    def _previewed(self, job: _Job, result: pipeline.Result, exact: bool) -> None:
        if job is not self.preview_job:
            return
        self.preview_job = None
        self.current, self.current_is_full = result, False
        self.overview = result if exact else None
        if not exact and self.region_job is None and self.region_for == self._effective_settings():
            self._start_overview(self.region_for)      # 小預覽比較早算好：現在就能換成準的
            return
        self._show_view()
        self._refresh_all()

    def apply_changes(self) -> None:
        if self.source is None or self.job is not None:
            return
        if self._debounce is not None:
            self.after_cancel(self._debounce)
        self._start_processing(quick_first=False)

    # ------------------------------------------------------------------ 小預覽

    def loupe_waiting(self) -> bool:
        """小預覽還在算（或排隊等著算）目前這個設定。"""
        return self.region_job is not None or (self.has_changes() and self.job is None and self._region_stale())

    def _region_stale(self) -> bool:
        pic = self.loupe.region
        return pic is None or self.region_for != self._effective_settings() or not pic.covers(self.loupe.view_box())

    def _loupe_moved(self) -> None:
        """換位置：框跟著移；有未套用的變更、而且新位置還沒算過，停手後才算。"""
        self.canvas.set_marker(self.loupe.view_box() if self.source is not None else None)
        if self._region_debounce is not None:
            self.after_cancel(self._region_debounce)
            self._region_debounce = None
        if self.has_changes() and self.job is None and self._region_stale():
            self._region_debounce = self.after(REGION_DEBOUNCE_MS, self._start_region)

    def _start_region(self) -> None:
        self._region_debounce = None
        if not self.has_changes() or self.job is not None or not self.loupe.winfo_ismapped():
            return
        if self.region_job is not None:
            self.region_job.cancelled.set()
        job = self.region_job = _Job(self.generation)
        settings, events, processor, lock = self._effective_settings(), self.events, self.processor, self._busy_lock
        x0, y0, x1, y1 = self.loupe.view_box()
        w, h = self.loupe.size
        k = REGION_SLACK                      # 多算一點，小幅平移不用重算
        box = (max(0, x0 - k), max(0, y0 - k), min(w, x1 + k), min(h, y1 + k))

        def work() -> None:
            try:
                with lock:
                    if job.cancelled.is_set():
                        return
                    r = processor.run_region(settings, box, job.cancelled.is_set)
                events.put(("region", job, settings, box, r.display))
            except Cancelled:
                pass
            except Exception as e:  # noqa: BLE001
                if not job.cancelled.is_set():
                    events.put(("error", tr("gui.error.process"), e))

        threading.Thread(target=work, daemon=True).start()
        self.loupe.request()

    def _region_done(self, job: _Job, settings: pipeline.ProcessingSettings, box: tuple[int, int, int, int],
                     shown: np.ndarray) -> None:
        if job is not self.region_job:
            return
        self.region_job, self.region_for = None, settings
        self.loupe.region = Picture(shown, box[:2])
        self.loupe.request()
        if self.preview_job is None and not self.current_is_full and self.current is not self.overview:
            self._start_overview(settings)    # 去光、校色的開關重新量好了：整張預覽換成準的

    def _update_loupe(self) -> None:
        """小預覽該畫什麼：整張結果是最新的就直接裁；有未套用的變更時用只算一塊的結果。"""
        lp = self.loupe
        neutral = display.DisplayAdjustments()
        original = Picture(self.original_display, adjust=neutral) if self.original_display is not None else None
        changed = self.has_changes()
        if not changed:
            lp.region, self.region_for = None, None
        if self.result is not None:
            lp.base = Picture(self.result.display)
            lp.before, lp.before_label = (lp.base, tr("gui.loupe.applied")) if changed else \
                (original, tr("gui.loupe.original"))
        elif self.current is not None:
            lp.base, lp.before = Picture(self.current.display, pixel_scale=float(self.quick_factor)), original
            lp.before_label = tr("gui.loupe.original")
        else:
            lp.base, lp.before = original, None
        lp.adjust = self.adjust
        lp.request()

    def _adjust_loupe(self) -> None:
        self.loupe.adjust = self.adjust
        self.loupe.request()

    def _start_processing(self, quick_first: bool) -> None:
        self._debounce = None
        if self.source is None:
            return
        self._cancel_job()
        self.generation += 1
        job = _Job(self.generation)
        self.job = job
        settings = self._effective_settings()
        use_quick = quick_first and self.quick_factor > 1
        self.set_status("gui.status.processing")
        self._refresh_all()

        events, quick, processor, lock = self.events, self.quick, self.processor, self._busy_lock  # 同上

        def progress(fraction: float, message: object) -> None:
            stage = getattr(message, "key", "").removeprefix("stage.")
            events.put(("progress", job.generation, "stretch" if stage == "palette" else stage, str(message)))

        def work() -> None:
            try:
                t0 = time.perf_counter()
                if use_quick:
                    r = quick.run(_for_quick(settings), cancel=job.cancelled.is_set)
                    events.put(("result", job.generation, r, False, time.perf_counter() - t0, settings))
                with lock:                    # 等前一個（已取消的）離開 processor；它算好的部分可以重用
                    r = processor.run(settings, progress, job.cancelled.is_set)
                events.put(("result", job.generation, r, True, time.perf_counter() - t0, settings))
            except Cancelled:
                pass
            except Exception as e:  # noqa: BLE001
                events.put(("error", tr("gui.error.process"), e))

        threading.Thread(target=work, daemon=True).start()

    def _result(self, generation: int, result: pipeline.Result, full: bool, elapsed: float,
                settings: pipeline.ProcessingSettings) -> None:
        if generation != self.generation:
            return
        if full:
            if self.result is not None:
                self.previous_display = self.result.display
            self.result, self.applied = result, settings
            self.job = None
            hint = self._suggested_display_box() is not None and not self.canvas.crop_mode
            self.set_status("gui.status.done_coverage" if hint else "gui.status.done", s=f"{elapsed:.1f}")
            self.progress.finish()
        else:
            self.set_status("gui.status.quick")
        self.current, self.current_is_full = result, full
        self._show_view()
        self._refresh_all()
        if full and self._save_after is not None:
            path, self._save_after = self._save_after, None
            self._write(path)
            if self.has_changes():            # 套用、存檔的期間又改了設定
                self._settings_settled()

    def _show_view(self) -> None:
        mode = self.view_var.get()
        img, scale, adj = None, 1.0, self.adjust
        if mode == "original" or self.current is None:
            img, adj = self.original_display, display.DisplayAdjustments()
        elif mode == "previous" and self.previous_display is not None:
            img = self.previous_display
        else:
            img = self.current.display
            scale = 1.0 if self.current_is_full else float(self.quick_factor)
        if img is None:
            return
        self.canvas.adjust = adj
        self.canvas.set_image(img, keep_view=True, pixel_scale=scale)
        if mode == "compare" and self.current is not None:
            self.canvas.set_compare(self.original_display, 1.0, display.DisplayAdjustments(),
                                    (tr("gui.compare.before"), tr("gui.compare.after")), self.fonts.bold)
        self.curve_editor.set_histogram(self.canvas.preview)
        self._refresh_summary()
        self._update_loupe()

    def _poll(self) -> None:
        try:
            while True:
                ev = self.events.get_nowait()
                kind = ev[0]
                if kind == "opened":
                    self._opened(*ev[1:])
                elif kind == "composed":
                    self._composed(*ev[1:])
                elif kind == "recomposed":
                    self._recomposed(*ev[1:])
                elif kind == "progress":
                    if ev[1] == self.generation:
                        self.progress.set(ev[2]) if ev[2] != "done" else self.progress.finish()
                        self.status.configure(text=ev[3])
                elif kind == "result":
                    self._result(*ev[1:])
                elif kind == "preview":
                    self._previewed(*ev[1:])
                elif kind == "region":
                    self._region_done(*ev[1:])
                elif kind == "saved":
                    self.set_status("gui.status.saved", name=ev[1])
                    self._refresh_all()
                elif kind == "update":
                    update.remember(ev[1])
                    if update.enabled():
                        self._show_update(update.newer(ev[1]))
                elif kind == "error":
                    self._cancel_job()
                    self._save_after = None
                    self.set_status("gui.status.error")
                    self._refresh_all()
                    messagebox.showerror(APP_NAME, f"{ev[1]}\n\n{ev[2]}", parent=self.root)
                    traceback.print_exception(ev[2])
        except queue.Empty:
            pass
        self._poll_job = self.after(50, self._poll)

    # ------------------------------------------------------------------ 儲存

    def ask_save(self) -> None:
        if self.result is None or self.job is not None or self.path is None:
            return
        stem = self.path.stem
        if self.composer is not None:
            # 例如 NGC1499_Ha、NGC1499_OIII → NGC1499_HOO
            common = os.path.commonprefix([p.stem for p in self.compose_paths]).rstrip(" _-.")
            stem = f"{common or stem}_{self.compose_settings.preset}"
        path = filedialog.asksaveasfilename(
            parent=self.root, title=tr("gui.btn.save"), initialdir=str(self.path.parent),
            initialfile=f"{stem}_APU.png", defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("TIFF 16-bit", "*.tif"), (tr("gui.save.fits"), "*.fits")])
        if path:
            self.save(Path(path))

    def save(self, path: Path) -> None:
        """存整張結果；有未套用的變更就先套用，處理完再存。"""
        if self.has_changes() and self._save_after is None and self.job is None:
            self._save_after = path
            self.apply_changes()
            self.set_status("gui.status.apply_then_save", name=path.name)
            return
        self._write(path)

    def _write(self, path: Path) -> None:
        result, adj, header = self.result, self.adjust, self.header
        self.set_status("gui.status.saving", name=path.name)

        events = self.events  # 同上

        def work() -> None:
            # 先寫暫存檔再換名：存到一半失敗不會留下壞掉的檔案
            tmp = path.with_name(f".{path.stem}.saving{path.suffix}")
            try:
                if path.suffix.lower() in imageio.FITS_SUFFIXES:
                    imageio.save_fits(tmp, result.linear, header)
                else:
                    imageio.save_display(tmp, display.apply(result.display, adj))
                os.replace(tmp, path)
                events.put(("saved", path.name))
            except Exception as e:  # noqa: BLE001
                tmp.unlink(missing_ok=True)
                events.put(("error", tr("gui.error.save", name=path.name), e))

        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------ 結束

    def is_busy(self) -> bool:
        """有處理工作在跑（關閉視窗前要詢問）。"""
        return self.job is not None

    # ------------------------------------------------------------------ 新版本

    def check_for_updates(self) -> None:
        """有沒有新版：先用上次查到的結果顯示，一天沒查過才在背景連 GitHub（沒網路就算了）。
        獨立版的 main() 開窗後呼叫；嵌在別的程式裡時由外面決定要不要呼叫。"""
        st = load_settings()
        if not update.enabled(st):
            self._show_update(None)
            return
        self._show_update(update.newer(update.cached(st)))
        if update.due(st):
            events = self.events

            def work() -> None:
                try:
                    events.put(("update", update.fetch_latest()))
                except Exception:  # noqa: BLE001  沒網路、被擋、格式不對：不打擾使用者
                    pass

            threading.Thread(target=work, daemon=True).start()

    def set_update_check(self, on: bool) -> None:
        save_settings(check_updates=bool(on))
        if on:
            self.check_for_updates()
        else:
            self._show_update(None)

    def _show_update(self, info: update.Update | None) -> None:
        self.update_info = info
        if not hasattr(self, "update_badge"):
            return
        if info is None:
            self.update_badge.pack_forget()
        else:
            self.update_label.configure(text=tr("gui.update.badge", version=info.version))
            self._update_tooltip.text = tr("gui.update.help", version=info.version, current=__version__,
                                           file=info.file or tr("gui.update.page"))
            self.update_badge.pack(side="left", padx=(self.px(5), 0))
        self.after_idle(self._fit_doc_title)       # 頂部左邊變寬／變窄，檔名能用的空間跟著變

    def _set_doc_title(self, text: str) -> None:
        self._doc_title_full = text
        self._fit_doc_title()

    def _fit_doc_title(self) -> None:
        text = getattr(self, "_doc_title_full", "")
        try:
            bar, identity, actions = self._top_parts
            width = bar.winfo_width()
            if width <= 1:                         # 還沒排版好：先放完整的，排好後 <Configure> 會再來
                self.doc_title.configure(text=text)
                return
            # 左右邊界各 14、檔名兩側各 14、切換鈕左邊 12，再留 4 px
            room = (width - identity.winfo_reqwidth() - actions.winfo_reqwidth() - self.view_seg.winfo_reqwidth()
                    - self.px(14) * 4 - self.px(16))
            self.doc_title.configure(text=_ellipsize(text, self.fonts.target, room))
        except (tk.TclError, AttributeError):
            pass

    def open_update(self) -> None:
        if self.update_info is not None:
            webbrowser.open(self.update_info.url)

    def close(self) -> None:
        """取消背景工作、停掉排程。呼叫端接著 destroy() 這個 View；整合版關掉分頁後請在主執行緒 gc.collect()，
        不然 View 的 Tk 變數可能在背景執行緒被 Python 的循環回收釋放（tkinter 會忽略，但不乾淨）。"""
        self._cancel_job()
        for pending in (self._debounce, self._region_debounce):
            if pending is not None:
                self.after_cancel(pending)
        try:
            self.after_cancel(self._poll_job)
        except (tk.TclError, ValueError):
            pass


# ---------------------------------------------------------------------- 視窗


def _build_menubar(root: tk.Tk, view: ProcessingView) -> None:
    """Mac 的選單列。Windows 不放：原生選單列沒辦法變深色，同樣的功能在按鈕、狀態列與版號選單裡。"""
    if not IS_MAC:
        return
    menubar = tk.Menu(root)
    if IS_MAC:
        app_menu = tk.Menu(menubar, name="apple", tearoff=False)
        app_menu.add_command(label=tr("gui.menu.about"), command=lambda: root.tk.call("::tk::mac::standardAboutPanel"))
        app_menu.add_separator()
        menubar.add_cascade(menu=app_menu)
    accel = "Command" if IS_MAC else "Ctrl"
    file_menu = tk.Menu(menubar, tearoff=False)
    file_menu.add_command(label=tr("gui.menu.open"), accelerator=f"{accel}-O", command=view.ask_open)
    file_menu.add_command(label=tr("gui.menu.save"), accelerator=f"{accel}-S", command=view.ask_save)
    menubar.add_cascade(label=tr("gui.menu.file"), menu=file_menu)
    view_menu = tk.Menu(menubar, tearoff=False)
    view_menu.add_command(label=tr("gui.menu.fit"), accelerator=f"{accel}-0", command=view.canvas.fit)
    view_menu.add_command(label=tr("gui.menu.actual"), accelerator=f"{accel}-1",
                          command=lambda: view.canvas.set_zoom(1.0))
    menubar.add_cascade(label=tr("gui.menu.view"), menu=view_menu)
    if IS_MAC:
        menubar.add_cascade(label=tr("gui.menu.window"), menu=tk.Menu(menubar, name="window"))
    help_menu = tk.Menu(menubar, tearoff=False, **({"name": "help"} if IS_MAC else {}))
    help_menu.add_checkbutton(label=tr("gui.menu.check_updates"), variable=view.update_check_var)
    help_menu.add_command(label=tr("gui.menu.releases"), command=lambda: webbrowser.open(update.RELEASES_URL))
    menubar.add_cascade(label=tr("gui.menu.help"), menu=help_menu)
    root.configure(menu=menubar)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    lang = load_settings().get("language")
    if lang in LANGUAGES:
        set_language(lang)
    enable_dpi_awareness()
    root = tk.Tk()
    if IS_MAC:
        root.tk.call("tk", "scaling", 96 / 72)
    try:
        if IS_MAC and (ASSETS / "icon_128.png").is_file():
            root.iconphoto(True, tk.PhotoImage(file=str(ASSETS / "icon_128.png")))
        elif ICON.is_file():
            root.iconbitmap(default=str(ICON))
    except tk.TclError:
        pass
    scale = root.winfo_fpixels("1i") / 96.0
    width = min(int(1440 * scale), root.winfo_screenwidth() - int(40 * scale))
    height = min(int(920 * scale), root.winfo_screenheight() - int(110 * scale))
    root.geometry(f"{width}x{height}")
    root.minsize(int(1000 * scale), int(660 * scale))
    root.configure(bg=Darkroom.canvas)
    root.title(f"{APP_NAME} {__version__}")
    def change_language(lang: str) -> None:
        set_language(lang)
        save_settings(language=lang)
        view.rebuild()
        _build_menubar(root, view)        # 選單文字跟著換

    view = ProcessingView(root, root, on_language=change_language)
    view.pack(fill="both", expand=True)
    _build_menubar(root, view)
    mod = "Command" if IS_MAC else "Control"
    root.bind_all(f"<{mod}-o>", lambda _e: view.ask_open())
    root.bind_all(f"<{mod}-s>", lambda _e: view.ask_save())
    root.bind_all(f"<{mod}-Key-0>", lambda _e: view.canvas.fit())
    root.bind_all(f"<{mod}-Key-1>", lambda _e: view.canvas.set_zoom(1.0))

    def on_close() -> None:
        if view.is_busy() and not messagebox.askyesno(APP_NAME, tr("gui.confirm.quit"), parent=root):
            return
        view.close()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    if IS_MAC:
        root.createcommand("::tk::mac::Quit", on_close)
        root.createcommand("::tk::mac::OpenDocument", lambda *paths: paths and view.open_images(paths))
    dark_title_bar(root)
    files = [a for a in argv if not a.startswith("-")]
    if files:
        root.after(200, lambda: view.open_images(files))
    root.after(1500, view.check_for_updates)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
