"""視窗流程測試：不點滑鼠，直接呼叫方法。

Tk 在同一個行程只建一次（反覆建立、關閉 Tk 在 Windows 偶爾失敗、Mac 雲端機會卡死）。
"""

import gc
import time
import tkinter as tk

import numpy as np
import pytest

from apu_processing import gui, imageio
from apu_processing.i18n import set_language, tr

from .test_engine import H, W, _add_star, _nebula, _noise


@pytest.fixture(scope="session")
def tk_root():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("沒有顯示環境")
    root.geometry("1200x800")
    yield root
    root.destroy()


@pytest.fixture
def view(tk_root, tmp_path, monkeypatch):
    monkeypatch.setenv("APU_PROCESSING_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *a, **k: pytest.fail(f"error dialog: {a}"))
    set_language("zh")
    v = gui.ProcessingView(tk_root, tk_root)
    v.pack(fill="both", expand=True)
    tk_root.update()
    yield v
    v.close()
    v.destroy()
    del v
    gc.collect()   # 在主執行緒回收：不然 Tk 變數可能在背景執行緒被釋放（tkinter 的已知狀況）
    set_language("zh")


def _fits(tmp_path):
    img = np.stack([0.02 + _nebula() + _noise((H, W), 2e-4, c) for c in range(3)])
    rng = np.random.default_rng(5)
    for _ in range(40):
        _add_star(img, rng.uniform(20, H - 20), rng.uniform(20, W - 20), rng.uniform(0.05, 0.5), 3.0)
    path = tmp_path / "m42.fits"
    imageio.save_fits(path, img)
    return path


def _wait(root, cond, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        root.update()
        if cond():
            return
        time.sleep(0.02)
    pytest.fail("timeout")


def test_open_process_compare_and_save(view, tk_root, tmp_path):
    view.open_image(_fits(tmp_path))
    _wait(tk_root, lambda: view.current is not None and view.current_is_full and view.job is None)
    assert view.canvas.full is not None and view.canvas.full.shape == (3, H, W)
    assert "m42.fits" in view.doc_title.cget("text")
    view.view_var.set("original")
    tk_root.update()
    assert view.canvas.full is view.original_display
    view.view_var.set("current")
    # 改拉伸：只重算拉伸
    view.v["stretch"].set(70)
    _wait(tk_root, lambda: view.job is None and view.current.computed == ("stretch",) and view._debounce is None)
    assert view.previous_display is not None
    # 成品微調不重跑處理
    gen = view.generation
    view.d["saturation"].set(150)
    tk_root.update()
    assert view.generation == gen and view.canvas.adjust.saturation == 1.5
    out = tmp_path / "out.png"
    view.save(out)
    _wait(tk_root, lambda: view.status.cget("text") == tr("gui.status.saved", name="out.png"))
    assert not list(tmp_path.glob(".*saving*"))
    loaded, _ = imageio.load_image(out)
    assert loaded.shape == (3, H, W)


def test_language_switch_keeps_image(view, tk_root, tmp_path):
    view.open_image(_fits(tmp_path))
    _wait(tk_root, lambda: view.current is not None and view.current_is_full and view.job is None)
    view.lang_var.set("en")
    _wait(tk_root, lambda: view.open_btn.cget("text") == "Open", 5)
    assert view.canvas.full is not None
    assert view.auto_btn.cget("text") == "Recommended"


def test_rotate_flip_crop_and_reset(view, tk_root, tmp_path):
    view.open_image(_fits(tmp_path))
    _wait(tk_root, lambda: view.current is not None and view.current_is_full and view.job is None)
    view.rotate(1)
    _wait(tk_root, lambda: view.current is not None and view.current_is_full and view.job is None)
    assert view.source.shape == (3, W, H)
    assert np.array_equal(view.source, np.rot90(view.loaded, 1, axes=(1, 2)))
    view.flip(True)
    _wait(tk_root, lambda: view.current is not None and view.current_is_full and view.job is None)
    view.toggle_crop()
    assert view.canvas.crop_mode
    view.canvas.crop_box = (10, 20, 210, 320)     # 顯示中影像的座標
    view.apply_crop()
    _wait(tk_root, lambda: view.current is not None and view.current_is_full and view.job is None)
    assert view.source.shape == (3, 300, 200)
    shown = np.rot90(view.loaded, 1, axes=(1, 2))[:, :, ::-1][:, 20:320, 10:210]
    assert np.array_equal(view.source, shown)
    view.reset_geometry()
    _wait(tk_root, lambda: view.current is not None and view.current_is_full and view.job is None)
    assert view.source.shape == (3, H, W)


def test_view_keeps_events_to_itself(view, tk_root, tmp_path):
    """整合版會把好幾個畫面放進同一個視窗：View 不能用 bind_all 搶全視窗的事件。"""
    for event in ("<Button-1>", "<Escape>", "<MouseWheel>"):
        assert tk_root.bind_all(event) == ""
    # 點 View 裡的元件會關掉說明氣泡
    view.show_popover(view.open_btn, "說明")
    assert view.popover is not None
    view.status.event_generate("<Button-1>", x=1, y=1)
    tk_root.update()
    assert view.popover is None
    # 切換語言重建介面後，新的元件也有標籤
    view.lang_var.set("en")
    _wait(tk_root, lambda: view.open_btn.cget("text") == "Open", 5)
    assert view._tag in view.status.bindtags() and view._tag in view.canvas.bindtags()
    # is_busy：開檔處理中為真、做完為假
    assert not view.is_busy()
    view.open_image(_fits(tmp_path))
    _wait(tk_root, lambda: view.is_busy(), 10)
    _wait(tk_root, lambda: view.current is not None and view.current_is_full and not view.is_busy())


def _masters(tmp_path):
    """同一套器材疊出來的 Ha、OIII 單色 master（FILTER 寫在 header）。"""
    from astropy.io import fits

    paths = []
    for i, (name, sky, sigma, gain) in enumerate((("Ha", 0.012, 2e-4, 1.0), ("OIII", 0.020, 4e-4, 0.3))):
        img = np.stack([sky + gain * _nebula() + _noise((H, W), sigma, 10 + i)])
        rng = np.random.default_rng(7)
        for _ in range(40):
            _add_star(img, rng.uniform(20, H - 20), rng.uniform(20, W - 20), rng.uniform(0.05, 0.5), 3.0)
        header = fits.Header()
        header["FILTER"] = name
        path = tmp_path / f"ngc_{name}.fits"
        imageio.save_fits(path, img[0], header)
        paths.append(path)
    return paths


def test_update_badge_shows_only_for_a_newer_version(view, tk_root, monkeypatch):
    opened, fetched = [], []
    monkeypatch.setattr(gui.webbrowser, "open", opened.append)
    monkeypatch.setattr(gui.update, "fetch_latest", lambda *a, **k: fetched.append(1) or {})
    assert view.update_badge.winfo_manager() == ""                     # 一開始沒有
    same = {"tag_name": f"v{gui.__version__}", "assets": []}
    view.events.put(("update", same))
    _wait(tk_root, lambda: gui.update.cached() is not None)
    assert view.update_info is None and view.update_badge.winfo_manager() == ""
    zip_name = f"APUProcessing-99.0.0-{gui.update.platform_tag()}.zip"
    newer = {"tag_name": "v99.0.0", "html_url": "https://github.com/x/releases/tag/v99.0.0",
             "assets": [{"name": zip_name, "browser_download_url": "https://github.com/x/dl.zip"}]}
    view.events.put(("update", newer))
    _wait(tk_root, lambda: view.update_info is not None)
    assert view.update_badge.winfo_manager() == "pack" and "99.0.0" in view.update_label.cget("text")
    view.open_update()
    assert opened == ["https://github.com/x/dl.zip"]
    view.rebuild()                                                      # 換語言重建後還在
    assert view.update_badge.winfo_manager() == "pack"
    view.update_check_var.set(False)                                    # 說明選單關掉檢查
    assert view.update_badge.winfo_manager() == "" and not gui.update.enabled()
    view.update_check_var.set(True)                                     # 再打開：一天內用存起來的結果，不連網
    assert view.update_info.version == "99.0.0" and fetched == []


def test_long_titles_are_cut_with_an_ellipsis(tk_root):
    from tkinter import font
    f = font.Font(tk_root, size=9)
    assert gui._ellipsize("NGC7635.fits", f, 1000) == "NGC7635.fits"
    cut = gui._ellipsize("很長的檔名" * 10, f, 120)
    assert cut.endswith("…") and f.measure(cut) <= 120 and len(cut) > 3


def test_compose_title_is_short():
    assert gui._compose_title("SHO", ["NGC2244_S", "NGC2244_H", "NGC2244_O"]) == "SHO · NGC2244 (S + H + O)"
    assert gui._compose_title("HOO", ["M42_Ha", "M43_Ha"]) == "HOO · M42_Ha + M43_Ha"   # 不在分隔符號中間切
    long = gui._compose_title("RGB", ["a" * 30, "b" * 30, "c" * 30])
    assert len(long) == 60 and long.endswith("…")


def test_open_several_masters_combines_them(view, tk_root, tmp_path):
    from astropy.io import fits

    done = lambda: view.current is not None and view.current_is_full and view.job is None  # noqa: E731
    view.open_images(_masters(tmp_path))
    _wait(tk_root, done)
    assert view.composer is not None and view.compose_settings.preset == "HOO"
    assert view.source.shape == (3, H, W)
    assert view.doc_title.cget("text") == "HOO · ngc (Ha + OIII)"
    # 窄帶預設不校色，而且不改到單張影像的設定
    assert view.current.balance is None and view.v["color_enabled"].get()
    # 調 OIII 強度：重新合成、從頭處理
    before = view.loaded
    view.compose_strength_vars[1].set(200)
    _wait(tk_root, lambda: view.loaded is not before and done() and view._compose_debounce is None)
    assert view.compose_settings.channels[1].strength == 2.0
    assert view.compose_palette_var.get() == 0 and "palette" not in view.current.computed
    # 換成 SHO：哈伯色調預設 100%
    view.compose_preset_var.set("SHO")
    _wait(tk_root, lambda: view.compose_settings.preset == "SHO" and done() and "palette" in view.current.computed)
    assert view.compose_palette_var.get() == 100
    # 換成 RGB：預設校色、沒有哈伯色調、面板重建
    view.compose_preset_var.set("RGB")
    _wait(tk_root, lambda: view.compose_settings.preset == "RGB" and done() and view.compose_color_var.get())
    assert len(view.compose_strength_vars) == 3 and view.compose_palette_var.get() == 0
    view.compose_preset_var.set("HOO")
    _wait(tk_root, lambda: view.compose_settings.preset == "HOO" and done())
    out = tmp_path / "hoo.fits"
    view.save(out)
    _wait(tk_root, lambda: view.status.cget("text") == tr("gui.status.saved", name="hoo.fits"))
    header = fits.getheader(out)
    assert header["APUCOMP"] == "HOO" and "FILTER" not in header
    # 再開一張一般影像：離開合成模式
    view.open_image(_fits(tmp_path))
    _wait(tk_root, lambda: view.composer is None and done())
    assert view.current.balance is not None


def test_open_recipe_with_coverage_and_suggested_crop(view, tk_root, tmp_path):
    import json

    from astropy.io import fits

    ha, oiii = _masters(tmp_path)
    cov = np.full((H, W), 20, np.uint16)
    cov[:, :64] = 4                                   # 左邊沒裁切、只有幾張蓋到
    outputs = []
    for path in (ha, oiii):
        cov_path = path.with_name(f"{path.stem}_coverage.fits")
        hdu = fits.PrimaryHDU(cov)
        hdu.header["ROWORDER"] = "TOP-DOWN"
        hdu.writeto(cov_path)
        outputs.append({"align_group": "QHY @ 250mm", "filter": path.stem.split("_")[1], "frames": 20,
                        "file": path.name, "coverage": cov_path.name})
    record = tmp_path / "ngc.recipe.json"
    record.write_text(json.dumps({"target": "ngc", "outputs": outputs}), encoding="utf-8")

    done = lambda: view.current is not None and view.current_is_full and view.job is None  # noqa: E731
    view.open_images([record])
    _wait(tk_root, lambda: view.composer is not None and done())
    assert view.compose_settings.preset == "HOO" and view.coverage is not None
    assert view.processor.sample_mask is not None and not view.processor.sample_mask[:, :64].any()
    assert "依覆蓋率建議裁切" in view.status.cget("text")          # 處理完提示可以建議裁切
    assert view.suggest_crop_btn.instate(["!disabled"])
    view.suggest_crop()
    assert view.canvas.crop_mode and view.canvas.crop_box[0] >= 64 and view.canvas.crop_box[2] == W
    view.apply_crop()
    _wait(tk_root, done)
    assert view.source.shape[-1] <= W - 64 and view.processor.sample_mask is None    # 裁完整張都夠
    assert view.suggest_crop_btn.instate(["disabled"])


def test_masters_of_different_size_are_refused(view, tk_root, tmp_path, monkeypatch):
    errors = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *a, **k: errors.append(a))
    ha, oiii = _masters(tmp_path)
    data, header = imageio.load_image(oiii)
    imageio.save_fits(oiii, data[:-20], header)
    view.open_images([ha, oiii])
    _wait(tk_root, lambda: errors, 30)
    assert "尺寸不同" in errors[0][1] and view.composer is None


def test_language_callback_and_hidden_switch(tk_root, tmp_path, monkeypatch):
    """整合版的外殼傳 on_language 自己換語言；show_language=False 時頂部列不顯示切換。"""
    from apu_processing.darkroom import Segmented

    monkeypatch.setenv("APU_PROCESSING_SETTINGS", str(tmp_path / "settings.json"))
    set_language("zh")
    calls = []

    def shell(lang):
        calls.append(lang)
        set_language(lang)
        v.rebuild()

    v = gui.ProcessingView(tk_root, tk_root, on_language=shell)
    v.pack(fill="both", expand=True)
    tk_root.update()
    try:
        v.lang_var.set("en")
        _wait(tk_root, lambda: v.open_btn.cget("text") == "Open", 5)
        assert calls == ["en"]
        assert not (tmp_path / "settings.json").exists()      # 存不存語言由外殼決定
        # 外殼直接換語言再 rebuild：切換鈕跟著換，不會再呼叫 callback
        set_language("zh")
        v.rebuild()
        tk_root.update()
        assert v.lang_var.get() == "zh" and v.open_btn.cget("text") == tr("gui.btn.open")
        assert calls == ["en"]
    finally:
        v.close()
        v.destroy()
    del v, shell
    gc.collect()

    hidden = gui.ProcessingView(tk_root, tk_root, show_language=False)
    hidden.pack(fill="both", expand=True)
    tk_root.update()

    def segments(w):
        found = [w] if isinstance(w, Segmented) else []
        for c in w.winfo_children():
            found += segments(c)
        return found

    try:
        assert segments(hidden) and not [w for w in segments(hidden) if w.var is hidden.lang_var]
    finally:
        hidden.close()
        hidden.destroy()
    del hidden
    gc.collect()
    set_language("zh")


def _shown(canvas):
    """畫布目前畫出來的像素 (H, W, 3)。"""
    canvas.render()
    from PIL import ImageTk
    return np.asarray(ImageTk.getimage(canvas._photo).convert("RGB"))


def _event(x, y):
    e = tk.Event()
    e.x, e.y = x, y
    return e


def test_canvas_compare_split_and_quick_zoom(tk_root):
    from apu_processing.canvas import ImageCanvas
    from apu_processing.display import DisplayAdjustments

    c = ImageCanvas(tk_root, None)
    c.pack(fill="both", expand=True)
    tk_root.update()
    try:
        w, h = c.winfo_width(), c.winfo_height()
        c.set_image(np.full((3, h // 2, w // 2), 0.8, np.float32), pixel_scale=2)       # 右邊是縮圖（快速預覽）
        c.set_compare(np.full((3, h // 2 * 2, w // 2 * 2), 0.2, np.float32), 1.0, DisplayAdjustments(), ("A", "B"))
        px = _shown(c)
        assert px[h // 2, w // 4, 0] == 51 and px[h // 2, w * 3 // 4, 0] == 204
        c._press(_event(w // 2, 50))                       # 抓住分割線往左拖：不是平移
        c._motion(_event(w // 4, 50))
        c._release(_event(w // 4, 50))
        assert abs(c.split - 0.25) < 0.01 and c.zoom is None
        px = _shown(c)
        assert px[h // 2, w // 8, 0] == 51 and px[h // 2, w // 2, 0] == 204
        c.set_adjustments(DisplayAdjustments(exposure=-1.0))        # 成品微調只影響右邊
        px = _shown(c)
        assert px[h // 2, w // 8, 0] == 51 and px[h // 2, w // 2, 0] == 102
        c.set_image(np.full((3, h, w), 0.5, np.float32))            # 換圖就離開對照
        assert not c.comparing

        # 轉滾輪：先粗略、停手後補精細，兩者位置一致
        ramp = np.repeat(np.repeat(np.linspace(0, 1, 3000, dtype=np.float32)[None, None], 2000, 1), 3, 0)
        c.adjust = DisplayAdjustments()
        c.set_image(ramp, keep_view=False)
        c.zoom_at(w / 3, h / 2, 1.3)
        assert c._refine_job is not None
        c.render(quick=True)
        from PIL import ImageTk
        rough = np.asarray(ImageTk.getimage(c._photo).convert("RGB")).astype(int)
        fine = _shown(c).astype(int)
        assert np.abs(rough - fine).max() <= 2
        _wait(tk_root, lambda: c._refine_job is None, 5)
    finally:
        c.destroy()


def test_compare_view_and_pixel_values(view, tk_root, tmp_path):
    view.open_image(_fits(tmp_path))
    _wait(tk_root, lambda: view.current is not None and view.current_is_full and view.job is None)
    view.view_var.set("compare")
    tk_root.update()
    c = view.canvas
    assert c.comparing and c._left.full is view.original_display and c.full is view.current.display
    before = c._left.adjust
    view.d["saturation"].set(150)
    assert c._left.adjust is before and c._layer.adjust.saturation == 1.5
    # 右半邊是處理後的值、左半邊是原始值；座標是原始檔的
    x, y = c.to_screen(W * 0.75 + 0.5, 100.5)
    c._hover(_event(round(x), round(y)))
    ix, iy = (int(v) for v in c.hover_point())
    text = view.summary.cget("text")
    assert f"{ix}, {iy}" in text and "處理後" in text and f"R {view.current.linear[0, iy, ix]:.4f}" in text
    x, y = c.to_screen(W * 0.25 + 0.5, 100.5)
    c._hover(_event(round(x), round(y)))
    ix, iy = (int(v) for v in c.hover_point())
    assert f"原始 R {view.source[0, iy, ix]:.4f}" in view.summary.cget("text")
    c._leave(_event(0, 0))
    assert "原始" not in view.summary.cget("text")
    # 翻轉之後，同一個畫面位置換回原始檔座標；重新處理後仍留在對照
    view.flip(True)
    _wait(tk_root, lambda: view.current is not None and view.current_is_full and view.job is None)
    assert view.view_var.get() == "compare" and c.comparing
    x, y = c.to_screen(10.5, 20.5)
    c._hover(_event(round(x), round(y)))
    ix, iy = (int(v) for v in c.hover_point())
    assert f"{W - 1 - ix}, {iy}" in view.summary.cget("text")
    view.toggle_crop()
    assert view.view_var.get() == "original" and not c.comparing


def test_open_dialog_types_follow_language(view, monkeypatch):
    seen = []
    monkeypatch.setattr(gui.filedialog, "askopenfilenames", lambda **k: seen.append(k["filetypes"]) or ())
    view.ask_open()
    set_language("en")
    view.ask_open()
    assert [t[0][0] for t in seen] == ["影像", "Images"] and seen[1][-1] == ("All files", "*")


def test_undebayered_frames_are_refused(view, tk_root, tmp_path, monkeypatch):
    from astropy.io import fits

    errors = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *a, **k: errors.append(a))
    header = fits.Header()
    header["BAYERPAT"] = "GRBG"
    flat = 0.1 + _noise((H, W), 2e-3, 3)
    assert not imageio.is_undebayered(flat, header)            # 只剩 header、沒有棋盤格：照常開
    raw = flat.copy()
    raw[::2, 1::2] *= 0.8
    raw[1::2, ::2] *= 0.7
    assert imageio.is_undebayered(raw, header) and not imageio.is_undebayered(raw, fits.Header())
    path = tmp_path / "light.fits"
    imageio.save_fits(path, raw, header)
    view.open_image(path)
    _wait(tk_root, lambda: errors, 30)
    assert "解拜耳" in errors[0][1] and view.source is None


def test_changes_preview_first_and_apply_on_request(view, tk_root, tmp_path, monkeypatch):
    """大圖改設定：只更新快速預覽與 1:1 小預覽，按「套用到整張」才跑完整的；沒套用就儲存會先套用。"""
    monkeypatch.setattr(gui, "QUICK_LIMIT", 500)
    full = lambda: view.result is not None and view.current_is_full and view.job is None  # noqa: E731
    settled = lambda: view.preview_job is None and view.region_job is None and view._debounce is None \
        and view._region_debounce is None  # noqa: E731
    view.open_image(_fits(tmp_path))
    _wait(tk_root, full)
    first = view.result
    lp = view.loupe
    assert view.apply_btn.instate(["disabled"]) and lp.picture().image is first.display
    # 點影像：小預覽跟過去，框也跟著
    c = view.canvas
    x, y = c.to_screen(W * 0.4, H * 0.6)
    c._press(_event(round(x), round(y)))
    c._release(_event(round(x), round(y)))
    x0, y0, x1, y1 = lp.view_box()
    assert abs((x0 + x1) / 2 - W * 0.4) < 3 and abs((y0 + y1) / 2 - H * 0.6) < 3 and c.marker == (x0, y0, x1, y1)

    view.v["stretch"].set(80)
    _wait(tk_root, lambda: view._debounce is None and settled() and view.has_changes())
    assert view.result is first and not view.current_is_full and view.apply_btn.instate(["!disabled"])
    region = lp.picture()
    assert region is lp.region and region.image.shape[-1] < W
    lp._press(_event(50, 50))                                  # 按住看套用前
    assert lp.picture().image is first.display
    lp._release(_event(50, 50))
    assert lp.picture() is region
    lp._press(_event(50, 50))                                  # 拖遠一點：停手後算新的位置
    lp._motion(_event(250, 50))
    lp._release(_event(250, 50))
    _wait(tk_root, lambda: lp.region is not region and settled())
    assert lp.region.covers(lp.view_box())

    view.v["stretch"].set(50)                                  # 改回來：直接回到整張結果
    _wait(tk_root, lambda: view._debounce is None and view.current is first)
    assert not view.has_changes() and view.apply_btn.instate(["disabled"])

    view.v["stretch"].set(80)
    _wait(tk_root, lambda: settled() and lp.region is not None)
    expected, box = lp.region.image, lp.view_box()
    ox, oy = lp.region.origin
    view.apply_changes()
    _wait(tk_root, lambda: full() and view.result is not first)
    assert view.result.computed == ("stretch",) and view.previous_display is first.display
    a = view.result.display[:, box[1]:box[3], box[0]:box[2]]
    b = expected[:, box[1] - oy:box[3] - oy, box[0] - ox:box[2] - ox]
    assert np.abs(a - b).mean() < 0.004

    second = view.result
    view.v["stretch"].set(30)
    _wait(tk_root, lambda: settled() and view.has_changes())
    out = tmp_path / "late.png"
    view.save(out)
    _wait(tk_root, out.exists)
    assert view.result is not second and not view.has_changes()


def test_recommended_applies_right_away(view, tk_root, tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "QUICK_LIMIT", 500)
    view.v["stretch"].set(80)
    view.open_image(_fits(tmp_path))
    _wait(tk_root, lambda: view.result is not None and view.job is None)
    first = view.result
    view.apply_recommended()
    _wait(tk_root, lambda: view.result is not first and view.job is None)
    assert view.applied == gui.pipeline.ProcessingSettings() and not view.has_changes()


def test_panel_width_is_remembered(view, tk_root):
    view.set_panel_width(420)
    assert gui.load_settings()["panel_width"] == 420 and view._panel_width() == 420
    view.set_panel_width(10)                                   # 不能比預設窄
    assert view._panel_width() == gui.Darkroom.panel_width


def test_stage_track_follows_the_processing_steps(view, tk_root, tmp_path):
    seen = []
    view.progress.set, original = (lambda stage: (seen.append(stage), original(stage))), view.progress.set
    view.open_image(_fits(tmp_path))
    _wait(tk_root, lambda: view.current_is_full and view.job is None)
    assert [s for s in seen if s] == list(gui.STAGES)


def test_slider_fills_from_zero_and_snaps(view, tk_root):
    s = view.denoise_slider.scale
    s.set_value(33.4)
    assert view.v["denoise"].get() == 33
    s._nudge(1)
    assert view.v["denoise"].get() == 34
    s.set_value(1000)
    assert view.v["denoise"].get() == 100
