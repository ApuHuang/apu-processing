"""介面文字：繁體中文（預設）與英文，用詞與 APU Astro 系列一致。

程式裡只放代號，顯示時才用 tr() 依目前語言轉成文字。兩份的代號必須一致（tests/test_i18n.py 會檢查）。

引擎的警告與錯誤存成 Msg（代號＋參數），顯示時才轉成文字：介面換語言後，已經產生的訊息也跟著換。
"""

from __future__ import annotations

APP_NAME = "APU Processing"
APP_SUBTITLE = "Astrophotography Processing Utility"

LANGUAGES = {"zh": "繁體中文", "en": "English"}
DEFAULT_LANGUAGE = "zh"
_language = DEFAULT_LANGUAGE


def set_language(lang: str) -> None:
    global _language
    if lang not in LANGUAGES:
        raise ValueError(f"unsupported language: {lang}")
    _language = lang


def get_language() -> str:
    return _language


def tr(key: str, **kw: object) -> str:
    text = _CATALOG[_language].get(key)
    if text is None:
        text = _CATALOG[DEFAULT_LANGUAGE][key]
    return text.format(**kw) if kw else text


class Msg:
    """延後翻譯的訊息：str() 時才依目前語言產生文字。參數本身也可以是 Msg。"""

    __slots__ = ("key", "kw")

    def __init__(self, key: str, **kw: object):
        self.key, self.kw = key, kw

    def __str__(self) -> str:
        return tr(self.key, **self.kw)

    def __repr__(self) -> str:
        return f"Msg({self.key!r}, {self.kw!r})"

    def __contains__(self, text: str) -> bool:
        return text in str(self)


_ZH: dict[str, str] = {
    # 讀寫
    "msg.unsupported_format": "不支援的檔案格式：{name}",
    "msg.no_image_data": "{name} 裡沒有影像資料",
    "msg.bad_shape": "{name} 的影像維度不支援：{shape}（要單色或 RGB）",
    "msg.undebayered": "{name} 是彩色相機還沒解拜耳的單張原始檔。這個程式處理疊好的影像，請先疊圖再開",
    "msg.bad_channels": "{name} 有 {n} 個色版，只支援 1 或 3 個",
    # 合成
    "msg.compose_empty": "沒有要合成的影像",
    "msg.compose_not_mono": "{name} 是彩色影像；合成只接受單色的 master（每個濾鏡一張）",
    "msg.compose_blank": "{name} 整張都是同一個值（例如全黑），沒有影像內容；請重新疊圖",
    "msg.recipe_unreadable": "{name} 不是看得懂的疊圖紀錄",
    "msg.recipe_empty": "{name} 列出的 master 都找不到（要跟紀錄檔放在同一個資料夾）",
    "msg.compose_size": "{name}（{size}）跟 {first}（{first_size}）尺寸不同，可能不是同一套器材一起疊出來的；"
                        "合成需要已經對齊、尺寸相同的影像",
    # 介面共用
    "gui.details": "說明",
    "gui.no_image": "尚未開啟影像",
    "gui.mono": "（單色）",
    "gui.empty.hint": "開啟疊好、還沒拉伸的影像，自動處理成成品\nFIT／FITS／FTS、TIFF、PNG",
    # 頂部列
    "gui.btn.open": "開啟",
    "gui.btn.open.help": "開啟未拉伸的線性影像（{shortcut}）；開啟後自動用建議設定處理。"
                         "一次選好幾張單色 master（Ha、OIII、SII 或 R、G、B）就會合成成彩色；"
                         "開疊圖紀錄（.recipe.json）會一次開那次疊出來的所有 master",
    "gui.btn.save": "儲存",
    "gui.btn.save.help": "PNG／JPEG／TIFF 存成品（含成品微調）；FITS 存線性處理結果",
    "gui.btn.recommended": "建議設定",
    "gui.btn.recommended.help": "所有處理、拉伸與成品微調恢復建議值，重新處理",
    "gui.view.original": "原圖",
    "gui.view.previous": "上次結果",
    "gui.view.current": "目前結果",
    "gui.view.compare": "對照",
    "gui.group.loupe": "1:1 預覽",
    "gui.group.loupe.info": "只處理看得到的這一小塊，改設定約 1 秒就看得到實際的樣子，跟整張處理後幾乎一樣。\n在影像上點一下，選要看哪裡（影像上的框就是這一塊）；在預覽裡拖曳可以移動。\n按住預覽不動，看改之前的樣子。\n滿意了按「套用到整張」；沒套用就儲存的話，會先套用再存。\n開關去光、校色要重新分析整張，第一次會等比較久。",
    "gui.btn.apply_all": "套用到整張",
    "gui.btn.apply_all.help": "用目前的設定處理整張影像",
    "gui.loupe.waiting": "計算中…",
    "gui.loupe.applied": "套用前",
    "gui.loupe.original": "原圖",
    "gui.view.compare.help": "左邊原圖（只拉伸）、右邊目前結果；拖曳中間的線比較",
    "gui.compare.before": "原圖",
    "gui.compare.after": "成品",
    "gui.pixel.original": "原始",
    "gui.pixel.processed": "處理後",
    "gui.filetype.images": "影像",
    "gui.filetype.recipe": "疊圖紀錄",
    "gui.filetype.all": "所有檔案",
    # 選單
    # 滑鼠停在選項上的說明
    "gui.tip.background": "扣掉光害和暗角造成的大範圍明暗。星雲不會被當成光害。",
    "gui.tip.color": "用星點的平均顏色做白平衡。窄帶合成的星點不是真實顏色，通常不用開。",
    "gui.tip.denoise_on": "壓掉細顆粒和彩色雜點，星雲結構會保留。",
    "gui.tip.denoise": "越高天空越平滑；太高看起來會像塑膠，太低顆粒明顯。",
    "gui.tip.detail": "縮小星點、把拉長的星點變圓，並加強星雲細部。",
    "gui.tip.stars": "越高星點越小；0% 不縮。太高時星點會顯得生硬。",
    "gui.tip.sharpen": "加強星雲最細的紋理。素材噪聲多時調太高，顆粒也會變明顯。",
    "gui.tip.stretch": "越高暗部拉得越亮，淡星雲越明顯，噪聲也越看得到。50% 是自動算出來的深度。",
    "gui.tip.sky": "乾淨天空在成品上的亮度。太低會吃掉淡星雲，太高畫面會灰。",
    "gui.tip.bg_color": "讓背景帶一點暗處星雲的顏色。覺得背景太紅或太藍就調低；0% 是中性灰。",
    "gui.tip.linked": "三色用同一個拉伸，顏色比例最忠實。沒校色的素材可以關掉。",
    "gui.tip.exposure": "整張變亮或變暗。只影響成品，不用重新處理。",
    "gui.tip.contrast": "拉開或縮小明暗差距。太高時暗部會變黑、亮部會爆掉。",
    "gui.tip.saturation": "顏色的濃淡，100% 是不變。太高時彩色雜點會跟著變明顯。",
    "gui.tip.green_removal": "把偏綠的地方拉回來，紅色和藍色的主體不受影響。",
    "gui.tip.compose_strength": "這個通道在成品裡有多明顯，100% 是預設。調高時它的噪聲也會變明顯。",
    "gui.tip.palette": "把多出來的綠色換成金、藍色調，亮度不變。",
    "gui.version.help": "版本資訊與更新",
    "gui.menu.about": "關於 APU Processing",
    "gui.menu.file": "檔案",
    "gui.menu.open": "開啟…",
    "gui.menu.save": "儲存…",
    "gui.menu.view": "顯示",
    "gui.menu.fit": "符合視窗",
    "gui.menu.actual": "100%",
    "gui.menu.window": "視窗",
    "gui.menu.help": "說明",
    "gui.menu.check_updates": "開啟時檢查新版本",
    "gui.menu.releases": "下載頁面",
    "gui.update.badge": "↓ 新版 v{version}",
    "gui.update.help": "有新版本 {version}（目前是 {current}）。按一下用瀏覽器下載：{file}\n"
                       "只會連到 GitHub 查版本，一天最多一次；不想檢查可以在「說明」選單關掉。",
    "gui.update.page": "下載頁面",
    "gui.confirm.quit": "還在處理中，確定要結束嗎？",
    # 面板
    "gui.group.info": "影像",
    "gui.group.info.info": "尺寸：影像的寬 × 高。\n噪聲：拉伸用的 8 px 尺度噪聲（處理後量）。\n校色倍率：紅／綠／藍各乘了多少（讓星點平均顏色接近白色）。",
    "gui.metric.size": "尺寸",
    "gui.btn.rotate_left": "左轉 90°",
    "gui.btn.rotate_right": "右轉 90°",
    "gui.btn.flip_h": "左右翻轉",
    "gui.btn.flip_v": "上下翻轉",
    "gui.btn.crop": "裁切",
    "gui.btn.crop.help": "在畫面上拖出要保留的範圍，再按「套用」；疊圖邊緣的壞邊可以先裁掉，去光與拉伸只分析保留的範圍",
    "gui.btn.cancel_crop": "取消裁切",
    "gui.btn.apply_crop": "套用",
    "gui.btn.reset_geometry": "還原",
    "gui.btn.reset_geometry.help": "取消所有裁切、旋轉與翻轉，回到原始檔（原始檔本來就不會被修改）",
    "gui.btn.suggest_crop": "依覆蓋率建議裁切",
    "gui.btn.suggest_crop.help": "疊圖邊緣被較少張蓋到、噪聲高；畫出覆蓋達最多張數 90% 的最大範圍，確認後按「套用」。\n"
                                 "要有疊圖輸出的覆蓋率圖（master 旁邊加 _coverage 的檔案）才能用",
    "gui.status.crop_suggested": "已畫出覆蓋足夠的範圍，可以再拖動調整，按「套用」裁切",
    "gui.status.crop": "拖出要保留的範圍，按「套用」",
    "gui.metric.noise": "噪聲",
    "gui.metric.color": "校色倍率",
    "gui.group.compose": "合成",
    "gui.group.compose.info": "把幾張單色 master 組成一張彩色影像，再照下面的步驟處理。\nHOO：Ha → 紅，OIII → 綠與藍。SHO：SII → 紅，Ha → 綠，OIII → 藍。RGB：R、G、B 各一張。\n開檔時依每張的濾鏡（FILTER）自動對應，Ha／H、OIII／O、SII／S 這類常見寫法都認得；對錯了可以在下拉選單改。\n各通道先扣自己的天空、再把噪聲調成一樣大才組合，所以天空顆粒一致，弱的通道不會被放大成一片噪聲。想讓某個通道更明顯，就把它的強度調高（100% 是預設）。\n哈伯色調：拉伸後把多出來的綠色換成金、藍色調，亮度不變（SHO 預設 100%，其他 0%）。\n窄帶合成的星點顏色不是真實顏色，所以 HOO、SHO 預設不校色。",
    "gui.compose.none": "（不使用）",
    "gui.slider.compose_strength": "強度",
    "gui.slider.palette": "哈伯色調",
    "gui.group.processing": "處理",
    "gui.group.processing.info": "去光梯度：扣掉光害與暗角造成的大範圍明暗，星雲不會被當成光害扣掉。\n校色：用星點的平均顏色做白平衡（不需要星表）。\n降噪：壓掉細顆粒與色彩噪聲，保留星雲結構；約保留一半原本的顆粒，看起來自然、不會變成塑膠感。\n細節與縮星：縮小星點（光通量不變、不會有黑圈），並加強星雲的細部。",
    "gui.toggle.background": "去光梯度",
    "gui.toggle.color": "校色",
    "gui.toggle.denoise_on": "降噪",
    "gui.slider.denoise": "降噪強度",
    "gui.toggle.detail": "細節與縮星",
    "gui.slider.stars": "縮星",
    "gui.slider.sharpen": "星雲細節",
    "gui.group.stretch": "拉伸",
    "gui.group.stretch.info": "依畫面剩下的噪聲自動決定拉多深：乾淨的素材拉得深，噪聲多的拉得淺，噪聲不會被拉出來。\n拉伸強度：在自動的基礎上加減；50% 是預設（以 17 組實拍的人工後製成品校準，星雲亮度與看得到的噪聲都跟成品差不多）。\n天空亮度：乾淨天空在成品上的亮度。\n背景保留色彩：背景帶上暗處微弱星雲的顏色（滿版 Hα 的暗紅、反射星雲的藍），亮度不變；乾淨的天空幾乎不受影響。預設 50%；0% 把最暗的天空校成中性。程式分不出暗處是光害還是微弱的星雲，覺得背景太紅或太藍就往下調。\n三色連動：三色共用同一個拉伸尺度，顏色比例最忠實；未校色的素材可以關掉。",
    "gui.slider.stretch": "拉伸強度",
    "gui.slider.sky": "天空亮度",
    "gui.slider.bg_color": "背景保留色彩",
    "gui.toggle.linked": "三色連動",
    "gui.group.finishing": "成品微調",
    "gui.group.finishing.info": "只影響畫面與 PNG／JPEG／TIFF 成品，FITS 仍是線性資料；調整時不用重新處理。\n去綠：把比紅藍平均還綠的部分拉回來，紅色或藍色為主的地方不受影響。\n曲線：拖曳控制點；雙擊空白處新增、雙擊控制點刪除。",
    "gui.slider.exposure": "明暗",
    "gui.slider.contrast": "對比",
    "gui.slider.saturation": "飽和度",
    "gui.slider.green_removal": "去綠",
    "gui.curves": "曲線",
    "gui.curve.master": "主控",
    "gui.curve.red": "紅",
    "gui.curve.green": "綠",
    "gui.curve.blue": "藍",
    "gui.btn.reset_curve": "重設這條曲線",
    "gui.btn.reset_finishing": "重設成品微調",
    # 狀態列
    "gui.status.start": "開啟一張影像開始",
    "gui.status.opening": "正在開啟 {name}…",
    "gui.status.opening_many": "正在開啟 {n} 張影像並合成…",
    "gui.status.composing": "合成中…",
    "gui.status.processing": "處理中…",
    "gui.status.quick": "快速預覽（完整結果處理中…）",
    "gui.status.done": "完成（{s} 秒）",
    "gui.status.pending": "設定已變更，目前是快速預覽；按「套用到整張」處理完整尺寸",
    "gui.status.apply_then_save": "先套用設定，完成後儲存 {name}…",
    "gui.status.done_coverage": "完成（{s} 秒）；邊緣有覆蓋不足的區域，可以按「依覆蓋率建議裁切」",
    "gui.status.recipe_groups": "這份紀錄有 {n} 套器材，先開 master 最多的「{group}」",
    "gui.status.saving": "正在儲存 {name}…",
    "gui.status.saved": "已儲存 {name}",
    "gui.status.error": "發生錯誤",
    "gui.summary.zoom": "縮放 {z}%",
    "gui.error.open": "無法開啟 {name}",
    "gui.error.compose": "無法合成這幾張影像",
    "gui.error.process": "處理時發生錯誤",
    "gui.error.save": "無法儲存 {name}",
    "gui.save.fits": "FITS（線性）",
    # 處理階段
    "stage.background": "去光梯度…",
    "stage.color": "校色…",
    "stage.denoise": "降噪…",
    "stage.detail": "細節與星點…",
    "stage.stretch": "拉伸…",
    "stage.palette": "哈伯色調…",
    "stage.done": "完成",
}

_EN: dict[str, str] = {
    "msg.unsupported_format": "Unsupported file format: {name}",
    "msg.no_image_data": "{name} contains no image data",
    "msg.bad_shape": "Unsupported image dimensions in {name}: {shape} (mono or RGB only)",
    "msg.undebayered": "{name} is a single raw frame from a color camera that has not been debayered. "
                       "This app processes stacked images, so please stack your frames first",
    "msg.bad_channels": "{name} has {n} channels; only 1 or 3 are supported",
    "msg.compose_empty": "No images to combine",
    "msg.compose_not_mono": "{name} is a color image; combining takes mono masters (one per filter)",
    "msg.recipe_unreadable": "{name} is not a stacking record this app can read",
    "msg.recipe_empty": "None of the masters listed in {name} were found (they must be in the same folder as the record)",
    "msg.compose_blank": "{name} has the same value everywhere (for example all black) and no image content; "
                         "please stack it again",
    "msg.compose_size": "{name} ({size}) and {first} ({first_size}) differ in size and were probably not stacked "
                        "together with the same equipment; combining needs aligned images of the same size",
    "gui.details": "Details",
    "gui.no_image": "No image open",
    "gui.mono": "(mono)",
    "gui.empty.hint": "Open a stacked, unstretched image and it is processed for you\nFIT/FITS/FTS, TIFF, PNG",
    "gui.btn.open": "Open",
    "gui.btn.open.help": "Open an unstretched linear image ({shortcut}); it is processed with the recommended settings. "
                         "Select several mono masters (Ha, OIII, SII or R, G, B) at once to combine them into color; "
                         "open a stacking record (.recipe.json) to load every master from that stacking run",
    "gui.btn.save": "Save",
    "gui.btn.save.help": "PNG/JPEG/TIFF save the finished image (with finishing); FITS saves the linear result",
    "gui.btn.recommended": "Recommended",
    "gui.btn.recommended.help": "Reset processing, stretch and finishing to the recommended values and reprocess",
    "gui.view.original": "Original",
    "gui.view.previous": "Previous",
    "gui.view.current": "Current",
    "gui.view.compare": "Compare",
    "gui.group.loupe": "1:1 preview",
    "gui.group.loupe.info": "Processes only the small area shown, so a changed setting appears at full size in about a second, almost exactly as in the full result.\nClick the image to choose what to look at (the frame on the image marks it); drag inside the preview to move.\nHold the mouse still on the preview to see how it was before your changes.\nPress \"Apply to image\" when you like it; saving with unapplied changes applies them first.\nTurning gradient removal or color calibration on or off needs a new analysis of the whole image, so the first preview takes longer.",
    "gui.btn.apply_all": "Apply to image",
    "gui.btn.apply_all.help": "Process the whole image with the current settings",
    "gui.loupe.waiting": "Working…",
    "gui.loupe.applied": "Before",
    "gui.loupe.original": "Original",
    "gui.view.compare.help": "Original (stretched only) on the left, current result on the right; drag the line to compare",
    "gui.compare.before": "Original",
    "gui.compare.after": "Result",
    "gui.pixel.original": "Original",
    "gui.pixel.processed": "Processed",
    "gui.filetype.images": "Images",
    "gui.filetype.recipe": "Stacking record",
    "gui.filetype.all": "All files",
    # 滑鼠停在選項上的說明
    "gui.tip.background": "Removes the large-scale brightness from light pollution and vignetting. Nebulae are left alone.",
    "gui.tip.color": "White balance from the average star color. Narrowband stars have no real color, so it is usually left off there.",
    "gui.tip.denoise_on": "Removes fine grain and color speckle while keeping nebular structure.",
    "gui.tip.denoise": "Higher makes the sky smoother; too high looks plastic, too low leaves visible grain.",
    "gui.tip.detail": "Makes stars smaller and rounder and sharpens nebular detail.",
    "gui.tip.stars": "Higher makes stars smaller; 0% leaves them as they are. Too high makes them look harsh.",
    "gui.tip.sharpen": "Strengthens the finest nebular texture. On noisy data, too much also brings out grain.",
    "gui.tip.stretch": "Higher lifts the dark areas more: faint nebulosity shows better, and so does noise. 50% is the automatic depth.",
    "gui.tip.sky": "How bright clean sky ends up. Too low hides faint nebulosity, too high looks gray.",
    "gui.tip.bg_color": "Tints the background with the color of faint nebulosity. Lower it if the background looks too red or blue; 0% is neutral.",
    "gui.tip.linked": "One stretch for all three channels keeps color ratios. Turn it off for uncalibrated data.",
    "gui.tip.exposure": "Brightens or darkens the whole picture. Affects only the finished image; nothing is reprocessed.",
    "gui.tip.contrast": "Widens or narrows the difference between dark and bright. Too much crushes shadows and clips highlights.",
    "gui.tip.saturation": "How vivid colors are; 100% is unchanged. Too much also brings out color noise.",
    "gui.tip.green_removal": "Pulls back areas that are too green; red and blue subjects are untouched.",
    "gui.tip.compose_strength": "How strongly this channel shows; 100% is the default. Raising it also raises its noise.",
    "gui.tip.palette": "Turns excess green into gold and blue tones without changing brightness.",
    "gui.version.help": "Version and updates",
    "gui.menu.about": "About APU Processing",
    "gui.menu.file": "File",
    "gui.menu.open": "Open…",
    "gui.menu.save": "Save…",
    "gui.menu.view": "View",
    "gui.menu.fit": "Fit to Window",
    "gui.menu.actual": "100%",
    "gui.menu.window": "Window",
    "gui.menu.help": "Help",
    "gui.menu.check_updates": "Check for New Versions at Startup",
    "gui.menu.releases": "Download Page",
    "gui.update.badge": "↓ New v{version}",
    "gui.update.help": "Version {version} is available (you have {current}). Click to download it in your browser: {file}\n"
                       "Only GitHub is contacted, at most once a day; turn this off in the Help menu.",
    "gui.update.page": "download page",
    "gui.confirm.quit": "Processing is still running. Quit anyway?",
    "gui.group.info": "Image",
    "gui.group.info.info": "Size: width × height.\nNoise: the 8 px noise the stretch uses (measured after processing).\nColor gains: how much red, green and blue were scaled so that the average star is white.",
    "gui.metric.size": "Size",
    "gui.btn.rotate_left": "Rotate left",
    "gui.btn.rotate_right": "Rotate right",
    "gui.btn.flip_h": "Flip horizontal",
    "gui.btn.flip_v": "Flip vertical",
    "gui.btn.crop": "Crop",
    "gui.btn.crop.help": "Drag the area to keep, then press Apply; cropping bad stacking edges first means gradient removal and the stretch only analyze what is kept",
    "gui.btn.cancel_crop": "Cancel crop",
    "gui.btn.apply_crop": "Apply",
    "gui.btn.reset_geometry": "Reset",
    "gui.btn.reset_geometry.help": "Undo every crop, rotation and flip and go back to the file as loaded (the file itself is never modified)",
    "gui.btn.suggest_crop": "Suggest crop from coverage",
    "gui.btn.suggest_crop.help": "Stack edges are covered by fewer frames and are noisier; this draws the largest area covered by at least 90% of the most frames. Press Apply to crop.\n"
                                 "Needs the coverage map written by the stacking step (the master's name with _coverage)",
    "gui.status.crop_suggested": "The well-covered area is drawn; adjust it if you like and press Apply",
    "gui.status.crop": "Drag the area to keep, then press Apply",
    "gui.metric.noise": "Noise",
    "gui.metric.color": "Color gains",
    "gui.group.compose": "Combine",
    "gui.group.compose.info": "Combines several mono masters into one color image, which is then processed by the steps below.\nHOO: Ha → red, OIII → green and blue. SHO: SII → red, Ha → green, OIII → blue. RGB: one each for R, G and B.\nEach file is matched by its filter (FILTER) when opened, including common spellings such as Ha/H, OIII/O and SII/S; change it in the drop-down if it is wrong.\nEach channel has its own sky removed and its noise brought to the same level before combining, so the sky grain is even and a weak channel is not blown up into noise. Raise a channel's strength to make it stand out more (100% is the default).\nHubble palette: after the stretch, excess green is turned into gold and blue tones without changing brightness (100% for SHO, 0% otherwise).\nStar colors in a narrowband combination are not real colors, so HOO and SHO are not color calibrated by default.",
    "gui.compose.none": "(not used)",
    "gui.slider.compose_strength": "Strength",
    "gui.slider.palette": "Hubble palette",
    "gui.group.processing": "Processing",
    "gui.group.processing.info": "Gradients: removes light pollution and vignetting without taking nebulae for them.\nColor: white balance from the average star color (no catalog needed).\nDenoise: removes fine grain and color noise while keeping nebular structure; about half of the original grain is kept so the result looks natural rather than plastic.\nDetail and stars: makes stars smaller (flux kept, no dark rings) and sharpens nebular detail.",
    "gui.toggle.background": "Remove gradients",
    "gui.toggle.color": "Calibrate color",
    "gui.toggle.denoise_on": "Denoise",
    "gui.slider.denoise": "Denoise amount",
    "gui.toggle.detail": "Detail and stars",
    "gui.slider.stars": "Star reduction",
    "gui.slider.sharpen": "Nebula detail",
    "gui.group.stretch": "Stretch",
    "gui.group.stretch.info": "The stretch reads the remaining noise: clean data is stretched deeper, noisy data less, so noise is not pulled up.\nStrength: adjusts the automatic stretch; 50% is the default, calibrated on hand-processed results of 17 real image sets for similar nebula brightness and visible noise.\nSky level: where clean sky lands in the result.\nBackground color: tints the background with the color of the faint nebulosity found in the dark areas (deep red for full-frame H-alpha, blue for reflection nebulae) without changing its brightness; clean skies barely change. Default 50%; 0% makes the darkest sky neutral. The app cannot tell light pollution from faint nebulosity, so lower it if the background looks too red or too blue.\nLinked: one stretch for all three channels keeps color ratios; turn off for uncalibrated data.",
    "gui.slider.stretch": "Strength",
    "gui.slider.sky": "Sky level",
    "gui.slider.bg_color": "Background color",
    "gui.toggle.linked": "Linked channels",
    "gui.group.finishing": "Finishing",
    "gui.group.finishing.info": "Affects only the screen and PNG/JPEG/TIFF output; FITS stays linear, and nothing is reprocessed.\nRemove green: pulls back green that exceeds the red/blue average; red or blue subjects are untouched.\nCurves: drag points; double-click empty space to add, a point to delete.",
    "gui.slider.exposure": "Brightness",
    "gui.slider.contrast": "Contrast",
    "gui.slider.saturation": "Saturation",
    "gui.slider.green_removal": "Remove green",
    "gui.curves": "Curves",
    "gui.curve.master": "RGB",
    "gui.curve.red": "Red",
    "gui.curve.green": "Green",
    "gui.curve.blue": "Blue",
    "gui.btn.reset_curve": "Reset curve",
    "gui.btn.reset_finishing": "Reset finishing",
    "gui.status.start": "Open an image to begin",
    "gui.status.opening": "Opening {name}…",
    "gui.status.opening_many": "Opening and combining {n} images…",
    "gui.status.composing": "Combining…",
    "gui.status.processing": "Processing…",
    "gui.status.quick": "Quick preview (full result on the way…)",
    "gui.status.done": "Done ({s} s)",
    "gui.status.pending": "Settings changed, showing a quick preview; press \"Apply to image\" for the full result",
    "gui.status.apply_then_save": "Applying the settings, then saving {name}…",
    "gui.status.done_coverage": "Done ({s} s); the edges are poorly covered, try \"Suggest crop from coverage\"",
    "gui.status.recipe_groups": "This record has {n} equipment groups; opening \"{group}\", which has the most masters",
    "gui.status.saving": "Saving {name}…",
    "gui.status.saved": "Saved {name}",
    "gui.status.error": "Something went wrong",
    "gui.summary.zoom": "Zoom {z}%",
    "gui.error.open": "Could not open {name}",
    "gui.error.compose": "Could not combine these images",
    "gui.error.process": "Processing failed",
    "gui.error.save": "Could not save {name}",
    "gui.save.fits": "FITS (linear)",
    "stage.background": "Removing gradients…",
    "stage.color": "Calibrating color…",
    "stage.denoise": "Reducing noise…",
    "stage.detail": "Detail and stars…",
    "stage.stretch": "Stretching…",
    "stage.palette": "Hubble palette…",
    "stage.done": "Done",
}

_CATALOG = {"zh": _ZH, "en": _EN}
